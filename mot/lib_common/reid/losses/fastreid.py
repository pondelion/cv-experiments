"""FastReID の SBS(mot/exp00201 の L1)の損失: CircleSoftmax の分類 + ラベルの平滑化つきの交差エントロピー + batch-hard の triplet。

公式(JDAI-CV/fast-reid の fastreid/layers/any_softmax.py・fastreid/modeling/losses/)と同じ計算を自作したもの
(公式の関数と同じ入力で数値を突き合わせて確かめた)。
    - circle_logits: 特徴と分類の重みをそれぞれ L2 で正規化した内積(cos)s に、Circle の重み付けをかけて scale 倍する。
      正解のクラス: max(0, 1 + m - s) * (s - (1 - m))、ほかのクラス: max(0, s + m) * (s - m)。重み付けの係数は勾配を流さない
    - label_smooth_ce: 正解のクラスに 1 - eps、ほかの各クラスに eps / (クラスの数 - 1) を置いた目標との交差エントロピー
      (torch の label_smoothing は正解のクラスにも eps / クラスの数を足すので別物)。和を、損失が 0 でない切り出しの数で割る
    - hard_triplet: 埋め込みの L2 の距離で、各問いの一番遠い正例(自分を含む)と一番近い負例を選ぶ。マージンが 0 なら
      soft margin(log(1 + exp(-(d_neg - d_pos))))、正ならマージンつきの順位の損失
形の記号: B = batch の切り出しの数、K = クラス(物体)の数、D = 特徴の次元。
"""
import torch
import torch.nn.functional as F


def circle_logits(feat: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, scale: float, margin: float) -> torch.Tensor:
    """CircleSoftmax の分類の logits。

    Args:
        feat: 特徴 (B, D)。
        weight: 分類の重み (K, D)。
        labels: 正解のクラスの番号 (B,)。
        scale: 倍率(公式の SCALE)。
        margin: マージン(公式の MARGIN)。

    Returns:
        logits (B, K)。
    """
    s = F.linear(F.normalize(feat), F.normalize(weight))  # (B, K) の cos
    alpha_p = torch.clamp_min(-s.detach() + 1 + margin, 0.0)
    alpha_n = torch.clamp_min(s.detach() + margin, 0.0)
    is_pos = F.one_hot(labels, s.shape[1]).to(s.dtype)  # (B, K)
    out = is_pos * alpha_p * (s - (1 - margin)) + (1 - is_pos) * alpha_n * (s - margin)
    return out * scale


def label_smooth_ce(logits: torch.Tensor, labels: torch.Tensor, eps: float) -> torch.Tensor:
    """ラベルの平滑化つきの交差エントロピー(公式の cross_entropy_loss、eps >= 0 の場合)。

    Args:
        logits: (B, K)。
        labels: 正解のクラスの番号 (B,)。
        eps: 平滑化の量。

    Returns:
        損失(スカラー)。
    """
    log_p = F.log_softmax(logits, dim=1)
    with torch.no_grad():
        target = torch.full_like(log_p, eps / (logits.shape[1] - 1))
        target.scatter_(1, labels[:, None], 1 - eps)
    loss = (-target * log_p).sum(dim=1)  # (B,)
    with torch.no_grad():
        n = max(int((loss != 0).sum()), 1)
    return loss.sum() / n


def hard_triplet(feat: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    """batch-hard の triplet の損失(公式の triplet_loss、NORM_FEAT=False・HARD_MINING=True の場合)。

    Args:
        feat: 埋め込み (B, D)(正規化しない)。
        labels: 正解のクラスの番号 (B,)。
        margin: マージン(0 なら soft margin)。

    Returns:
        損失(スカラー)。
    """
    sq = feat.pow(2).sum(1, keepdim=True)  # (B, 1)
    dist = (sq + sq.t() - 2 * feat @ feat.t()).clamp(min=1e-12).sqrt()  # (B, B)
    is_pos = (labels[:, None] == labels[None, :]).to(dist.dtype)  # 自分も正例に含める(公式と同じ)
    is_neg = 1 - is_pos
    d_pos = (dist * is_pos).max(dim=1).values  # (B,)
    d_neg = (dist * is_neg + is_pos * 1e9).min(dim=1).values  # (B,)
    y = torch.ones_like(d_neg)
    if margin > 0:
        return F.margin_ranking_loss(d_neg, d_pos, y, margin=margin)
    loss = F.soft_margin_loss(d_neg - d_pos, y)
    if loss == float("inf"):  # 公式と同じく、溢れたときはマージン 0.3 の順位の損失に替える
        loss = F.margin_ranking_loss(d_neg, d_pos, y, margin=0.3)
    return loss


def _softmax_weights(dist: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """公式の softmax_weights(mask の中だけの softmax の重み)。"""
    max_v = torch.max(dist * mask, dim=1, keepdim=True)[0]
    diff = dist - max_v
    z = torch.sum(torch.exp(diff) * mask, dim=1, keepdim=True) + 1e-6
    return torch.exp(diff) * mask / z


def weighted_triplet(feat: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    """重み付きの triplet の損失(公式の triplet_loss、NORM_FEAT=False・HARD_MINING=False = weighted_example_mining の場合。AGW)。

    正例の距離は遠いものほど、負例の距離は近いものほど大きい重み(softmax)で平均する。

    Args:
        feat: 埋め込み (B, D)(正規化しない)。
        labels: 正解のクラスの番号 (B,)。
        margin: マージン(0 なら soft margin)。

    Returns:
        損失(スカラー)。
    """
    sq = feat.pow(2).sum(1, keepdim=True)  # (B, 1)
    dist = (sq + sq.t() - 2 * feat @ feat.t()).clamp(min=1e-12).sqrt()  # (B, B)
    is_pos = (labels[:, None] == labels[None, :]).to(dist.dtype)
    is_neg = 1 - is_pos
    d_ap, d_an = dist * is_pos, dist * is_neg
    d_pos = (d_ap * _softmax_weights(d_ap, is_pos)).sum(1)  # (B,)
    d_neg = (d_an * _softmax_weights(-d_an, is_neg)).sum(1)  # (B,)
    y = torch.ones_like(d_neg)
    if margin > 0:
        return F.margin_ranking_loss(d_neg, d_pos, y, margin=margin)
    loss = F.soft_margin_loss(d_neg - d_pos, y)
    if loss == float("inf"):
        loss = F.margin_ranking_loss(d_neg, d_pos, y, margin=0.3)
    return loss
