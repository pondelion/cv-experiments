"""準密な(quasi-dense)対照学習の共通の部品(README の L2 QDTrack・L3 Walker)。

公式の QDTrack(SysCV/qdtrack、mmdet 2.x)は、検出器の候補の枠(RPN)を 2 つのフレーム(key と ref)で正解に割り当て、多数の
候補の枠どうしで同じ物体を近づける。この exp は検出器を固定するので(README の決まり):
    - 候補の枠: exp00003 の保存した検出(proposals.load_proposals)。公式と同じく正解の枠も候補に足す(add_gt_as_proposals)
    - 特徴: 全体の画像の FPN の特徴から RoIAlign で取る代わりに、候補の枠ごとに画像を切り出して(256 × 128)ResNet-50 に通し、
      最後の特徴の地図(stride 16。最後の段の stride を 1 に)を 1 × 1 の conv で 256 チャネルにして(FPN の横の conv と同じ形)、
      RoIAlign で 7 × 7 にする。その後の埋め込みの head は公式と同じ(4 conv + GN、fc 1,024、埋め込み 256)
公式と同じにした部品:
    - assign: MaxIoUAssigner(公式の mmdet と同じ。IoU が pos_iou 以上は正例、neg_iou 未満は負例、その間は使わない。
      match_low_quality はなし)。正解の枠を候補に足したものは、その正解に割り当てる
    - sample: CombinedSampler(num 256、pos_fraction 0.5、neg_pos_ub 3)= 正例は InstanceBalancedPosSampler(物体ごとに
      均等に)、負例は RandomSampler
    - データ拡張: SeqPhotoMetricDistortion(key と ref で同じ値)・SeqRandomFlip(同じ向き、確率 0.5)。公式の拡大・縮小・
      切り取りは、全体の画像の入力の大きさを変えるもので、切り出しを固定の大きさにするこの形では意味を持たないので使わない
    - ref のフレーム: key のフレームの前後 10 フレームから一様に 1 枚(mmtrack の ref_img_sampler。frame_range 10、uniform)
    - 損失(QDTrack): MultiPosCrossEntropyLoss(内積の類似度、重み 0.25)+ L2Loss(cos の類似度、neg_pos_ub 3、
      pos_margin 0、neg_margin 0.1、難しい負例を選ぶ、重み 1.0)
形の記号: N = 候補の枠の数、K = 正解の数、P = key の正例の数、R = ref の選んだ候補の数、D = 埋め込みの次元(256)。
"""
from dataclasses import dataclass

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision.ops import roi_align

from mot.lib_common.reid.proposals import box_iou
from mot.lib_common.sets import load_sequences

CROP_SIZE = (256, 128)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def assign(proposals: np.ndarray, gts: np.ndarray, pos_iou: float, neg_iou: float) -> np.ndarray:
    """MaxIoUAssigner(match_low_quality なし)。候補の先頭に正解の枠を足し、正解の枠は自分の正解に割り当てる。

    Args:
        proposals: 候補の枠 (N, 4)(左上の x, 左上の y, 幅, 高さ)。
        gts: 正解の枠 (K, 4)。
        pos_iou: これ以上の IoU を正例にする。
        neg_iou: これ未満の IoU を負例にする。

    Returns:
        (K + N,) の割り当て: 正例は正解の番号 + 1、負例は 0、使わないものは -1(並びは [正解の枠, 候補])。
    """
    out = np.full(len(proposals), -1, np.int64)
    if len(gts) == 0:
        out[:] = 0
    elif len(proposals):
        iou = box_iou(gts, proposals)  # (K, N)
        mx, arg = iou.max(0), iou.argmax(0)
        out[(mx >= 0) & (mx < neg_iou)] = 0
        out[mx >= pos_iou] = arg[mx >= pos_iou] + 1
    return np.concatenate([np.arange(1, len(gts) + 1), out])


def sample(gt_inds: np.ndarray, rng: np.random.Generator, num: int = 256, pos_fraction: float = 0.5,
           neg_pos_ub: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """CombinedSampler(正例は InstanceBalancedPosSampler、負例は RandomSampler)。

    Args:
        gt_inds: assign の返り値。
        rng: 乱数。
        num: 選ぶ数の上限。
        pos_fraction: 正例の割合の上限。
        neg_pos_ub: 負例の数の上限(正例の数の何倍か)。

    Returns:
        (正例の番号, 負例の番号)(gt_inds の中の番号)。
    """
    pos = np.flatnonzero(gt_inds > 0)
    n_pos = int(num * pos_fraction)
    if len(pos) > n_pos:  # 物体ごとに均等に選ぶ(公式の InstanceBalancedPosSampler)
        uniq = np.unique(gt_inds[pos])
        per = int(round(n_pos / float(len(uniq))) + 1)
        chosen = []
        for g in uniq:
            idx = np.flatnonzero(gt_inds == g)
            chosen.append(rng.choice(idx, per, replace=False) if len(idx) > per else idx)
        chosen = np.concatenate(chosen)
        if len(chosen) < n_pos:  # 足りない分は残りから(公式は集合の差を取るつもりの書き方。値の差として取る)
            extra = np.setdiff1d(pos, chosen)
            if len(extra) > n_pos - len(chosen):
                extra = rng.choice(extra, n_pos - len(chosen), replace=False)
            chosen = np.concatenate([chosen, extra])
        elif len(chosen) > n_pos:
            chosen = rng.choice(chosen, n_pos, replace=False)
        pos = chosen
    pos = np.unique(pos)
    n_neg = num - len(pos)
    if neg_pos_ub >= 0:
        n_neg = min(n_neg, int(neg_pos_ub * max(1, len(pos))))
    neg = np.flatnonzero(gt_inds == 0)
    if len(neg) > n_neg:
        neg = rng.choice(neg, n_neg, replace=False)
    return pos, np.unique(neg)


def photometric_params(rng: np.random.Generator) -> dict:
    """mmdet の PhotoMetricDistortion の乱数(key と ref で同じ値を使う = share_params)。

    Args:
        rng: 乱数。

    Returns:
        各変換の値(使わない変換は None)。
    """
    r = lambda: rng.integers(2)  # noqa: E731  公式の random.randint(2)
    p = {"brightness": rng.uniform(-32, 32) if r() else None, "mode": int(r())}
    p["contrast"] = rng.uniform(0.5, 1.5) if r() else None
    p["saturation"] = rng.uniform(0.5, 1.5) if r() else None
    p["hue"] = rng.uniform(-18, 18) if r() else None
    p["perm"] = rng.permutation(3) if r() else None
    return p


def photometric(img: np.ndarray, p: dict) -> np.ndarray:
    """PhotoMetricDistortion を 1 枚にかける(公式と同じ順・同じ計算。値を 0〜255 に切り詰めない)。

    Args:
        img: (H, W, 3) の float32 の BGR(0〜255)。
        p: photometric_params の返り値。

    Returns:
        変換した画像。
    """
    if p["brightness"] is not None:
        img = img + p["brightness"]
    if p["mode"] == 1 and p["contrast"] is not None:
        img = img * p["contrast"]
    img = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2HSV)
    if p["saturation"] is not None:
        img[..., 1] *= p["saturation"]
    if p["hue"] is not None:
        img[..., 0] += p["hue"]
        img[..., 0][img[..., 0] > 360] -= 360
        img[..., 0][img[..., 0] < 0] += 360
    img = cv2.cvtColor(img, cv2.COLOR_HSV2BGR)
    if p["mode"] == 0 and p["contrast"] is not None:
        img = img * p["contrast"]
    if p["perm"] is not None:
        img = img[..., p["perm"]]
    return img


def crop_boxes(img: np.ndarray, boxes: np.ndarray, size: tuple[int, int] = CROP_SIZE) -> np.ndarray:
    """枠ごとに切り出して同じ大きさにする(枠は画像の内側に切り詰める。crops.py と同じ扱い)。

    Args:
        img: (H, W, 3) の画像。
        boxes: (N, 4)(左上の x, 左上の y, 幅, 高さ)。
        size: (縦, 横)。

    Returns:
        (N, 縦, 横, 3) の float32。
    """
    h, w = img.shape[:2]
    out = np.empty((len(boxes), size[0], size[1], 3), np.float32)
    for i, (x, y, bw, bh) in enumerate(boxes):
        x0, y0 = int(max(0.0, np.floor(x))), int(max(0.0, np.floor(y)))
        x1, y1 = int(min(float(w), np.ceil(x + bw))), int(min(float(h), np.ceil(y + bh)))
        if x1 - x0 < 1 or y1 - y0 < 1:
            x0, y0, x1, y1 = 0, 0, 1, 1
        out[i] = cv2.resize(img[y0:y1, x0:x1], (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return out


@dataclass
class PairArgs:
    """2 つのフレームの組の作り方。

    Attributes:
        pos_iou: 正例の IoU の下限。
        neg_iou: 負例の IoU の上限(これ未満)。
        frame_range: ref のフレームを選ぶ範囲(前後のフレームの数)。
        num: 1 つのフレームで選ぶ候補の数の上限。
        pos_fraction: 正例の割合の上限。
        neg_pos_ub: 負例の数の上限(正例の数の何倍か)。
        flip_prob: 左右の反転の確率(key と ref で同じ)。
        photometric: 色の揺らし(PhotoMetricDistortion)をかける。
    """
    pos_iou: float = 0.7
    neg_iou: float = 0.5
    frame_range: int = 10
    num: int = 256
    pos_fraction: float = 0.5
    neg_pos_ub: int = 3
    flip_prob: float = 0.5
    photometric: bool = True


class PairDataset(Dataset):
    """key のフレームごとに、ref のフレームを選び、両方の候補を割り当て・選び、切り出す。

    Args:
        keys: (セット, 動画, フレーム) の並び(key のフレーム。正解が 1 つ以上あるもの)。
        proposals: {セット: proposals.load_proposals の返り値}。
        gt: {セット: proposals.load_frame_gt の返り値}。
        args: PairArgs。
        seed: 乱数の種(worker と取り出しの番号で変える)。
    """

    def __init__(self, keys: list[tuple[str, str, int]], proposals: dict, gt: dict, args: PairArgs, seed: int):
        self.keys, self.proposals, self.gt, self.a, self.seed = keys, proposals, gt, args, seed
        self.paths = {(s, q.name): q.image_paths() for s in proposals for q in load_sequences(s)}
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.keys)

    def frame(self, s: str, q: str, t: int, rng: np.random.Generator) -> dict:
        """1 つのフレームの候補を割り当てて選ぶ。

        Returns:
            {"boxes": 選んだ候補 (正例, 負例 の順) の (M, 4), "n_pos": 正例の数, "gt_inds": 正例の正解の番号(0 始まり) (n_pos,),
             "ids": 正解の物体の ID (K,), "cls": 正解のクラス (K,)}。
        """
        boxes, ids, cls = self.gt[s][q].get(t, (np.zeros((0, 4), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)))
        props = self.proposals[s][q][t][:, :4]
        inds = assign(props, boxes, self.a.pos_iou, self.a.neg_iou)
        allb = np.concatenate([boxes, props])
        pos, neg = sample(inds, rng, self.a.num, self.a.pos_fraction, self.a.neg_pos_ub)
        return {"boxes": allb[np.concatenate([pos, neg])], "n_pos": len(pos), "gt_inds": inds[pos] - 1, "ids": ids, "cls": cls}

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng((self.seed, self.epoch, i))
        s, q, t = self.keys[i]
        n = len(self.paths[(s, q)])
        cand = [u for u in range(max(0, t - self.a.frame_range), min(n, t + self.a.frame_range + 1)) if u != t]
        u = int(rng.choice(cand))
        key, ref = self.frame(s, q, t, rng), self.frame(s, q, u, rng)
        p = photometric_params(rng) if self.a.photometric else None
        flip = rng.random() < self.a.flip_prob
        for f, fr in ((key, t), (ref, u)):
            img = np.asarray(Image.open(self.paths[(s, q)][fr]).convert("RGB"), np.float32)[..., ::-1]  # BGR(mmdet と同じ)
            if p is not None:
                img = photometric(img, p)
            c = crop_boxes(img[..., ::-1], f["boxes"])  # RGB に戻して切り出す
            if flip:
                c = c[:, :, ::-1]
            f["crops"] = torch.from_numpy(np.ascontiguousarray(c)).permute(0, 3, 1, 2)  # (M, H, W, 3) -> (M, 3, H, W)
        # key の正例の正解 → ref の正解の番号(同じ ID。いなければ -1)。公式の gt_match_indices
        ref_of = {int(d): j for j, d in enumerate(ref["ids"])}
        key["match"] = np.array([ref_of.get(int(d), -1) for d in key["ids"]], np.int64)
        return {"key": key, "ref": ref}


def collate(batch: list[dict]) -> list[dict]:
    """組をそのまま並べる(組ごとに候補の数が違うため)。"""
    return batch


class QDEmbedModel(nn.Module):
    """切り出し → ResNet-50 → 256 チャネルの特徴の地図 → RoIAlign 7 × 7 → QDTrack の埋め込みの head。

    Args:
        pretrained: ImageNet の重み(torchvision の ResNet-50。公式の QDTrack と同じ初期値)から始める。
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        r = timm.create_model("resnet50.tv_in1k", pretrained=pretrained)
        r.layer4[0].conv2.stride = (1, 1)  # 切り出し 256 × 128 で 16 × 8 の地図にする
        r.layer4[0].downsample[0].stride = (1, 1)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.act1, r.maxpool)
        self.layers = nn.Sequential(r.layer1, r.layer2, r.layer3, r.layer4)
        for m in (self.stem, r.layer1):  # 公式の frozen_stages=1(stem と 1 段目を学習しない)
            m.requires_grad_(False)
        self.lateral = nn.Conv2d(2048, 256, 1)  # FPN の横の conv と同じ形(mmdet の FPN の初期値 = xavier の一様)
        nn.init.xavier_uniform_(self.lateral.weight)
        nn.init.zeros_(self.lateral.bias)
        convs = []
        for _ in range(4):  # 公式の ConvModule(conv(bias なし)+ GN 32 + ReLU。conv は kaiming の正規、fan_out)
            conv = nn.Conv2d(256, 256, 3, padding=1, bias=False)
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            convs += [conv, nn.GroupNorm(32, 256), nn.ReLU(inplace=True)]
        self.convs = nn.Sequential(*convs)
        self.fc = nn.Linear(256 * 7 * 7, 1024)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        self.fc_embed = nn.Linear(1024, 256)
        nn.init.normal_(self.fc_embed.weight, 0, 0.01)
        nn.init.zeros_(self.fc_embed.bias)
        self.dim = 256

    def train(self, mode: bool = True):
        """公式の norm_eval=True: backbone の BN は学習のときも記録した平均・分散を使う。"""
        super().train(mode)
        for m in list(self.stem.modules()) + list(self.layers.modules()):
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """埋め込みを出す。

        Args:
            x: (B, 3, 256, 128) の 0〜255 の RGB(正規化はここでする)。

        Returns:
            (B, D) の埋め込み(正規化しない。公式の fc_embed の出力)。
        """
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        f = self.lateral(self.layers(self.stem(x)))  # (B, 256, 16, 8)
        h, w = f.shape[2:]
        rois = torch.tensor([[0.0, 0.0, float(w), float(h)]], device=f.device).repeat(len(f), 1)
        rois = torch.cat([torch.arange(len(f), device=f.device, dtype=f.dtype)[:, None], rois], 1)  # (B, 5)
        r = roi_align(f, rois, (7, 7), spatial_scale=1.0, sampling_ratio=0, aligned=True)  # mmcv の RoIAlign と同じ設定
        return self.fc_embed(F.relu(self.fc(self.convs(r).flatten(1))))


def multi_pos_ce(pred: torch.Tensor, label: torch.Tensor, weight: torch.Tensor, avg_factor: float) -> torch.Tensor:
    """QDTrack の MultiPosCrossEntropyLoss(公式と同じ計算)。

    Args:
        pred: 類似度 (P, R)。
        label: 正解 (P, R)(1 = 同じ物体、0 = 違う物体)。
        weight: 行の重み (P,)。
        avg_factor: 平均の分母。

    Returns:
        損失(重みをかける前)。
    """
    pos, neg = label == 1, label == 0
    pred_pos = (pred * pos.float()).masked_fill(neg, float("inf"))
    pred_neg = (pred * neg.float()).masked_fill(pos, float("-inf"))
    x = torch.repeat_interleave(pred_pos, pred.shape[1], dim=1)  # (P, R * R)
    x = F.pad(pred_neg.repeat(1, pred.shape[1]) - x, (0, 1), "constant", 0)
    loss = torch.logsumexp(x, dim=1) * weight
    return loss.sum() / (avg_factor + torch.finfo(torch.float32).eps)


def l2_aux(pred: torch.Tensor, target: torch.Tensor, neg_pos_ub: int = 3, pos_margin: float = 0.0,
           neg_margin: float = 0.1, hard_mining: bool = True) -> torch.Tensor:
    """QDTrack の L2Loss(update_weight の後の重み付きの二乗の誤差。公式と同じ計算)。

    Args:
        pred: cos の類似度 (P, R)。
        target: 正解 (P, R)(1 / 0)。
        neg_pos_ub: 使う負例の数の上限(正例の数の何倍か)。
        pos_margin・neg_margin: 正例・負例の類似度から引く値。
        hard_mining: 負例を減らすときに誤差の大きいものを残す。

    Returns:
        損失(重みをかける前)。
    """
    target = target.float()
    pos, neg = target == 1, target == 0
    pred = pred.clone()
    if pos_margin > 0:
        pred[pos] -= pos_margin
    if neg_margin > 0:
        pred[neg] -= neg_margin
    pred = pred.clamp(0, 1)
    weight = torch.ones_like(target)
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if neg_pos_ub > 0 and n_neg / (n_pos + 1e-6) > neg_pos_ub:
        n_keep = n_pos * neg_pos_ub
        idx = neg.nonzero()
        if hard_mining:
            cost = ((pred - target) ** 2)[idx[:, 0], idx[:, 1]].detach()
            idx = idx[cost.topk(n_keep)[1]]
        else:
            idx = idx[torch.randperm(len(idx), device=idx.device)[:n_keep]]
        keep = torch.zeros_like(neg)
        keep[idx[:, 0], idx[:, 1]] = True
        weight[neg & ~keep] = 0
    return (((pred - target) ** 2) * weight).sum() / ((weight > 0).sum() + torch.finfo(torch.float32).eps)
