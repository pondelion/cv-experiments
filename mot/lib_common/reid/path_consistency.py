"""Path Consistency(README の L8。Lu ら CVPR 2024、公式 amazon-science/path-consistency)の部品: モデル・切り出し・学習の例・損失。

公式の設定(configs/mot.yaml)のとおり:
    - モデル(model/model.py の Model): 検出の切り出し(64 × 64、0〜255 のまま)を 6 層の CNN(INET: 3 × 3、stride 2、64 チャンネル、
      最後の層の後は ReLU なし)で 64 次元にし、枠 (中心 x, 中心 y, 幅, 高さ)(画像の大きさで割った値)と確信度をつなげる。
      フレームごとに、先頭に「どの検出でもない」(null)の物体の学習する特徴を足し、128 次元に線形で写して、フレームの中だけの
      self-attention の層 2 つ(8 head、FFN 512、post-norm)に通す(フレームをまたぐ層は mot.yaml では 0 個)。
      照合の点 = 問いの検出の特徴と、相手のフレームの物体(null を含む)の特徴を、同じ 2 層の MLP(64 次元。問いと相手で共有)に
      通した内積。null の点には、2 つのフレームの距離 d ごとの学習する値の累積和(0 以上に切る)を足す。相手のフレームの中で softmax
    - 損失 = PCL(経路の一貫性。重み 1)+ TCL(前向きと後ろ向きの確率の差の 2 乗の平均。重み 1)+ mreg(1 つの相手に集まる確率の
      合計が 1 を超えた分の 2 乗。null は重み 0。重み 1)+ DA の一貫性(位置をずらした切り出しとの照合。重み 0.5)
    - PCL(model/loss_tools.py): 動きの追跡(ByteTrack)で作った仮の軌跡(naive path)の、窓の中の最初の検出を問いにする。
      最初から最後のフレームまでを、間のフレームを飛ばす歩幅の組(最大 25 通り、歩幅 ≤ 64)で歩き、途中のフレームの候補は
      仮の軌跡の検出に近い M 個(M = 2 × √(1 フレームの検出の平均の数))+ null に限る。経路ごとの確率を平均した分布の
      エントロピーを、終わりのフレームと、4 等分の位置の前後のフレームで小さくする
    - DA(utils/data_augmentation.py の Translator): 枠を 2 倍に広げた切り出しの中で、枠の中心を幅・高さの ±(0.025〜0.075)倍
      ずらした窓を切り出し、ずらした枠を入力にした同じフレームの検出と照合させる
この exp の決まりで公式と違うもの(README にも書く):
    - 切り出しの拡大・縮小: 公式の skimage.transform.resize(bilinear、縮小は Gaussian でぼかしてから)の代わりに cv2 の resize
      (縮小は INTER_AREA、拡大は INTER_LINEAR)。学習の途中で切り出すので速さのため(公式は前もって全部を切り出して保存する)
    - 経路の確率の logsumexp: 公式は行列全体の最大値を引いてから足す(列によっては exp が 0 になり得る)。ここは列ごとの
      torch.logsumexp(同じ値で、0 になる所だけ違う)。経路はまとめて計算する(公式は経路ごとに 1 つずつ)
形の記号: B = clip の数、T = clip のフレームの数(48)、N = フレームの検出の数の最大、M = 経路の候補の数、P = 経路の数。
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CROP = 64  # 切り出しの大きさ(公式の CROP_SIZE)


# ---------------------------------------------------------------- 切り出し(公式の crop_and_resize_image・Translator)


def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """(h, w) に拡大・縮小する(縮小は INTER_AREA、拡大は INTER_LINEAR)。"""
    small = h < img.shape[0] or w < img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if small else cv2.INTER_LINEAR)


def _geometry(box: np.ndarray, H: int, W: int, scale: int) -> tuple:
    """枠を scale 倍に広げた範囲(画像の中に切る)と、枠そのものの範囲(公式の crop_and_resize_image の前半)。

    Args:
        box: (左上の x, 左上の y, 幅, 高さ)。
        H・W: 画像の大きさ。
        scale: 広げる倍率。

    Returns:
        (x1, x2, y1, y2(広げた範囲、int), cx, cy(枠の中心))。
    """
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    w, h = box[2] * scale / 2, box[3] * scale / 2
    return max(0, int(cx - w)), min(W, int(cx + w)), max(0, int(cy - h)), min(H, int(cy + h)), cx, cy


def crop_letterbox(img: np.ndarray, box: np.ndarray, scale: int = 1) -> np.ndarray:
    """枠の切り出しを、縦横比を保って枠の部分が 64 に収まるように拡大・縮小し、黒の正方形(64 × scale)の真ん中に置く
    (公式の crop_and_resize_image)。

    Args:
        img: 画像 (H, W, 3) の uint8 RGB。
        box: (左上の x, 左上の y, 幅, 高さ)。
        scale: 枠を広げる倍率(1: 枠だけ、2: DA の元)。

    Returns:
        (64 × scale, 64 × scale, 3) の uint8。
    """
    H, W = img.shape[:2]
    C = CROP * scale
    out = np.zeros((C, C, 3), np.uint8)
    x1, x2, y1, y2, cx, cy = _geometry(box, H, W, scale)
    ix1, ix2 = min(W, max(0, int(cx - box[2] / 2))), min(W, max(0, int(cx + box[2] / 2)))
    iy1, iy2 = min(H, max(0, int(cy - box[3] / 2))), min(H, max(0, int(cy + box[3] / 2)))
    crop = img[y1:y2, x1:x2]
    if crop.shape[0] == 0 or crop.shape[1] == 0 or iy2 <= iy1 or ix2 <= ix1:
        return out
    f = min(CROP / (iy2 - iy1), CROP / (ix2 - ix1))
    h, w = int(crop.shape[0] * f), int(crop.shape[1] * f)
    if h > C:  # 正方形からはみ出すなら縮める(公式と同じ順)
        h, w = C, int(w * C / h)
    if w > C:
        h, w = int(h * C / w), C
    if h == 0 or w == 0:
        return out
    crop = _resize(crop, h, w)
    out[(C - h) // 2:(C - h) // 2 + h, (C - w) // 2:(C - w) // 2 + w] = crop
    return out


def shifted_crop(big: np.ndarray, box: np.ndarray, H: int, W: int, shift: np.ndarray, scale: int = 2) -> tuple[np.ndarray, list]:
    """DA の切り出し: 2 倍に広げた切り出しの中で、枠の中心を (幅, 高さ) × shift だけずらした窓を切り、64 × 64 の真ん中に置く
    (公式の Translator.create と get_image。拡大・縮小はしない)。

    Args:
        big: crop_letterbox(scale=2) の出力 (128, 128, 3)。
        box: 元の枠 (左上の x, 左上の y, 幅, 高さ)。
        H・W: 画像の大きさ。
        shift: (x のずれ, y のずれ)(幅・高さに対する割合)。
        scale: 広げた倍率。

    Returns:
        ((64, 64, 3) の uint8, ずらした枠 [中心 x, 中心 y, 幅, 高さ](画素))。
    """
    C = CROP * scale
    x1, x2, y1, y2, cx, cy = _geometry(box, H, W, scale)
    ix1, ix2 = max(0, cx - box[2] / 2), min(W, cx + box[2] / 2)
    iy1, iy2 = max(0, cy - box[3] / 2), min(H, cy + box[3] / 2)
    offset = [ix1 - x1, iy1 - y1, x2 - ix2, y2 - iy2]
    f = min(CROP / (iy2 - iy1), CROP / (ix2 - ix1))
    h, w = int(f * (y2 - y1)), int(f * (x2 - x1))
    if h > C:
        f = (C / h) * f
        h, w = int(f * (y2 - y1)), int(f * (x2 - x1))
    if w > C:
        f = (C / w) * f
        h, w = int(f * (y2 - y1)), int(f * (x2 - x1))
    offset = [o * f for o in offset]
    bx1, by1 = (C - w) // 2, (C - h) // 2
    bx2, by2 = bx1 + w, by1 + h
    jx1, jy1, jx2, jy2 = bx1 + offset[0], by1 + offset[1], bx2 - offset[2], by2 - offset[3]
    iw, ih = jx2 - jx1, jy2 - jy1
    scx, scy = (jx1 + jx2) / 2 + shift[0] * iw, (jy1 + jy2) / 2 + shift[1] * ih
    wx1, wx2 = max(bx1, int(scx - iw / 2)), min(bx2, int(scx + iw / 2))
    wy1, wy2 = max(by1, int(scy - ih / 2)), min(by2, int(scy + ih / 2))
    p = big[wy1:wy2, wx1:wx2] if wy2 > wy1 and wx2 > wx1 else big[0:0]
    if p.shape[0] == 0 or p.shape[1] == 0:
        p = big[int(jy1):int(jy2), int(jx1):int(jx2)]
    out = np.zeros((CROP, CROP, 3), np.uint8)
    ph, pw = p.shape[:2]
    out[(CROP - ph) // 2:(CROP - ph) // 2 + ph, (CROP - pw) // 2:(CROP - pw) // 2 + pw] = p
    ocx, ocy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return out, [ocx + shift[0] * box[2], ocy + shift[1] * box[3], box[2], box[3]]


def keep_box(box: np.ndarray, H: int, W: int, min_side: int = 5) -> bool:
    """小さすぎる枠を除くか(公式の filter_small_bbox(crop_size=64): 画像に切った辺が 5 画素以下、または 64 に収めると 0 画素)。"""
    t, b = min(H, max(0, int(box[1]))), min(H, max(0, int(box[1] + box[3])))
    l, r = min(W, max(0, int(box[0]))), min(W, max(0, int(box[0] + box[2])))
    h, w = b - t, r - l
    if h <= min_side or w <= min_side:
        return False
    f = min(CROP / h, CROP / w)
    return int(h * f) > 0 and int(w * f) > 0


# ---------------------------------------------------------------- モデル(公式の model/model.py・layers.py)


class MLP(nn.Module):
    """ReLU を挟む全結合の層(公式の layers.MLP、dropout 0)。"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class AttentionLayer(nn.Module):
    """self-attention + FFN(post-norm。公式の AttentionLayer、窓なし、dropout 0)。"""

    def __init__(self, dim: int, nhead: int, ffn: int):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(dim, nhead, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(dim, ffn), nn.Linear(ffn, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """(B', L, D) → 同じ形(key_padding_mask は (B', L) の True = 使わない)。"""
        x = self.norm1(x + self.multihead_attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)[0])
        return self.norm2(x + self.linear2(F.relu(self.linear1(x))))


def dist_to_diag(n: int) -> torch.Tensor:
    """(n, n) の |i − j|(公式の generate_dist2diag_matrix)。"""
    r = torch.arange(n)
    return (r[:, None] - r[None]).abs()


class PathConsistencyModel(nn.Module):
    """公式の Model(inet cnn・tnet tsmr(フレームの中の self-attention 2 層、フレームをまたぐ層 0)・cnet attn(c2s、MLP を共有)・
    null_offset)。

    Args:
        clip_len: clip のフレームの数。
        inet_layers・inet_dim: CNN の層の数・チャンネル。
        tnet_dim・nhead・ffn・sa_layers: self-attention の部分。
        cnet_dim・cnet_layers: 照合の MLP。
    """

    def __init__(self, clip_len: int = 48, inet_layers: int = 6, inet_dim: int = 64, tnet_dim: int = 128, nhead: int = 8,
                 ffn: int = 512, sa_layers: int = 2, cnet_dim: int = 64, cnet_layers: int = 2):
        super().__init__()
        layers = []
        for i in range(inet_layers):
            layers.append(nn.Conv2d(3 if i == 0 else inet_dim, inet_dim, 3, 2, padding=1))
            if i != inet_layers - 1:
                layers.append(nn.ReLU())
        self.inet = nn.Sequential(*layers)
        self.null_object_feature = nn.Parameter(torch.randn(1, 1, 1, inet_dim + 5))
        self.channel_map = nn.Linear(inet_dim + 5, tnet_dim)
        self.salayers = nn.ModuleList(AttentionLayer(tnet_dim, nhead, ffn) for _ in range(sa_layers))
        self.frame_pe = nn.Parameter(torch.randn(clip_len, tnet_dim))  # 公式にあるが、フレームをまたぐ層が 0 個なので使わない
        self.cnet = MLP(tnet_dim, cnet_dim, cnet_dim, cnet_layers)  # 公式の ATTWeightHead(share_kq: 問いと相手で同じ MLP)
        self.null_offset = nn.Parameter(torch.zeros(clip_len))
        self.register_buffer("dist", dist_to_diag(clip_len), persistent=False)
        self.clip_len = clip_len

    def image_features(self, images: torch.Tensor) -> torch.Tensor:
        """切り出し (..., 3, 64, 64)(0〜255)→ (..., 64)。"""
        lead = images.shape[:-3]
        return self.inet(images.reshape(-1, *images.shape[-3:]).float()).reshape(*lead, -1)

    def frame_features(self, feat: torch.Tensor, boxes: torch.Tensor, nbbox: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """フレームの中の self-attention の後の特徴。

        Args:
            feat: (B, T, N, 64) の CNN の特徴。
            boxes: (B, T, N, 5) の枠と確信度。
            nbbox: (B, T) の検出の数。

        Returns:
            ((B, T, N + 1, 128)(先頭が null), (B, T, N + 1) の使わない印(True = 埋めた所))。
        """
        B, T, N, _ = feat.shape
        x = torch.cat([self.null_object_feature.expand(B, T, 1, -1), torch.cat([feat, boxes], -1)], dim=2)
        pad = torch.arange(N + 1, device=x.device).view(1, 1, -1) > nbbox.unsqueeze(-1)  # (B, T, N + 1)
        x = self.channel_map(x.reshape(B * T, N + 1, -1))
        for layer in self.salayers:
            x = layer(x, pad.reshape(B * T, N + 1))
        return x.reshape(B, T, N + 1, -1), pad

    def null_add(self) -> torch.Tensor:
        """null の点に足す値 (T, T)(2 つのフレームの距離 d の値 = null_offset の 0〜d 番目の累積和)。"""
        return torch.cumsum(self.null_offset, 0)[self.dist]

    def forward(self, boxes: torch.Tensor, images: torch.Tensor, nbbox: torch.Tensor, da: tuple | None = None) -> torch.Tensor:
        """全部のフレームの組の照合の確率(公式の Model.forward)。

        Args:
            boxes: (B, T, N, 5)。
            images: (B, T, N, 3, 64, 64)。
            nbbox: (B, T)。
            da: DA の (boxes, images, nbbox)(学習のとき。同じ形)。

        Returns:
            (B, T, N, T, N + 1) の確率(フレーム t の検出 n が、フレーム t' の null・検出のどれと同じか。t' の中で softmax)。
            学習のときは self.alignment_score・self.da_score・self.pad・self.da_pad も持つ。
        """
        B = boxes.shape[0]
        if da is not None:
            boxes, images, nbbox = (torch.cat([a, b]) for a, b in zip((boxes, images, nbbox), da))
        sa, pad = self.frame_features(self.image_features(images), boxes, nbbox)
        if da is not None:
            # 同じフレームの元の検出(問い)と DA の物体(相手)、その逆(公式の forward_for_da)
            e_orig, e_da = self.cnet(sa[:B]), self.cnet(sa[B:])
            fw = torch.einsum("btnd,btmd->btnm", e_orig[:, :, 1:], e_da)
            bw = torch.einsum("btnd,btmd->btnm", e_da[:, :, 1:], e_orig)
            score = torch.stack([fw, bw], 1)  # (B, 2, T, N, N + 1)
            self.da_score = score.masked_fill(pad[B:].unsqueeze(2).unsqueeze(1), -float("inf"))
            self.da_pad = pad[B:]
            sa, pad = sa[:B], pad[:B]
        e = self.cnet(sa)
        score = torch.einsum("btnd,brmd->btnrm", e[:, :, 1:], e)  # (B, T, N, T, N + 1)
        T = score.shape[1]
        null = score[..., 0] + self.null_add()[:T, :T].view(1, T, 1, T)
        score = torch.cat([null.unsqueeze(-1), score[..., 1:]], -1)
        score = score.masked_fill(pad.unsqueeze(1).unsqueeze(1), -float("inf"))
        self.alignment_score, self.pad = score, pad
        return torch.softmax(score, -1)


# ---------------------------------------------------------------- 学習の例(公式の generate_samples_for_pcl・ObjectSample)


def pcl_samples(paths: list[dict], window: list[int], dets_count: dict, rank: dict) -> list[tuple[list[int], dict]]:
    """窓の中の仮の軌跡ごとの PCL の例(公式の generate_samples_for_pcl)。

    Args:
        paths: 仮の軌跡 [{フレーム: 検出の番号}]。
        window: clip のフレームの番号の並び。
        dets_count: {フレーム: 検出の数}。
        rank: {フレーム: (n, n) の、検出ごとの近い順の検出の番号(公式の dist_rank_matrix)}。

    Returns:
        [(軌跡のある窓のフレームの並び, {フレーム: 近い順の検出の番号(先頭は軌跡の検出)})]。
    """
    out = []
    for p in paths:
        frames = [f for f in window if f in p]
        if len(frames) < 2:
            continue
        cand = {}
        for f in frames:
            b = p[f]
            ids = rank[f][b, :dets_count[f]].tolist()
            if b != ids[0]:
                ids.remove(b)
                ids.insert(0, b)
            cand[f] = ids
        out.append((frames, cand))
    return out


def distance_rank(boxes: np.ndarray) -> np.ndarray:
    """フレームの検出ごとの、中心の近い順の検出の番号 (n, n)(公式の compute_detdistance)。"""
    c = boxes[:, :2] + boxes[:, 2:4] / 2
    return np.argsort(((c[:, None] - c[None]) ** 2).sum(-1), axis=1)


# ---------------------------------------------------------------- 損失(公式の model/loss_tools.py)

_COMPOSITIONS: dict[int, list] = {}


def exhaustive_sample(n: int) -> list[list[int]]:
    """n を正の整数の和に分ける全部の並び(公式の exhaustive_sample)。"""
    if n == 1:
        return [[1]]
    if n in _COMPOSITIONS:
        return _COMPOSITIONS[n]
    comb = [[n]]
    for i in range(1, n):
        for s in exhaustive_sample(n - i):
            comb.append([i] + s)
    _COMPOSITIONS[n] = comb
    return comb


def sample_step_combination(L: int, min_size: int = 1, max_size: int = 64) -> tuple:
    """長さ L の経路の歩幅の組を 1 つ(公式と同じ np.random の使い方)。"""
    start, steps = 0, []
    while start < L - 1:
        step = L - start - 1 if L - start - 1 <= min_size else np.random.randint(min_size, min(max_size, L - start - 1) + 1)
        steps.append(step)
        start += step
    return tuple(steps)


def sample_func(L: int, G: int, max_step: int = 64):
    """歩幅の組を G 通りまで(公式の sample_func。組の数が G 以下なら全部、最初は全部 1 歩)。"""
    if 2 ** (L - 1) <= G:
        return exhaustive_sample(L - 1)
    comb = set()
    for g in range(G):
        if g == 0:
            s = tuple([1] * (L - 1))
        else:
            s = sample_step_combination(L, max_size=max_step)
            tries = 1
            while s in comb:
                s = sample_step_combination(L, max_size=max_step)
                tries += 1
                if tries == 10:
                    break
        comb.add(s)
    return comb


def pcl_loss(logp: torch.Tensor, samples: list, frame_loc: dict, M: int, G: int = 25, ift: int = 4, max_step: int = 64) -> torch.Tensor:
    """経路の一貫性の損失(公式の pcl。経路をまとめて計算する)。

    Args:
        logp: (T, N, T, N + 1) の log 確率(1e-6 で下を切ったもの)。
        samples: pcl_samples の返り値。
        frame_loc: {フレームの番号: clip の中の位置}。
        M: 途中のフレームの候補の数。
        G・ift・max_step: 経路の数・途中で監督する位置の数・歩幅の上限。

    Returns:
        エントロピーの平均(例がなければ 0)。
    """
    dev = logp.device
    # 経路ごと: (例の番号, 経路の位置の並び)。例ごとの候補(位置 → 検出の番号、位置 0 は問いだけ)と監督する位置
    plans, cands, sup = [], [], []  # 経路ごとの (例, 位置の並び, フレーム)・例ごとの候補・例ごとの監督する位置
    for si, (frames, cand) in enumerate(samples):
        L = len(frames)
        c = [[cand[frames[0]][0]]] + [sorted(cand[f][:M]) for f in frames[1:]]
        cands.append(c)
        sup_frames = set()
        for i in range(1, min(ift, L)):
            t = frames[int(L * i / ift)]
            sup_frames |= {t - 1, t, t + 1}
        sup_frames.add(frames[L - 1])
        sup.append({k for k, f in enumerate(frames) if f in sup_frames})
        for path in sample_func(L, G, max_step):
            locs = np.concatenate([[0], np.cumsum(path)]).astype(int)
            plans.append((si, locs, frames))
    if not plans:
        return torch.zeros((), device=dev)
    P = len(plans)
    Mx = max(len(x) for c in cands for x in c)
    steps = max(len(p[1]) - 1 for p in plans)
    # 経路 p の k 歩目: 位置 a → b。候補の検出の番号を (P, steps, Mx) に詰める(使わない所は 0 番、印で消す)
    ta = np.zeros((P, steps), int)
    tb = np.zeros((P, steps), int)
    rows = np.zeros((P, steps, Mx), int)
    rmask = np.zeros((P, steps, Mx), bool)
    cols = np.zeros((P, steps, Mx + 1), int)
    cmask = np.zeros((P, steps, Mx + 1), bool)
    active = np.zeros((P, steps), bool)
    for p, (si, locs, frames) in enumerate(plans):
        c = cands[si]
        for k in range(len(locs) - 1):
            a, b = locs[k], locs[k + 1]
            ta[p, k], tb[p, k] = frame_loc[frames[a]], frame_loc[frames[b]]
            rows[p, k, :len(c[a])], rmask[p, k, :len(c[a])] = c[a], True
            cols[p, k, 1:len(c[b]) + 1], cmask[p, k, :len(c[b]) + 1] = np.array(c[b]) + 1, True
            active[p, k] = True
    # 監督する位置に着いた (歩, 経路) を、(例, 位置) ごとの組にまとめる
    groups: dict[tuple, list] = {}
    for p, (si, locs, _) in enumerate(plans):
        for k in range(len(locs) - 1):
            if int(locs[k + 1]) in sup[si]:
                groups.setdefault((si, int(locs[k + 1])), []).append((k, p))
    if not groups:
        return torch.zeros((), device=dev)
    gmax = max(len(v) for v in groups.values())
    g_k = np.zeros((len(groups), gmax), int)
    g_p = np.zeros((len(groups), gmax), int)
    g_ok = np.zeros((len(groups), gmax), bool)
    for g, v in enumerate(groups.values()):
        g_k[g, :len(v)], g_p[g, :len(v)], g_ok[g, :len(v)] = [k for k, _ in v], [p for _, p in v], True
    t = lambda x: torch.as_tensor(x, device=dev)  # noqa: E731
    ta, tb, rows, rmask, cols, cmask, active, g_k, g_p, g_ok = map(t, (ta, tb, rows, rmask, cols, cmask, active, g_k, g_p, g_ok))
    # 使わない所は -inf ではなく大きい負の数にする(全部が使わない所の logsumexp の逆伝播で NaN が出ないように。値は同じ)
    neg = torch.tensor(-1e9, device=dev)
    state = torch.full((P, Mx), -1e9, device=dev)
    state[:, 0] = 0.0  # 最初は問いの検出だけ(確率 1)
    outs = []
    for k in range(steps):
        trans = logp[ta[:, k, None, None], rows[:, k, :, None], tb[:, k, None, None], cols[:, k, None, :]]  # (P, Mx, Mx + 1)
        trans = torch.where(rmask[:, k, :, None] & cmask[:, k, None, :], trans, neg)
        out = torch.where(cmask[:, k], torch.logsumexp(state.unsqueeze(-1) + trans, dim=1), neg)  # (P, Mx + 1)
        outs.append(out)
        state = torch.where(active[:, k, None], out[:, 1:], state)  # null には進まない
    outs = torch.stack(outs)  # (steps, P, Mx + 1)
    x = torch.where(g_ok[..., None], outs[g_k, g_p], neg)  # (組, G', Mx + 1)
    x = torch.logsumexp(x, 1) - torch.log(g_ok.sum(1, keepdim=True).float())  # 経路の確率の平均の log
    m = cmask[g_p[:, 0], g_k[:, 0]]  # (組, Mx + 1) 使う候補
    x = torch.where(m, x, neg)
    q = torch.softmax(x, -1)
    ent = -(torch.where(m, q * x, torch.zeros_like(x))).sum(-1)
    return ent.mean()


def mreg_loss(prob: torch.Tensor, null_weight: float = 0.0) -> torch.Tensor:
    """1 つの相手に集まる確率の合計が 1 を超えた分の 2 乗の平均(公式の mreg_loss。超えた所だけで平均)。

    Args:
        prob: (B, T, N, T, N + 1)。
        null_weight: null の重み(公式の mot.yaml は 0)。
    """
    s = torch.relu(prob.sum(2) - 1)  # (B, T, T, N + 1)
    w = s.new_ones(s.shape[-1])
    w[0] = null_weight
    s = s * w
    s = s[s > 0]
    return torch.square(s).mean() if s.numel() else torch.zeros((), device=prob.device)


def tcl_loss(prob: torch.Tensor) -> torch.Tensor:
    """前向き(t の n → t' の m)と後ろ向き(t' の m → t の n)の確率の差の 2 乗の平均(公式の tcl。埋めた所も含めて平均)。"""
    fw = prob[..., 1:]
    return ((fw - fw.permute(0, 3, 4, 1, 2)) ** 2).mean()


def da_loss(da_score: torch.Tensor, da_pad: torch.Tensor) -> torch.Tensor:
    """DA の一貫性: 元の検出が、同じ検出をずらした物体と照合される log 確率の平均の符号を変えたもの(公式の compute_da_loss)。

    Args:
        da_score: (B, 2, T, N, N + 1)。
        da_pad: (B, T, N + 1) の埋めた所の印。
    """
    lp = torch.log_softmax(da_score, -1)
    match = torch.diagonal(lp[..., 1:], dim1=-2, dim2=-1)  # (B, 2, T, N)
    keep = ~da_pad[:, None, :, 1:].expand(-1, 2, -1, -1)
    return -match[keep].mean()
