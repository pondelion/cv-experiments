"""HATReID(Gao ら ECCV 2026、"History-Aware Transformation of ReID Features for Multiple Object Tracking")。mot/exp00201 の U3。

公式(MCG-NJU/HATReID-MOT の HAT-SORT。tools/run_ema_reid_dance.py が使う trackers/fastreid_mot/trackers/ema_reid_tracker.py の
EmaHatReID と models/lda/lda.py・models/queue/fast_fifo_queue.py)の規則を自作したもの(公式の追跡器に同じ検出・特徴を入れて、
出力が一致することを確かめた)。公式の HAT-SORT の OC-SORT 版(ocsort_reid_tracker.py)は、定義されていない変数を使っていて
動かないので、動く EmaHatReID を使う(見た目の特徴だけで照合し、動きの予測は使わない追跡器 + HAT)。
    - HAT(見た目の特徴の変換): 追跡している物体ごとに、過去の特徴を最大 60 個(古い順に捨てる)と重み(加えるたびに全部に 0.9 を
      かける)を持つ。過去の特徴の合計の数が「物体の数 × 4」を超えるフレームでは、全部の物体の過去の特徴(全部 0 の次元は除く)で
      LDA(Fisher の線形判別。標準化した後、物体ごとの縮小推定(Ledoit-Wolf)の共分散を数の割合で足したクラス内の散らばりと、
      重みつきの平均の差のクラス間の散らばりの一般化固有値問題)を解き、上位の「物体の数 − 1」本の軸に、検出の特徴と物体の
      特徴を写す
    - 照合: 写した特徴の cos を 0.9、元の特徴の cos を 0.1 で混ぜ、(cos + 1) / 2 をハンガリアン法で組にする。0.7 未満は捨てる
    - 物体の特徴: 指数移動平均(0.1 × 古い + 0.9 × 新しい)。正規化しない(公式どおり)
MOT の仕組み(ID の管理): 確信度が det_thresh(0.7)を超える検出だけを使う。組にならなかった検出は、確信度が newborn_thresh(0.9)を
超えれば新しい ID にする。照合できないフレームが 100 を超えた物体を消す(公式どおり、消すときに並びから外すので、次の物体の
判定が 1 回飛ぶことがある)。出力はこのフレームで照合した(新しく作った)物体の、検出の枠。面積が 10 以下の枠は書かない。
形の記号: N = 過去の特徴の数、C = 特徴の次元、K = 物体の数、n = 検出の数。
"""
from dataclasses import dataclass

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler


@dataclass
class HATReIDConfig:
    """HAT の追跡の設定(公式の utils/args.py の既定の値)。

    Attributes:
        det_thresh: 使う検出の確信度の下限(val で選ぶ)。
        newborn_thresh: 新しい ID を作る確信度の下限。
        ema_alpha: 物体の特徴の指数移動平均の、古い特徴の重み。
        cos_sim_thresh: 組にしてよい近さ((cos + 1) / 2)の下限。
        disappear_tolerance: 照合できないフレームの数の上限。
        use_transfer: HAT を使う。
        transferred_similarity_alpha: 写した特徴の近さの重み。
        transfer_hist_len: 物体ごとの過去の特徴の数の上限。
        transfer_factor_thresh: HAT を使う条件(過去の特徴の数 > 物体の数 × この値)。
        history_weight_decay_ratio: 過去の特徴の重みの減衰。
        history_weight_min: LDA の重みの下限。
        min_box_area: 書く枠の面積の下限。
    """
    det_thresh: float = 0.7
    newborn_thresh: float = 0.9
    ema_alpha: float = 0.1
    cos_sim_thresh: float = 0.7
    disappear_tolerance: int = 100
    use_transfer: bool = True
    transferred_similarity_alpha: float = 0.9
    transfer_hist_len: int = 60
    transfer_factor_thresh: float = 4.0
    history_weight_decay_ratio: float = 0.9
    history_weight_min: float = 0.0
    min_box_area: float = 10.0


class History:
    """過去の特徴と重み(公式の fast_fifo_queue.FIFOQueue)。"""

    def __init__(self, max_len: int, decay: float):
        self.max_len, self.decay = max_len, decay
        self.features = self.weights = None

    def add(self, feature: torch.Tensor) -> None:
        """特徴を加え、全部の重みに減衰をかけ、古いものを捨てる。"""
        if self.features is None:
            self.features, self.weights = feature[None], torch.tensor([1.0])
        else:
            self.features = torch.cat((self.features, feature[None]))
            self.weights = torch.cat((self.weights, torch.tensor([1.0])))
        self.weights = self.weights * self.decay
        if len(self.features) > self.max_len:
            self.features, self.weights = self.features[-self.max_len:], self.weights[-self.max_len:]


def _shrinkage(X: torch.Tensor) -> float:
    """Ledoit-Wolf の縮小の量(公式の LDA._get_shrinkage。X は標準化したもの)。"""
    n, c = X.shape
    X2 = X ** 2
    emp_trace = torch.sum(X2, dim=0) / n
    mu = torch.sum(emp_trace) / c
    beta_ = torch.sum(X2.T @ X2)
    delta_ = torch.sum((X.T @ X) ** 2) / n ** 2
    beta = 1.0 / (c * n) * (beta_ / n - delta_)
    delta = (delta_ - 2.0 * mu * emp_trace.sum() + c * mu ** 2) / c
    beta = min(beta, delta)
    return 0 if beta == 0 else beta / delta


def _class_cov(X: torch.Tensor) -> torch.Tensor:
    """1 つの物体の縮小推定の共分散(公式の LDA._get_cov: 標準化 → 縮小 → 元の尺度に戻す。重みは使わない)。"""
    sc = StandardScaler()
    Xs = torch.tensor(sc.fit_transform(X.numpy()), dtype=torch.float32)
    s = _shrinkage(Xs)
    cov = Xs.T @ Xs / Xs.shape[0]
    mu = torch.sum(torch.trace(cov)) / cov.shape[0]
    cov = (1 - s) * cov
    d = torch.arange(cov.shape[0])
    cov[d, d] += s * mu
    scale = torch.tensor(sc.scale_, dtype=torch.float32)
    return scale[:, None] * cov * scale[None, :]


class LDAProjection:
    """公式の LDA(use_shrinkage=True・use_standard_scaler=True・use_sample_average=True)を CPU の float32 で。"""

    def __init__(self, weight_min: float = 0.0):
        self.weight_min = weight_min
        self.scaler = StandardScaler()
        self.proj = None

    def fit(self, X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> None:
        """過去の特徴 X (N, C)・物体 y (N,)・重み w (N,) から写す行列を求める。"""
        X, w = X.float(), torch.clamp(w.float(), min=self.weight_min)
        classes = torch.unique(y).tolist()
        self.scaler.fit(X.numpy())
        X = torch.tensor(self.scaler.transform(X.numpy()), dtype=torch.float32)
        n, c = X.shape
        Sw = torch.zeros((c, c))
        for k in classes:
            Xk = X[y == k]
            Sw += (len(Xk) / n) * _class_cov(Xk)
        means = torch.stack([torch.sum(w[y == k][:, None] * X[y == k], 0) / torch.sum(w[y == k]) for k in classes])
        overall = torch.sum(w[:, None] * X, 0) / torch.sum(w)
        _, inv = torch.unique(y, sorted=True, return_inverse=True)
        cnt = torch.zeros(len(classes)).index_add_(0, inv, w)  # 物体ごとの重みの和
        diff = means - overall
        Sb = torch.sum(cnt[:, None, None] * (diff[:, :, None] @ diff[:, None, :]), dim=0)
        vals, vecs = scipy.linalg.eigh(Sb.numpy(), Sw.numpy())
        vals, vecs = torch.tensor(vals, dtype=torch.float32), torch.tensor(vecs, dtype=torch.float32)
        self.proj = vecs[:, torch.argsort(vals, descending=True)][:, :len(classes) - 1]

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """特徴を写す (M, C) → (M, K − 1)。"""
        return torch.tensor(self.scaler.transform(X.float().numpy()), dtype=torch.float32) @ self.proj


class HATTrack:
    """追跡している物体(公式の ReIDTracker)。"""

    def __init__(self, feat: torch.Tensor, det: np.ndarray, frame: int, track_id: int, c: HATReIDConfig, extra: dict):
        self.track_id = track_id
        self.disappear = 0
        self.last_update = frame
        self.last_observation = det[:4]
        self.score, self.extra = float(det[4]), extra
        self.ema = feat
        self.alpha = c.ema_alpha
        self.history = History(c.transfer_hist_len, c.history_weight_decay_ratio)
        self.history.add(feat)

    def update(self, feat: torch.Tensor | None = None, det: np.ndarray | None = None, frame: int | None = None,
               extra: dict | None = None) -> None:
        """照合した検出で更新する(None は見失い)。"""
        if feat is None:
            self.disappear += 1
            return
        self.ema = self.alpha * self.ema + (1 - self.alpha) * feat
        self.disappear = 0
        self.last_update = frame
        self.last_observation = det[:4]
        self.score, self.extra = float(det[4]), extra
        self.history.add(feat)

    @property
    def box(self) -> np.ndarray:
        """出力の枠 (左, 上, 幅, 高さ)。"""
        b = self.last_observation
        return np.r_[b[:2], b[2:4] - b[:2]]


class HATReIDTracker:
    """HAT + 見た目の特徴だけの追跡(公式の EmaHatReID)。ByteTracker と同じ呼び方(update・keep_output)。

    Args:
        cfg: 設定。
        fps: 動画のフレームの速さ(使わない)。
    """

    def __init__(self, cfg: HATReIDConfig, fps: float = 30.0):
        self.cfg = cfg
        self.tracks: list[HATTrack] = []
        self.lda = LDAProjection(cfg.history_weight_min)
        self.frame, self.next_id = 0, 1

    def update(self, boxes: np.ndarray, scores: np.ndarray, extras: list[dict] | None = None) -> list[HATTrack]:
        """1 フレーム分を処理する(公式の EmaHatReID.update)。

        Args:
            boxes: 検出の枠 (N, 4) の (左, 上, 幅, 高さ)。
            scores: 確信度 (N,)。
            extras: 検出ごとの情報(L2 で正規化する前の見た目の特徴 "feat" を持つ)。

        Returns:
            このフレームで照合した(新しく作った)物体。
        """
        c = self.cfg
        self.frame += 1
        keep = np.nonzero(scores > c.det_thresh)[0] if len(scores) else np.empty(0, dtype=int)
        dets = np.array([np.r_[boxes[i][:2], boxes[i][:2] + boxes[i][2:], scores[i]] for i in keep]).reshape(-1, 5)
        dext = [extras[i] for i in keep]
        feats = torch.stack([F.normalize(torch.as_tensor(np.asarray(e["feat"], np.float32)), dim=-1) for e in dext]) \
            if dext else torch.zeros((0, 1))  # 公式の FastReID の特徴は正規化して渡す
        hist = torch.stack([t.ema.clone() for t in self.tracks]) if self.tracks else None
        curr = feats.clone()
        h_ids, h_feats, h_w = [], [], []
        for t in self.tracks:
            h_ids += [t.track_id] * len(t.history.features)
            h_feats.append(t.history.features)
            h_w.append(t.history.weights)
        do_transfer = c.use_transfer and len(h_ids) > c.transfer_factor_thresh * len(self.tracks)
        un_curr, un_hist = curr.clone(), (hist.clone() if hist is not None else None)
        if do_transfer and len(curr) and hist is not None and len(hist):
            Xh, wh = torch.cat(h_feats), torch.cat(h_w)
            keep_dim = ~(torch.cat([Xh, curr]) == 0).all(dim=0)  # 全部 0 の次元を除く
            self.lda.fit(Xh[:, keep_dim], torch.tensor(h_ids), wh)
            hist, curr = self.lda.transform(hist[:, keep_dim]), self.lda.transform(curr[:, keep_dim])
        if hist is None or len(curr) == 0 or len(hist) == 0:
            matches, u_det, u_trk = np.empty((0, 2), int), np.arange(len(curr)), np.empty((0,), int)
        else:
            cos = F.normalize(curr, dim=-1) @ F.normalize(hist, dim=-1).T
            if do_transfer and c.transferred_similarity_alpha < 1.0:
                cos0 = F.normalize(un_curr, dim=-1) @ F.normalize(un_hist, dim=-1).T
                cos = c.transferred_similarity_alpha * cos + (1 - c.transferred_similarity_alpha) * cos0.to(cos.dtype)
            cos = (cos + 1) / 2
            r, k = linear_sum_assignment(-cos)
            pairs = np.stack([r, k], axis=1)
            u_det = [d for d in range(len(curr)) if d not in pairs[:, 0]]
            u_trk = [t for t in range(len(hist)) if t not in pairs[:, 1]]
            matches = []
            for d, t in pairs:
                if cos[d, t] < c.cos_sim_thresh:
                    u_det.append(d)
                    u_trk.append(t)
                else:
                    matches.append((d, t))
            matches = np.array(matches, int).reshape(-1, 2)
        for d, t in matches:
            self.tracks[t].update(feats[d], dets[d], self.frame, dext[d])
        for d in u_det:
            if np.float32(dets[d, 4]) > c.newborn_thresh:  # 公式は float32 の tensor の確信度で比べる
                self.tracks.append(HATTrack(feats[d], dets[d], self.frame, self.next_id, c, dext[d]))
                self.next_id += 1
        for t in u_trk:
            self.tracks[t].update()
        out = []
        for i, t in enumerate(self.tracks):  # 公式どおり、並びを回しながら消す
            if t.last_update == self.frame:
                out.append(t)
            if t.disappear > c.disappear_tolerance:
                self.tracks.pop(i)
        return out

    def keep_output(self, t: HATTrack) -> bool:
        """出力に書くか(公式の評価: 面積が min_box_area を超える)。"""
        w, h = t.box[2:]
        return w * h > self.cfg.min_box_area
