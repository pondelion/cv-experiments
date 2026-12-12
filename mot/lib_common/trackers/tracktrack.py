"""TrackTrack(Shim ら CVPR 2025、"Focusing on Tracks for Online Multi-Object Tracking")。mot/exp00201 の U4。

公式(kamkyu94/TrackTrack の "3. Tracker/trackers/" と run.py・utils/etc.py の set_parameters)の規則を自作したもの(公式の追跡器に
同じ検出・特徴・カメラの動きを入れて、出力が一致することを確かめた)。
    - TPA(Track-Perspective-Based Association): 物体と検出の費用 = 0.5 × (1 − 高さの IoU × IoU) + 0.5 × (1 − cos)
      + 0.1 × |物体の確信度の予測 − 検出の確信度| + 0.05 × 動きの向きの違い(枠の 4 隅ごと、検出の確信度をかける)。
      確信度の低い検出には +0.2、ゆるい NMS(0.95)でだけ残った検出には +0.4 を足す。IoU が 0.1 以下の組は 1。
      物体の側と検出の側の両方で一番小さい組を、閾値(match_thr)未満なら組にし、閾値を 0.05 ずつ下げながら繰り返す
    - TAI(Track-Aware Initialization): 新しい物体を、確信度が init_thr を超え、今の物体とも、より確信度の高い新しい候補とも
      高さの IoU × IoU が 0.55 以下の検出からだけ作る
    - カルマンフィルタ: 状態は (中心 x, 中心 y, 幅, 高さ) とその速さ。雑音は枠の大きさに比例し、観測の雑音に (1 − 確信度) をかける
      (NSA)。DanceTrack では、追跡中でない物体の幅・高さの速さを 0 にしてから予測する
    - 物体の特徴: 指数移動平均(係数 0.95 + 0.05 × (1 − 確信度))、毎回 L2 で正規化
    - CMC: フレームごとの画像全体の動き(公式は BoT-SORT の GMC のファイル。ここは gmc.py で同じ計算)
MOT の仕組み(ID の管理): 物体は「新しい」→ 3 回照合で「追跡中」。追跡中・見失い中の物体を全部の検出と照合した後、新しい物体を
残った確信度の高い検出と照合し、照合できなかった新しい物体は消す。見失ってからのフレームが max_time_lost(動画のフレームの速さ × 2)
を超えた物体を消す。検出がないフレームでは新しい物体を消し、全部を見失い中にする。出力は追跡中の物体の、カルマンフィルタの枠
(面積 100 以下と、MOT17 では幅 ÷ 高さ > 1.6 を除く)。公式の後処理(AFLink・ガウスの補間)は追跡の手法の外なので使わない。
閾値(公式の set_parameters): MOT17 は det_thr 0.6・init_thr 0.7・match_thr 0.7、それ以外(DanceTrack・KITTI MOTS。公式は
MOT17・MOT20 以外を DanceTrack の値にする)は det_thr 0.6・init_thr 0.6・match_thr 0.8(val の値)。det_thr は val で選ぶ。
形の記号: m = 物体の数、n = 検出の数、C = 特徴の次元。
"""
from dataclasses import dataclass

import numpy as np
import scipy.linalg


@dataclass
class TrackTrackConfig:
    """TrackTrack の設定(公式の run.py の既定の値と set_parameters)。

    Attributes:
        det_thr: 確信度の高い検出の下限(val で選ぶ)。
        init_thr: 新しい物体を作る確信度の下限。
        match_thr: 組にしてよい費用の上限(最初の値)。
        penalty_p: 確信度の低い検出の費用に足す値。
        penalty_q: ゆるい NMS でだけ残った検出の費用に足す値。
        reduce_step: 繰り返しで閾値を下げる量。
        tai_thr: TAI の重なりの上限。
        min_len: 「追跡中」になるまでの照合の回数。
        min_box_area: 書く枠の面積の下限。
        max_aspect: 書く枠の幅 ÷ 高さの上限(MOT17 だけ。None なら制限なし)。
        dance: DanceTrack の動き(追跡中でない物体の幅・高さの速さを 0 にする)。
        min_score: 使う検出の確信度の下限(公式の検出器の conf 0.1。見た目の特徴もこれを超える検出だけにある)。
        set_relative: VLA-ReID(README の L11)の見た目の項の置き換え。(物体の特徴 (T, D), 検出の特徴 (N, D)) → 類似度 (T, N)
            の関数(FCAE + CAS の後の内積)。None なら公式の TrackTrack の cos の距離。与えたときは VLA-ReID の公式
            (srie_mode replace・srie_norm minmax)と同じく、その照合の全部の組の最小・最大で 0〜1 にした距離 1 − (S − 最小) /
            (最大 − 最小 + 1e-6) を cos の距離の代わりに使う。
    """
    det_thr: float = 0.6
    init_thr: float = 0.7
    match_thr: float = 0.7
    penalty_p: float = 0.20
    penalty_q: float = 0.40
    reduce_step: float = 0.05
    tai_thr: float = 0.55
    min_len: int = 3
    min_box_area: float = 100.0
    max_aspect: float | None = 1.6
    dance: bool = False
    min_score: float = 0.1
    set_relative: object = None


NEW, TRACKED, LOST, REMOVED = 0, 1, 2, 3


class NSAKalman:
    """公式の trackers/kalman_filter.KalmanFilter(雑音は枠の大きさに比例、観測の雑音に (1 − 確信度))。"""

    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = 1
        self.H = np.eye(4, 8)
        self.motion_cov = np.eye(8)
        self.motion_cov[:4, :4] *= 1.0 / 20
        self.motion_cov[4:, 4:] *= 1.0 / 160
        self.innov_cov = np.eye(4) * (1.0 / 20)

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[z, np.zeros_like(z)]
        cov = np.eye(8)
        cov[:4, :4] *= 2.0
        cov[4:, 4:] *= 10.0
        cov[[0, 2, 4, 6], [0, 2, 4, 6]] *= mean[2]
        cov[[1, 3, 5, 7], [1, 3, 5, 7]] *= mean[3]
        return mean, np.square(cov)

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = self.F @ mean
        q = self.motion_cov.copy()
        q[[0, 2, 4, 6], [0, 2, 4, 6]] *= mean[2]
        q[[1, 3, 5, 7], [1, 3, 5, 7]] *= mean[3]
        return mean, np.linalg.multi_dot((self.F, cov, self.F.T)) + np.square(q)

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray, conf: float) -> tuple[np.ndarray, np.ndarray]:
        pm = self.H @ mean
        r = self.innov_cov.copy()
        r[[0, 2], [0, 2]] *= pm[2]
        r[[1, 3], [1, 3]] *= pm[3]
        r = np.square(r) * (1 - conf)
        pc = np.linalg.multi_dot((self.H, cov, self.H.T)) + r
        chol, lower = scipy.linalg.cho_factor(pc, lower=True, check_finite=False)
        K = scipy.linalg.cho_solve((chol, lower), np.dot(cov, self.H.T).T, check_finite=False).T
        return mean + np.dot(z - pm, K.T), cov - np.linalg.multi_dot((K, pc, K.T))


def corner_velocity(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """枠 b1 から b2 への 4 隅(左上・左下・右上・右下)の単位の動き (4, 2)(公式の get_vel)。"""
    d = b2 - b1
    n_lt, n_lb = np.sqrt(d[0] ** 2 + d[1] ** 2) + 1e-5, np.sqrt(d[0] ** 2 + d[3] ** 2) + 1e-5
    n_rt, n_rb = np.sqrt(d[2] ** 2 + d[1] ** 2) + 1e-5, np.sqrt(d[2] ** 2 + d[3] ** 2) + 1e-5
    return np.stack([np.array([d[0], d[1]]) / n_lt, np.array([d[0], d[3]]) / n_lb,
                     np.array([d[2], d[1]]) / n_rt, np.array([d[2], d[3]]) / n_rb])


class TTTrack:
    """検出 / 追跡している物体(公式の Track)。

    Args:
        det: (左, 上, 右, 下, 確信度)。
        feat: L2 で正規化した特徴 (C,)。
        c: 設定。
        extra: 出力に持たせる情報。
    """

    def __init__(self, det: np.ndarray, feat: np.ndarray, c: TrackTrackConfig, extra: dict):
        self.c = c
        self.box_ = det[:4].copy()
        self.score = float(det[4])
        self.history: dict[int, list] = {}
        self.kf = None
        self.mean = self.cov = None
        self.velocity = np.zeros((4, 2))
        self.feat = feat[None, :].copy()
        self.track_id, self.end_frame, self.state = 0, 0, NEW
        self.extra = extra

    def update_features(self, feat: np.ndarray, score: float) -> None:
        beta = 0.95 + 0.05 * (1 - score)
        self.feat = beta * self.feat + (1 - beta) * feat
        self.feat /= np.linalg.norm(self.feat)

    def initiate(self, frame: int, counter: list) -> None:
        counter[0] += 1
        self.track_id = counter[0]
        self.kf = NSAKalman()
        self.mean, self.cov = self.kf.initiate(self.cxcywh.copy())
        self.history[frame] = [self.box_.copy(), self.score, self.mean.copy(), self.cov.copy(), self.feat.copy()]
        self.end_frame = frame
        self.state = NEW

    def predict(self) -> None:
        if self.state != TRACKED and self.c.dance:
            self.mean[6] = 0
            self.mean[7] = 0
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)

    def update(self, frame: int, d: "TTTrack") -> None:
        self.mean, self.cov = self.kf.update(self.mean, self.cov, d.cxcywh.copy(), d.score)
        self.update_features(d.feat.copy(), d.score)
        self.history[frame] = [d.box_.copy(), d.score, self.mean.copy(), self.cov.copy(), self.feat.copy()]
        self.velocity = np.zeros((4, 2))
        for dt in range(1, 4):
            self.velocity += corner_velocity(prev_box(self.history, frame, dt).copy(), d.x1y1x2y2) / dt
        self.velocity /= 3
        self.box_ = d.box_.copy()
        self.score = d.score
        self.end_frame = frame
        self.state = TRACKED if len(self.history) >= self.c.min_len else NEW
        self.extra = d.extra

    @property
    def cxcywh(self) -> np.ndarray:
        if self.mean is None:
            b = self.box_
            return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])
        return np.array([self.mean[0], self.mean[1], self.mean[2], self.mean[3]])

    @property
    def x1y1x2y2(self) -> np.ndarray:
        if self.mean is None:
            return self.box_[:4].copy()
        m = self.mean
        return np.array([m[0] - m[2] / 2, m[1] - m[3] / 2, m[0] + m[2] / 2, m[1] + m[3] / 2])

    @property
    def box(self) -> np.ndarray:
        """出力の枠 (左, 上, 幅, 高さ)(公式の x1y1wh。カルマンフィルタの状態)。"""
        if self.mean is None:
            b = self.box_
            return np.array([b[0], b[1], b[2] - b[0], b[3] - b[1]])
        m = self.mean
        return np.array([m[0] - m[2] / 2, m[1] - m[3] / 2, m[2], m[3]])


def prev_box(history: dict, frame: int, dt: int) -> np.ndarray:
    """dt フレーム前の観測の枠(なければ最も新しい)(公式の get_prev_box)。"""
    return history[frame - dt][0] if frame - dt in history else history[max(history)][0]


def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU(公式の bbox_overlaps。画素の +1 の数え方)。"""
    out = np.zeros((len(a), len(b)))
    for j in range(len(b)):
        area_b = (b[j, 2] - b[j, 0] + 1) * (b[j, 3] - b[j, 1] + 1)
        for i in range(len(a)):
            iw = min(a[i, 2], b[j, 2]) - max(a[i, 0], b[j, 0]) + 1
            if iw > 0:
                ih = min(a[i, 3], b[j, 3]) - max(a[i, 1], b[j, 1]) + 1
                if ih > 0:
                    ua = (a[i, 2] - a[i, 0] + 1) * (a[i, 3] - a[i, 1] + 1) + area_b - iw * ih
                    out[i, j] = iw * ih / ua
    return out


def iou_distance(ta: list, tb: list) -> tuple[np.ndarray, np.ndarray]:
    """(IoU, 1 − 高さの IoU × IoU)(公式の iou_distance)。"""
    a = np.ascontiguousarray([t.x1y1x2y2 for t in ta], dtype=np.float64)
    b = np.ascontiguousarray([t.x1y1x2y2 for t in tb], dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        s = np.zeros((len(a), len(b)))
        return s, 1 - s
    h = np.minimum(a[:, 3:4], b[:, 3:4].T) - np.maximum(a[:, 1:2], b[:, 1:2].T)
    h /= np.maximum(a[:, 3:4], b[:, 3:4].T) - np.minimum(a[:, 1:2], b[:, 1:2].T)
    s = overlaps(a, b)
    return s, 1 - h * s


def cos_distance(tracks: list, dets: list) -> np.ndarray:
    if len(tracks) == 0 or len(dets) == 0:
        return np.ones((len(tracks), len(dets)))
    t = np.concatenate([x.feat for x in tracks])
    d = np.concatenate([x.feat for x in dets])
    return np.clip(1 - t @ d.T, 0.0, 1.0)


def set_relative_distance(tracks: list, dets: list, score) -> np.ndarray:
    """VLA-ReID の見た目の距離(公式の SrieScorer.score_dist、norm = minmax)。

    Args:
        tracks: 物体の並び。
        dets: 検出の並び。
        score: TrackTrackConfig.set_relative の関数。

    Returns:
        (T, N) の距離(空なら 0.5。公式と同じ)。
    """
    if len(tracks) == 0 or len(dets) == 0:
        return np.ones((len(tracks), len(dets))) * 0.5
    s = score(np.concatenate([x.feat for x in tracks]), np.concatenate([x.feat for x in dets]))
    return 1.0 - (s - s.min()) / (s.max() - s.min() + 1e-6)


def conf_distance(tracks: list, dets: list) -> np.ndarray:
    if len(tracks) == 0 or len(dets) == 0:
        return np.ones((len(tracks), len(dets)))
    prev = []
    for t in tracks:
        ks = sorted(t.history, reverse=True)
        prev.append(t.history[ks[min(1, len(ks) - 1)]][1])
    ts = np.array([t.score for t in tracks])
    ts += ts - np.array(prev)
    return np.abs(ts[:, None] - np.array([d.score for d in dets])[None, :])


def angle_distance(tracks: list, dets: list, frame: int, dt: int = 3) -> np.ndarray:
    if len(tracks) == 0 or len(dets) == 0:
        return np.ones((len(tracks), len(dets)))
    b1 = np.stack([prev_box(t.history, frame, dt) for t in tracks])[:, None, :]
    b2 = np.stack([d.x1y1x2y2 for d in dets])[None, :, :]
    d = b2 - b1
    n_lt = np.sqrt(d[:, :, 0:1] ** 2 + d[:, :, 1:2] ** 2) + 1e-5
    n_lb = np.sqrt(d[:, :, 0:1] ** 2 + d[:, :, 3:4] ** 2) + 1e-5
    n_rt = np.sqrt(d[:, :, 2:3] ** 2 + d[:, :, 1:2] ** 2) + 1e-5
    n_rb = np.sqrt(d[:, :, 2:3] ** 2 + d[:, :, 3:4] ** 2) + 1e-5
    vtd = np.stack([np.stack([d[:, :, 0], d[:, :, 1]], -1) / n_lt, np.stack([d[:, :, 0], d[:, :, 3]], -1) / n_lb,
                    np.stack([d[:, :, 2], d[:, :, 1]], -1) / n_rt, np.stack([d[:, :, 2], d[:, :, 3]], -1) / n_rb], axis=2)
    vt = np.stack([t.velocity for t in tracks])[:, None]
    ang = 0
    for k in range(vt.shape[2]):
        vx = np.repeat(vt[:, :, k, 0], vtd.shape[1], axis=1)
        vy = np.repeat(vt[:, :, k, 1], vtd.shape[1], axis=1)
        a = vx * vtd[:, :, k, 0] + vy * vtd[:, :, k, 1]
        ang += np.abs(np.arccos(np.clip(a, -1, 1))) / np.pi / 4
    return ang * np.array([x.score for x in dets])[None, :]


def mutual_min(cost: np.ndarray, thr: float) -> list:
    """物体の側と検出の側の両方で一番小さい組(公式の associate)。"""
    out = []
    if cost.shape[0] > 0 and cost.shape[1] > 0:
        md, mt = np.argmin(cost, axis=1), np.argmin(cost, axis=0)
        for t, d in enumerate(md):
            if mt[d] == t and cost[t, d] < thr:
                out.append([t, d])
    return out


def iterative_assignment(tracks, high, low, deleted, c: TrackTrackConfig, frame: int):
    """TPA(公式の iterative_assignment)。

    Returns:
        (組 [物体, 検出], 組にならなかった物体, 組にならなかった検出)。検出の番号は high + low + deleted の並び。
    """
    dets = high + low + deleted
    iou_sim, iou_dist = iou_distance(tracks, dets)
    app = cos_distance(tracks, dets) if c.set_relative is None else set_relative_distance(tracks, dets, c.set_relative)
    cost = 0.50 * iou_dist + 0.50 * app
    cost += 0.10 * conf_distance(tracks, dets) + 0.05 * angle_distance(tracks, dets, frame)
    cost[:, len(high):len(high + low)] += c.penalty_p
    cost[:, len(high + low):] += c.penalty_q
    cost[iou_sim <= 0.10] = 1.0
    cost = np.clip(cost, 0, 1)
    thr, matches = c.match_thr, []
    while True:
        m = mutual_min(cost, thr)
        thr -= c.reduce_step
        if len(m) == 0:
            break
        matches += m
        for t, d in matches:
            cost[t, :] = 1.0
            cost[:, d] = 1.0
    mt, md = [t for t, _ in matches], [d for _, d in matches]
    return matches, [t for t in range(len(tracks)) if t not in mt], [d for d in range(len(dets)) if d not in md]


def track_aware_nms(sims: np.ndarray, scores: np.ndarray, num_tracks: int, nms_thr: float, score_thr: float) -> np.ndarray:
    """TAI(公式の track_aware_nms)。"""
    nd = len(sims) - num_tracks
    allow = np.ones(nd) * (scores > score_thr)
    for i in range(nd):
        if allow[i] == 0:
            continue
        if num_tracks > 0 and np.max(sims[num_tracks + i, :num_tracks]) > nms_thr:
            allow[i] = 0
            continue
        for j in range(nd):
            if i != j and allow[j] == 1 and scores[i] > scores[j] and sims[num_tracks + i, num_tracks + j] > nms_thr:
                allow[j] = 0
    return allow == 1


def apply_cmc(tracks: list, warp: np.ndarray) -> None:
    """カメラの動きで状態を写す(公式の apply_cmc)。"""
    if len(tracks) == 0:
        return
    rot8 = np.kron(np.eye(4), warp[:, :2])
    for t in tracks:
        m = rot8 @ t.mean.copy()
        m[:2] += warp[:, 2]
        t.mean, t.cov = m, rot8 @ t.cov @ rot8.T


class TrackTrackTracker:
    """TrackTrack の追跡(1 本の動画ごとに作り直す)。ByteTracker と同じ呼び方(update・keep_output)。

    Args:
        cfg: 設定。
        fps: 動画のフレームの速さ(見失いの上限 = fps × 2)。
        affines: フレームごとのカメラの動き (T, 2, 3)(gmc.py)。
    """

    needs_affines = True

    def __init__(self, cfg: TrackTrackConfig, fps: float = 30.0, affines: np.ndarray | None = None):
        self.cfg, self.affines = cfg, affines
        self.max_time_lost = int(fps) * 2
        self.tracks: list[TTTrack] = []
        self.frame = 0
        self.counter = [0]

    def _warp(self) -> np.ndarray:
        return self.affines[self.frame - 1] if self.affines is not None else np.eye(2, 3)

    def _init_tracks(self, dets: list) -> None:
        alive = [t for t in self.tracks if t.state in (TRACKED, NEW)]
        sims = iou_distance(alive + dets, alive + dets)[0]
        scores = np.array([d.score for d in dets])
        for k, ok in enumerate(track_aware_nms(sims, scores, len(alive), self.cfg.tai_thr, self.cfg.init_thr)):
            if ok:
                dets[k].initiate(self.frame, self.counter)
                self.tracks.append(dets[k])

    def update(self, boxes: np.ndarray, scores: np.ndarray, extras: list[dict] | None = None) -> list[TTTrack]:
        """1 フレーム分を処理する(公式の Tracker.update。検出がなければ update_without_detections)。

        Args:
            boxes: 検出の枠 (N, 4) の (左, 上, 幅, 高さ)(確信度 0.1 を超えるもの。公式の検出器の下限と同じ)。
            scores: 確信度 (N,)。
            extras: 検出ごとの情報(見た目の特徴 "feat")。

        Returns:
            追跡中の物体。
        """
        c = self.cfg
        keep = np.nonzero(scores > c.min_score)[0] if len(scores) else np.empty(0, dtype=int)  # 公式の検出器の下限(0.1)
        if len(keep) == 0:
            return self._update_without_detections()
        boxes, scores, extras = boxes[keep], scores[keep], [extras[i] for i in keep]
        self.frame += 1
        d_arr = np.c_[boxes[:, :2], boxes[:, :2] + boxes[:, 2:], scores]
        dets = [TTTrack(d_arr[i], self._feat(extras[i]), c, extras[i]) for i in range(len(d_arr))]
        deleted: list = []  # ゆるい NMS(0.95)でだけ残った検出。この exp の検出は NMS をかけていないので 0 個(README に書く)
        high = [d for d in dets if d.score > c.det_thr]
        low = [d for d in dets if d.score <= c.det_thr]
        del_high = [d for d in deleted if d.score > c.det_thr]
        tl = [t for t in self.tracks if t.state in (TRACKED, LOST)]
        new = [t for t in self.tracks if t.state == NEW]
        w = self._warp()
        apply_cmc(tl, w)
        apply_cmc(new, w)
        for t in tl:
            t.predict()
        for t in new:
            t.predict()
        all_dets = high + low + del_high
        m, u_t, u_d = iterative_assignment(tl, high, low, del_high, c, self.frame)
        for t, d in m:
            tl[t].update(self.frame, all_dets[d])
        for t in u_t:
            tl[t].state = LOST
        high_left = [all_dets[i] for i in u_d if i < len(high)]
        m, u_t, u_d = iterative_assignment(new, high_left, [], [], c, self.frame)
        for t, d in m:
            new[t].update(self.frame, high_left[d])
        for t in u_t:
            new[t].state = REMOVED
        for t in self.tracks:
            if self.frame - t.end_frame > self.max_time_lost:
                t.state = REMOVED
        self.tracks = [t for t in self.tracks if t.state != REMOVED]
        self._init_tracks([high_left[k] for k in u_d])
        return [t for t in self.tracks if t.state == TRACKED]

    def _update_without_detections(self) -> list:
        self.frame += 1
        self.tracks = [t for t in self.tracks if t.state != NEW]
        apply_cmc(self.tracks, self._warp())
        for t in self.tracks:
            t.predict()
        for t in self.tracks:
            t.state = LOST
        for t in self.tracks:
            if self.frame - t.end_frame > self.max_time_lost:
                t.state = REMOVED
        self.tracks = [t for t in self.tracks if t.state != REMOVED]
        return []

    @staticmethod
    def _feat(extra: dict) -> np.ndarray:
        f = np.asarray(extra["feat"], np.float64)
        return f / np.linalg.norm(f)

    def keep_output(self, t: TTTrack) -> bool:
        """出力に書くか(公式の run.py: ID が 0 より大きく、面積が min_box_area を超え、MOT17 では縦長)。"""
        w, h = t.box[2:]
        if self.cfg.max_aspect is not None and w / h > self.cfg.max_aspect:
            return False
        return t.track_id > 0 and w * h > self.cfg.min_box_area
