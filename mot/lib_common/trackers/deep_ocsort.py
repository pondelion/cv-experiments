"""Deep OC-SORT(Maggiolino ら ICIP 2023、"Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification")。mot/exp00201 の U2。

公式(GerardMaggiolino/Deep-OC-SORT の trackers/integrated_ocsort_embedding/。main.py が使うもの)の既定の設定の規則を自作したもの
(公式の追跡器に同じ検出・特徴・カメラの動きを入れて、出力が一致することを確かめた)。OC-SORT(ocsort.py)との違い:
    - カルマンフィルタ(公式の new_kf): 状態は (中心 x, 中心 y, 幅, 高さ) とその速さの 8 次元。予測の雑音と観測の雑音を、枠の幅・高さに
      比例させる(予測: 位置・大きさ (w/20)²・(h/20)²、速さ (w/160)²・(h/160)²。観測: (w/20)²・(h/20)²)。見失って再び照合できたときの
      やり直し(ORU)は OC-SORT と同じ(公式の実装どおり、やり直しの更新は単位の観測の雑音、予測は単位の予測の雑音)
    - CMC(カメラの動きの補正): フレームごとの画像全体の動き(gmc.py。公式の既定が読む BoT-SORT の GMC と同じ計算)で、全部の物体の
      状態・最後の観測・動きの向きに使う過去の観測を写してから予測する
    - 見た目の特徴(公式の既定は grid): 枠を縦に 3 等分した部分ごとの特徴(L2 で正規化)。検出と物体の見た目の近さ = 3 × 3 の cos の
      各列の最大のどれもが 0.55 を超えれば、その最大、超えなければ 0
    - 照合の費用 = IoU + 動きの向きの一致(OCM、inertia 0.2)+ 見た目の近さ × 重み。重み(AW)= 0.75 + 行と列それぞれで
      「1 番目と 2 番目の近さの差(最大 0.5)」の半分ずつ(区別しやすい物体ほど見た目を重くする)。IoU が 0.3 を超える組が
      1 対 1 に決まるときは IoU だけで組にする。組にした後、IoU が 0.3 未満の組は捨てる
    - 物体の特徴の更新(DA): 指数移動平均の係数 = 0.95 + 0.05 × (1 − 信頼)、信頼 = (確信度 − det_thresh) / (1 − det_thresh)
      (確信度の低い検出ほど古い特徴を残す)。更新の後、全体で L2 で正規化する(grid でも 3 つまとめた大きさで割る。公式どおり)
    - 2 段目(OCR)は OC-SORT と同じ(最後の観測の枠と IoU、特徴も更新する)
MOT の仕組み(ID の管理)は OC-SORT と同じ: 確信度が det_thresh(0.6)を超える検出だけを使う。照合できなかった物体は max_age(30)
フレームまで残す。新しい物体は min_hits(3)回続けて照合できたら出す(動画の最初の 3 フレームは全部出す)。出力は最後の観測の枠。
形の記号: n = 検出の数、m = 物体の数、P = 見た目の特徴の部分の数(grid は 3)、C = 特徴の次元。
"""
import copy
from dataclasses import dataclass

import numpy as np
from scipy.spatial import distance as spd

from mot.lib_common.trackers.sort import iou_xyxy, lap_assignment

PLACEHOLDER = np.array([-1.0, -1.0, -1.0, -1.0, -1.0])


@dataclass
class DeepOCSortConfig:
    """Deep OC-SORT の設定(公式の main.py・args.py の既定の値)。

    Attributes:
        det_thresh: 使う検出の確信度の下限(公式の track_thresh 0.6。val で選ぶ)。
        max_age: 見失った物体を残すフレームの数。
        min_hits: 出力を始めるまでに続けて照合する回数。
        iou_threshold: 組にしてよい IoU の下限。
        delta_t: 動きの向きを測る観測の間隔。
        inertia: 動きの向きの一致の重み。
        w_assoc_emb: 見た目の近さの重みの基本の値。
        alpha_fixed_emb: 特徴の指数移動平均の係数の下限。
        aw_param: AW の差の上限。
        grid: 見た目の特徴を枠の 3 等分ごとに持つ。
        min_box_area: 書く枠の面積の下限(公式の評価の設定)。
        max_aspect: 書く枠の幅 ÷ 高さの上限(歩行者のデータ。None なら制限なし)。
    """
    det_thresh: float = 0.6
    max_age: int = 30
    min_hits: int = 3
    iou_threshold: float = 0.3
    delta_t: int = 3
    inertia: float = 0.2
    w_assoc_emb: float = 0.75
    alpha_fixed_emb: float = 0.95
    aw_param: float = 0.5
    grid: bool = True
    min_box_area: float = 10.0
    max_aspect: float | None = 1.6


def xyxy_to_xywh(b: np.ndarray) -> np.ndarray:
    """(左, 上, 右, 下) → (中心 x, 中心 y, 幅, 高さ) の (4, 1)。"""
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2.0, b[1] + h / 2.0, w, h]).reshape((4, 1))


def xywh_to_xyxy(x: np.ndarray) -> np.ndarray:
    """状態の先頭の 4 つ → (左, 上, 右, 下) の (1, 4)。"""
    cx, cy, w, h = x.reshape(-1)[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]).reshape(1, 4)


def process_noise(w: float, h: float, p: float = 1 / 20, v: float = 1 / 160) -> np.ndarray:
    """予測の雑音(枠の大きさに比例)。"""
    return np.diag(((p * w) ** 2, (p * h) ** 2, (p * w) ** 2, (p * h) ** 2, (v * w) ** 2, (v * h) ** 2, (v * w) ** 2, (v * h) ** 2))


def measurement_noise(w: float, h: float, m: float = 1 / 20) -> np.ndarray:
    """観測の雑音(枠の大きさに比例)。"""
    return np.diag(((m * w) ** 2, (m * h) ** 2, (m * w) ** 2, (m * h) ** 2))


def speed_direction(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """枠 a の中心から枠 b の中心への単位の向き (縦, 横)。"""
    cx1, cy1, cx2, cy2 = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0, (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    speed = np.array([cy2 - cy1, cx2 - cx1])
    return speed / (np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6)


class ORUKalman8:
    """8 次元のカルマンフィルタ + ORU(公式の kalmanfilter.KalmanFilterNew の、使う部分。new_kf=True)。"""

    def __init__(self, z: np.ndarray):
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)
        self.x = np.zeros((8, 1))
        self.x[:4] = z
        self.P = process_noise(z[2, 0], z[3, 0])
        self.P[:4, :4] *= 4
        self.P[4:, 4:] *= 100
        self.Q, self.R = np.eye(8), np.eye(4)
        self.history_obs: list = []
        self.attr_saved = None
        self.observed = False
        self.last_measurement = None

    def predict(self, Q: np.ndarray | None = None) -> None:
        """予測(Q が None なら self.Q)。"""
        Q = self.Q if Q is None else Q
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q

    def apply_affine_correction(self, m: np.ndarray, t: np.ndarray) -> None:
        """状態(と、見失い中に保存した状態)をアフィン変換で写す。"""
        big = np.kron(np.eye(4), m)
        self.x = big @ self.x
        self.x[:2] += t
        self.P = big @ self.P @ big.T
        if not self.observed and self.attr_saved is not None:
            s = self.attr_saved
            s["x"] = big @ s["x"]
            s["x"][:2] += t
            s["P"] = big @ s["P"] @ big.T
            s["last_measurement"][:2] = m @ s["last_measurement"][:2] + t
            s["last_measurement"][2:] = m @ s["last_measurement"][2:]

    def _freeze(self) -> None:
        self.attr_saved = copy.deepcopy(self.__dict__)

    def _unfreeze(self) -> None:
        """見失う前の状態に戻し、最後の観測と今の観測の間を直線で補ってやり直す(公式の unfreeze)。"""
        if self.attr_saved is None:
            return
        new_history = copy.deepcopy(self.history_obs)
        self.__dict__ = self.attr_saved
        self.history_obs = self.history_obs[:-1]
        idx = np.where(np.array([int(d is None) for d in new_history]) == 0)[0]
        i1, i2 = idx[-2], idx[-1]
        x1, y1, w1, h1 = self.last_measurement
        x2, y2, w2, h2 = new_history[i2]
        gap = i2 - i1
        dx, dy, dw, dh = (x2 - x1) / gap, (y2 - y1) / gap, (w2 - w1) / gap, (h2 - h1) / gap
        for i in range(gap):
            box = np.array([x1 + (i + 1) * dx, y1 + (i + 1) * dy, w1 + (i + 1) * dw, h1 + (i + 1) * dh]).reshape((4, 1))
            self.update(box)  # 公式どおり観測の雑音は既定(単位)
            if not i == gap - 1:
                self.predict()  # 公式どおり予測の雑音は既定(単位)

    def update(self, z: np.ndarray | None, R: np.ndarray | None = None) -> None:
        """観測で更新する(None なら見失いとして状態を保存する)。"""
        self.history_obs.append(z)
        if z is None:
            if self.observed:
                self.last_measurement = self.history_obs[-2]
                self._freeze()
            self.observed = False
            return
        if not self.observed:
            self._unfreeze()
        self.observed = True
        R = self.R if R is None else R
        z = np.asarray(z, float).reshape(4, 1)
        y = z - self.H @ self.x
        PHT = self.P @ self.H.T
        S = self.H @ PHT + R
        K = PHT @ np.linalg.inv(S)
        self.x = self.x + K @ y
        IKH = np.eye(8) - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T


class DeepOCSortTrack:
    """追跡している物体(公式の KalmanBoxTracker、new_kf=True)。

    Args:
        det: 検出 (左, 上, 右, 下, 確信度)。
        track_id: ID(1 始まり)。
        delta_t: 動きの向きを測る観測の間隔。
        emb: 見た目の特徴((P, C) か (C,)。正規化したもの)。
        extra: 出力に持たせる情報。
    """

    def __init__(self, det: np.ndarray, track_id: int, delta_t: int, emb: np.ndarray, extra: dict):
        self.kf = ORUKalman8(xyxy_to_xywh(det))
        self.track_id, self.delta_t = track_id, delta_t
        self.time_since_update = self.hits = self.hit_streak = self.age = 0
        self.last_observation = PLACEHOLDER.copy()
        self.observations: dict[int, np.ndarray] = {}
        self.velocity = None
        self.emb = emb
        self.frozen = False
        self.score, self.extra = float(det[4]), extra

    def update(self, det: np.ndarray | None, extra: dict | None = None) -> None:
        """観測で更新する(None は見失い)。"""
        if det is None:
            self.kf.update(None)
            self.frozen = True
            return
        self.frozen = False
        if self.last_observation.sum() >= 0:
            prev = None
            for dt in range(self.delta_t, 0, -1):
                if self.age - dt in self.observations:
                    prev = self.observations[self.age - dt]
                    break
            if prev is None:
                prev = self.last_observation
            self.velocity = speed_direction(prev, det)
        self.last_observation = det
        self.observations[self.age] = det
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(xyxy_to_xywh(det), R=measurement_noise(self.kf.x[2, 0], self.kf.x[3, 0]))
        self.score = float(det[4])
        if extra is not None:
            self.extra = extra

    def update_emb(self, emb: np.ndarray, alpha: float) -> None:
        """特徴の指数移動平均(全体の L2 で正規化)。"""
        self.emb = alpha * self.emb + (1 - alpha) * emb
        self.emb /= np.linalg.norm(self.emb)

    def apply_affine_correction(self, affine: np.ndarray) -> None:
        """カメラの動きで、最後の観測・動きの向きに使う観測・状態を写す。"""
        m, t = affine[:, :2], affine[:, 2].reshape(2, 1)
        if self.last_observation.sum() > 0:
            ps = m @ self.last_observation[:4].reshape(2, 2).T + t
            self.last_observation[:4] = ps.T.reshape(-1)
        for dt in range(self.delta_t, -1, -1):
            if self.age - dt in self.observations:
                ps = m @ self.observations[self.age - dt][:4].reshape(2, 2).T + t
                self.observations[self.age - dt][:4] = ps.T.reshape(-1)
        self.kf.apply_affine_correction(m, t)

    def predict(self) -> np.ndarray:
        """予測した枠 (左, 上, 右, 下)。"""
        x = self.kf.x
        if x[2] + x[6] <= 0:
            x[6] = 0
        if x[3] + x[7] <= 0:
            x[7] = 0
        if self.frozen:
            x[6] = x[7] = 0
        self.kf.predict(Q=process_noise(x[2, 0], x[3, 0]))
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return xywh_to_xyxy(self.kf.x)[0]

    def k_previous_obs(self) -> np.ndarray:
        """delta_t フレーム前(なければ最も新しい)の観測(公式の k_previous_obs)。"""
        if len(self.observations) == 0:
            return PLACEHOLDER.copy()
        for i in range(self.delta_t):
            dt = self.delta_t - i
            if self.age - dt in self.observations:
                return self.observations[self.age - dt]
        return self.observations[max(self.observations)]

    @property
    def box(self) -> np.ndarray:
        """出力の枠 (左, 上, 幅, 高さ)(最後の観測。観測がなければ状態)。"""
        b = self.last_observation[:4] if self.last_observation.sum() >= 0 else xywh_to_xyxy(self.kf.x)[0]
        return np.r_[b[:2], b[2:] - b[:2]]


def grid_cosine(det_embs: np.ndarray, trk_embs: np.ndarray, thresh: float = 0.55) -> np.ndarray:
    """grid の特徴の見た目の近さ(公式の split_cosine_dist、hard_thresh=True)。

    Args:
        det_embs: (n, P, C)。
        trk_embs: (m, P, C)。
        thresh: 部分ごとの近さの下限。

    Returns:
        (n, m)。
    """
    out = np.zeros((len(det_embs), len(trk_embs)))
    for i in range(len(det_embs)):
        for j in range(len(trk_embs)):
            aff = (1 - spd.cdist(det_embs[i], trk_embs[j], "cosine")).max(axis=0)  # (P,)
            out[i, j] = aff.max() if (aff > thresh).all() else 0
    return out


def adaptive_weight(emb_cost: np.ndarray, w: float, max_diff: float = 0.5) -> np.ndarray:
    """AW: 見た目の近さの重み(公式の compute_aw_new_metric)。"""
    out = np.full_like(emb_cost, w)
    bonus = np.zeros_like(emb_cost)
    if emb_cost.shape[1] >= 2:
        for i in range(emb_cost.shape[0]):
            o = np.argsort(-emb_cost[i])
            bonus[i] += min(emb_cost[i, o[0]] - emb_cost[i, o[1]], max_diff) / 2
    if emb_cost.shape[0] >= 2:
        for j in range(emb_cost.shape[1]):
            o = np.argsort(-emb_cost[:, j])
            bonus[:, j] += min(emb_cost[o[0], j] - emb_cost[o[1], j], max_diff) / 2
    return out + bonus


def associate(dets, trks, det_embs, trk_embs, c: DeepOCSortConfig, velocities, previous_obs):
    """1 段目の照合(公式の association.associate。emb_off=False・aw_off=False)。

    Returns:
        (組 (k, 2) の (検出, 物体), 組にならなかった検出, 組にならなかった物体)。
    """
    if len(trks) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(dets)), np.empty((0,), dtype=int)
    cxd, cyd = (dets[:, 0] + dets[:, 2]) / 2.0, (dets[:, 1] + dets[:, 3]) / 2.0
    cxp, cyp = (previous_obs[:, 0] + previous_obs[:, 2]) / 2.0, (previous_obs[:, 1] + previous_obs[:, 3]) / 2.0
    dx, dy = cxd[None, :] - cxp[:, None], cyd[None, :] - cyp[:, None]  # (m, n)
    norm = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
    cos = np.clip(velocities[:, 1:2] * (dx / norm) + velocities[:, 0:1] * (dy / norm), -1, 1)
    angle = (np.pi / 2.0 - np.abs(np.arccos(cos))) / np.pi
    valid = (previous_obs[:, 4] >= 0).astype(float)[:, None]
    angle_cost = (valid * angle * c.inertia).T * dets[:, 4:5]  # (n, m)
    iou = iou_xyxy(dets[:, :4], trks[:, :4])
    if c.grid:
        emb_cost = grid_cosine(det_embs, trk_embs)
    else:
        emb_cost = None if (len(trk_embs) == 0 or len(det_embs) == 0) else det_embs @ trk_embs.T
    if min(iou.shape) > 0:
        a = (iou > c.iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            pairs = np.stack(np.where(a), axis=1)
        else:
            if emb_cost is None:
                emb_cost = 0
            emb_cost = emb_cost * adaptive_weight(emb_cost, c.w_assoc_emb, c.aw_param)
            pairs = lap_assignment(-(iou + angle_cost + emb_cost))
    else:
        pairs = np.empty((0, 2), dtype=int)
    u_det = [d for d in range(len(dets)) if d not in pairs[:, 0]]
    u_trk = [t for t in range(len(trks)) if t not in pairs[:, 1]]
    matches = []
    for d, t in pairs:
        if iou[d, t] < c.iou_threshold:
            u_det.append(d)
            u_trk.append(t)
        else:
            matches.append((d, t))
    return np.array(matches, dtype=int).reshape(-1, 2), np.array(u_det, dtype=int), np.array(u_trk, dtype=int)


class DeepOCSortTracker:
    """Deep OC-SORT の追跡(1 本の動画ごとに作り直す)。ByteTracker と同じ呼び方(update・keep_output)。

    Args:
        cfg: 設定。
        fps: 動画のフレームの速さ(使わない)。
        affines: フレームごとのカメラの動き (T, 2, 3)(gmc.py)。None なら補正しない。
    """

    needs_affines = True

    def __init__(self, cfg: DeepOCSortConfig, fps: float = 30.0, affines: np.ndarray | None = None):
        self.cfg, self.affines = cfg, affines
        self.tracks: list[DeepOCSortTrack] = []
        self.frame_count, self.next_id = 0, 1

    def _emb(self, extra: dict) -> np.ndarray:
        """検出の特徴を L2 で正規化する(grid は部分ごと)。"""
        f = np.asarray(extra["feat"], np.float64)
        return f / np.linalg.norm(f, axis=-1, keepdims=True)

    def update(self, boxes: np.ndarray, scores: np.ndarray, extras: list[dict] | None = None) -> list[DeepOCSortTrack]:
        """1 フレーム分を処理する(公式の OCSort.update)。

        Args:
            boxes: 検出の枠 (N, 4) の (左, 上, 幅, 高さ)。
            scores: 確信度 (N,)。
            extras: 検出ごとの情報(見た目の特徴 "feat" を持つ)。

        Returns:
            このフレームで出力する物体の並び。
        """
        c = self.cfg
        self.frame_count += 1
        keep = np.nonzero(scores > c.det_thresh)[0] if len(scores) else np.empty(0, dtype=int)
        dets = np.array([np.r_[boxes[i][:2], boxes[i][:2] + boxes[i][2:], scores[i]] for i in keep]).reshape(-1, 5)
        dext = [extras[i] for i in keep]
        det_embs = np.array([self._emb(e) for e in dext]) if len(dext) else np.ones((0, 1))
        if self.affines is not None:
            for t in self.tracks:
                t.apply_affine_correction(self.affines[self.frame_count - 1])
        trust = (dets[:, 4] - c.det_thresh) / (1 - c.det_thresh)
        alpha = c.alpha_fixed_emb + (1 - c.alpha_fixed_emb) * (1 - trust)
        pred = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)
        ok = ~np.isnan(pred).any(1)
        self.tracks, pred = [t for t, k in zip(self.tracks, ok) if k], pred[ok]
        trk_embs = np.array([t.emb for t in self.tracks])
        vel = np.array([t.velocity if t.velocity is not None else np.zeros(2) for t in self.tracks]).reshape(-1, 2)
        last = np.array([t.last_observation for t in self.tracks]).reshape(-1, 5)
        kobs = np.array([t.k_previous_obs() for t in self.tracks]).reshape(-1, 5)
        pairs, u_det, u_trk = associate(dets, pred, det_embs, trk_embs, c, vel, kobs)
        for d, t in pairs:
            self.tracks[t].update(dets[d], dext[d])
            self.tracks[t].update_emb(det_embs[d], alpha[d])
        if len(u_det) and len(u_trk):  # OCR
            iou = iou_xyxy(dets[u_det, :4], last[u_trk, :4])
            if iou.max() > c.iou_threshold:
                done_d, done_t = [], []
                for i, j in lap_assignment(-iou):
                    if iou[i, j] < c.iou_threshold:
                        continue
                    d, t = u_det[i], u_trk[j]
                    self.tracks[t].update(dets[d], dext[d])
                    self.tracks[t].update_emb(det_embs[d], alpha[d])
                    done_d.append(d)
                    done_t.append(t)
                u_det, u_trk = np.setdiff1d(u_det, done_d), np.setdiff1d(u_trk, done_t)
        for t in u_trk:
            self.tracks[t].update(None)
        for d in u_det:
            self.tracks.append(DeepOCSortTrack(dets[d], self.next_id, c.delta_t, det_embs[d], dext[d]))
            self.next_id += 1
        out = [t for t in self.tracks if t.time_since_update < 1 and (t.hit_streak >= c.min_hits or self.frame_count <= c.min_hits)]
        self.tracks = [t for t in self.tracks if t.time_since_update <= c.max_age]
        return out

    def keep_output(self, t: DeepOCSortTrack) -> bool:
        """出力に書くか(公式の utils.filter_targets: 面積が min_box_area を超え、縦長)。"""
        w, h = t.box[2:]
        return w * h > self.cfg.min_box_area and (self.cfg.max_aspect is None or w / h <= self.cfg.max_aspect)
