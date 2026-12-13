"""BoT-SORT(Aharon ら 2022、"BoT-SORT: Robust Associations Multi-Pedestrian Tracking")。

参考: 公式のコード(NirAharon/BoT-SORT の `tracker/bot_sort.py`・`kalman_filter.py`・`matching.py`・`gmc.py`、
`tools/track.py` の既定の値と結果の書き出し)。コードは写さず、規則を読み取って書いた。

ByteTrack(bytetrack.py)との違いは 4 つ:
    1. カルマンフィルタの状態を (中心 x, 中心 y, 幅, 高さ) とその速度にする(ByteTrack は幅の代わりに縦横比)。
       ノイズは幅の成分は幅に、高さの成分は高さに比例する(XYWHKalmanFilter)
    2. カメラの動きの補正(CMC): 予測の後、カメラの動き(前のフレーム → 今のフレームの affine。gmc.py の疎なオプティカル
       フローで求める。公式の sparseOptFlow と同じ)で、物体の状態(位置・大きさ・速度)と共分散を写す
    3. 見た目の特徴(with_reid): 1 段目と確定していない物体の照合の費用を、見た目の距離(cos の距離 ÷ 2)との小さい方にする。
       見た目の距離は appearance_thresh を超える組と、枠の IoU の距離が proximity_thresh を超える組では使わない。
       物体の特徴は照合のたびに指数移動平均で更新する(bytetrack.py の with_reid と同じ規則)
    4. 既定の値と出力: 1 段目の費用の上限 0.8、新しい物体の確信度の下限 0.7(ByteTrack は track_thresh + 0.1)、
       見失った物体の予測では幅と高さの速度を 0 にする。出力は「追跡している」物体すべて(確定する前の物体も書く)で、
       面積 ≤ 10 と横長(幅 ÷ 高さ > 1.6)の枠は書かない

MOT の仕組み(動画全体での物体の ID の管理)は ByteTrack と同じ 3 段の照合・見失った物体の保持(track_buffer)・
新しい物体の開始・重なりすぎの除去(bytetrack.py の説明を参照)。見失った物体を同じ ID に戻す手がかりは、
カメラの動きで補正した予測の枠の IoU と、見た目の特徴。

公式との違い: 公式の tools/track.py は MOT17 の test の動画ごとに閾値を手で変えている。ここでは変えない(既定の値)。
カメラの動きは公式の既定("file" = 事前に計算したもの)ではなく、同じ方式(sparseOptFlow)をこちらで計算する。
"""
from dataclasses import dataclass

import numpy as np
import scipy.linalg

from mot.lib_common.trackers.assignment import linear_assignment
from mot.lib_common.trackers.bytetrack import ByteTrackConfig, ByteTracker, State, Track

STD_POS, STD_VEL = 1.0 / 20, 1.0 / 160


@dataclass
class BoTSORTConfig(ByteTrackConfig):
    """BoT-SORT の設定(既定は公式の tools/track.py の値。項目の意味は ByteTrackConfig と同じ)。

    Attributes:
        new_track_thresh: 新しい物体を始める検出の確信度の下限。
    """
    track_thresh: float = 0.6
    match_thresh: float = 0.8
    min_box_area: float = 10.0
    new_track_thresh: float = 0.7


class XYWHKalmanFilter:
    """状態 (cx, cy, w, h, vcx, vcy, vw, vh) の等速のカルマンフィルタ(公式の BoT-SORT の KalmanFilter と同じ式)。
    ノイズの大きさは、x と幅の成分は幅に、y と高さの成分は高さに比例する(位置の重み 1/20、速度の重み 1/160)。"""

    def __init__(self):
        self.motion = np.eye(8)
        self.motion[:4, 4:] = np.eye(4)  # 1 フレームで 位置 += 速度
        self.observe = np.eye(4, 8)

    @staticmethod
    def _wh(w, h, k):
        """[k·w, k·h, k·w, k·h](幅・高さに比例するノイズの標準偏差)。"""
        return [k * w, k * h, k * w, k * h]

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """最初の観測 (cx, cy, w, h) から状態を作る(速度は 0)。

        Returns:
            (平均 (8,), 共分散 (8, 8))。
        """
        std = self._wh(z[2], z[3], 2 * STD_POS) + self._wh(z[2], z[3], 10 * STD_VEL)
        return np.r_[z, np.zeros(4)], np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """まとめて 1 フレーム先を予測する。

        Args:
            mean: (N, 8)。
            cov: (N, 8, 8)。

        Returns:
            (予測の平均 (N, 8), 予測の共分散 (N, 8, 8))。
        """
        w, h = mean[:, 2], mean[:, 3]
        std = np.stack(self._wh(w, h, STD_POS) + self._wh(w, h, STD_VEL), 1)  # (N, 8)
        q = np.stack([np.diag(s) for s in np.square(std)])
        return mean @ self.motion.T, self.motion @ cov @ self.motion.T + q

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """観測 (cx, cy, w, h) で直す。

        Returns:
            (直した平均 (8,), 直した共分散 (8, 8))。
        """
        r = np.diag(np.square(self._wh(mean[2], mean[3], STD_POS)))  # 観測のノイズ
        proj_mean, proj_cov = self.observe @ mean, self.observe @ cov @ self.observe.T + r
        chol = scipy.linalg.cho_factor(proj_cov, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve(chol, (cov @ self.observe.T).T, check_finite=False).T  # (8, 4)
        return mean + (z - proj_mean) @ gain.T, cov - gain @ proj_cov @ gain.T


def tlwh_to_xywh(b: np.ndarray) -> np.ndarray:
    """(左, 上, 幅, 高さ) → (中心 x, 中心 y, 幅, 高さ)。"""
    return np.r_[b[:2] + b[2:] / 2, b[2:]]


@dataclass(eq=False)
class BoTTrack(Track):
    """1 つの物体(カルマンフィルタの状態が (cx, cy, w, h, ...) であることだけ Track と違う)。"""

    @property
    def box(self) -> np.ndarray:
        """今の枠 (左, 上, 幅, 高さ)。"""
        if self.mean is None:
            return self.tlwh.copy()
        return np.r_[self.mean[:2] - self.mean[2:4] / 2, self.mean[2:4]]


class BoTSORTTracker(ByteTracker):
    """BoT-SORT の追跡(1 本の動画ごとに作り直す)。ByteTracker と同じ呼び方(update・keep_output)。

    Args:
        cfg: 設定。
        fps: 動画のフレームの速さ(見失った物体を残すフレームの数に使う)。
        affines: フレームごとのカメラの動き (T, 2, 3)(gmc.py。t 番目は t − 1 → t。最初は単位)。None なら補正しない。
    """

    needs_affines = True

    def __init__(self, cfg: BoTSORTConfig, fps: float = 30.0, affines: np.ndarray | None = None):
        super().__init__(cfg, fps)
        self.kf, self.affines = XYWHKalmanFilter(), affines

    def _predict(self, tracks: list[Track]) -> None:
        """1 フレーム先に予測する(見失った物体は幅と高さの速度を 0 にしてから。公式の BoT-SORT と同じ)。"""
        if not tracks:
            return
        mean = np.stack([t.mean.copy() for t in tracks])
        mean[[i for i, t in enumerate(tracks) if t.state != State.TRACKED], 6:8] = 0
        mean, cov = self.kf.predict(mean, np.stack([t.cov for t in tracks]))
        for t, m, c in zip(tracks, mean, cov):
            t.mean, t.cov = m, c

    def _apply_cmc(self, tracks: list[Track]) -> None:
        """カメラの動きで状態と共分散を写す(公式の multi_gmc。位置・大きさ・速度の 2 成分ずつに affine の 2×2 を掛け、
        中心に平行移動を足す)。"""
        if self.affines is None or not tracks:
            return
        warp = self.affines[self.frame_id - 1]  # (2, 3)
        rot8 = np.kron(np.eye(4), warp[:, :2])  # (8, 8)
        for t in tracks:
            m = rot8 @ t.mean
            m[:2] += warp[:, 2]
            t.mean, t.cov = m, rot8 @ t.cov @ rot8.T

    def _update(self, t: Track, d: Track, refind: bool) -> None:
        """物体を検出で直す(公式の update・re_activate)。"""
        t.mean, t.cov = self.kf.update(t.mean, t.cov, tlwh_to_xywh(d.tlwh))
        t.state, t.is_activated, t.frame_id, t.score = State.TRACKED, True, self.frame_id, d.score
        t.extra = d.extra
        if d.curr_feat is not None:
            t.update_feat(d.curr_feat, self.cfg.feat_alpha)

    def update(self, boxes: np.ndarray, scores: np.ndarray, extras: list[dict] | None = None) -> list[Track]:
        """1 フレーム分を処理する(公式の BoTSORT.update)。

        Args:
            boxes: 検出の枠 (N, 4) の (左, 上, 幅, 高さ)。
            scores: 検出の確信度 (N,)。
            extras: 検出ごとに持たせる情報(マスク・見た目の特徴 "feat")か None。

        Returns:
            このフレームで出力する物体(「追跡している」物体すべて。確定する前の物体も含む。公式と同じ)。
        """
        c = self.cfg
        self.frame_id += 1
        extras = extras if extras is not None else [{} for _ in range(len(boxes))]
        make = lambda idx: [BoTTrack(np.asarray(boxes[i], float), float(scores[i]), extra=extras[i]) for i in idx]  # noqa: E731
        high = make(np.nonzero(scores > c.track_thresh)[0])
        low = make(np.nonzero((scores > c.low_thresh) & (scores < c.track_thresh))[0])
        if c.with_reid:  # 見た目の特徴は確信度の高い検出だけに付ける(公式と同じ)
            for d in high:
                d.update_feat(np.asarray(d.extra["feat"], dtype=np.float64), c.feat_alpha)
        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]
        activated, refound, newly_lost, removed = [], [], [], []
        # 1 段目: 追跡している物体 + 見失った物体 と 確信度の高い検出(予測 → カメラの動きの補正の後)
        pool = confirmed + [t for t in self.lost if t not in confirmed]
        self._predict(pool)
        self._apply_cmc(pool)
        self._apply_cmc(unconfirmed)
        pairs, u_track, u_det = linear_assignment(self._cost(pool, high, c.fuse_score, reid=True), c.match_thresh)
        for ti, di in pairs:
            t = pool[ti]
            (activated if t.state == State.TRACKED else refound).append(t)
            self._update(t, high[di], refind=t.state != State.TRACKED)
        # 2 段目: 残った「追跡している」物体 と 確信度の低い検出(枠の IoU だけ)
        rest = [pool[i] for i in u_track if pool[i].state == State.TRACKED]
        pairs, u_rest, _ = linear_assignment(self._cost(rest, low, False), c.second_thresh)
        for ti, di in pairs:
            activated.append(rest[ti])
            self._update(rest[ti], low[di], refind=False)
        for i in u_rest:
            rest[i].state = State.LOST
            newly_lost.append(rest[i])
        # 3 段目: 確定していない物体 と 1 段目で残った確信度の高い検出
        high = [high[i] for i in u_det]
        pairs, u_unc, u_det = linear_assignment(self._cost(unconfirmed, high, c.fuse_score, reid=True), c.unconfirmed_thresh)
        for ti, di in pairs:
            activated.append(unconfirmed[ti])
            self._update(unconfirmed[ti], high[di], refind=False)
        for i in u_unc:
            unconfirmed[i].state = State.REMOVED
            removed.append(unconfirmed[i])
        # 新しい物体
        for i in u_det:
            d = high[i]
            if d.score < c.new_track_thresh:
                continue
            d.track_id, self.next_id = self.next_id, self.next_id + 1
            d.mean, d.cov = self.kf.initiate(tlwh_to_xywh(d.tlwh))
            d.state, d.is_activated, d.frame_id, d.start_frame = State.TRACKED, self.frame_id == 1, self.frame_id, self.frame_id
            activated.append(d)
        # 見失って保持のフレームの数を超えた物体を終える
        for t in self.lost:
            if self.frame_id - t.frame_id > self.max_lost:
                t.state = State.REMOVED
                removed.append(t)
        # 状態の並びの更新(ByteTracker.update と同じ順。公式の joint_stracks・sub_stracks)
        tracked = [t for t in self.tracked if t.state == State.TRACKED]
        for t in activated + refound:
            if t not in tracked:
                tracked.append(t)
        lost = [t for t in self.lost if t not in tracked] + newly_lost
        lost = [t for t in lost if t.track_id not in self.removed_ids]
        self.removed_ids.update(t.track_id for t in removed)
        self.tracked, self.lost = self._remove_duplicates(tracked, lost)
        return list(self.tracked)
