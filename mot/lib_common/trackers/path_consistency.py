"""Path Consistency(README の L8。公式 amazon-science/path-consistency の utils/track_tools.py の Tracker)の追跡。

MOT の仕組み(動画全体での物体の ID の管理。公式の inference_mot.py の設定):
    - 対応付け: 学習したモデルの照合の確率(reid/methods/path_consistency.py の window_alignment。今のフレームで終わる 48 フレームの
      窓の中)と、動きの予測の IoU を足した点で、ハンガリアン法で決める。物体ごとの点 =
      (前向きの確率の合計 × 後ろ向きの確率の合計)の平方根(物体の過去の検出のうち、直近 47 フレームの中の新しい 4 個の合計)
      + 動きの IoU × 4 個の数(直近 4 フレームの中で照合した物体は、IoU > 0.8 を 10 倍)。点 > 0.3 × 4 個の数 の組だけを照合する
    - 見た目の記録: 照合した検出の確率の平均 > 0.3 のときだけ、物体の見た目の記録(次の照合に使う過去の検出)に足す
    - 動き: SORT のカルマンフィルタ(sort.py の BoxKalman)を毎フレーム進める。直近 30 フレームに照合のない物体は動きの点を使わない
    - 新しい物体: 照合できなかった検出から、確信度 > 0(activate_thresh)なら新しい ID を始める
    - 消えた物体: 直近 64 フレームに照合のない物体を消す
公式の後処理(10 フレームより短い軌跡を消す・20 フレームまでの穴を直線で埋める)は追跡の手法の外なので使わない(U4 TrackTrack と同じ)。
val の役のセットで選ぶ閾値: det_thr(公式の input_filter_func。確信度 ≤ det_thr の検出は追跡に使わない。モデルの入力には使う)。
"""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from mot.lib_common.trackers.sort import BoxKalman, iou_xyxy, x_to_xyxy, xyxy_to_z


@dataclass
class PathConsistencyConfig:
    """追跡の設定(公式の inference_mot.py の SDP の検出の値)。

    Attributes:
        det_thr: 追跡に使う検出の確信度の下限(val で選ぶ。公式の SDP は使わない、FRCNN・DPM は 0.6)。
        null_threshold: 照合してよい点の下限(物体の過去の検出 1 個あたり)。
        activate_thresh: 新しい ID を始める確信度の下限。
        hist_len・len2: 見た目の点に使う、物体の過去の検出の範囲(フレーム)と数。
        motion_hist_len: 動きの点を使う、最後の照合からのフレームの数の上限。
        appear_weight・motion_weight・confi_motion_weight: 点の重み・直近の物体の IoU > 0.8 の倍率。
        window_size: 物体を残すフレームの数。
    """
    det_thr: float = 0.1
    null_threshold: float = 0.3
    activate_thresh: float = 0.0
    hist_len: int = 47
    len2: int = 4
    motion_hist_len: int = 30
    appear_weight: float = 1.0
    motion_weight: float = 1.0
    confi_motion_weight: float = 10.0
    window_size: int = 64


class _Out:
    """出力の 1 つ(track_boxes が読む形)。"""

    def __init__(self, track_id: int, box: np.ndarray, score: float, extra: dict):
        self.track_id, self.box, self.score, self.extra = track_id, box, score, extra


class Tracklet:
    """1 つの物体(公式の Tracklet。フレームの番号は 1 始まり)。"""

    def __init__(self, track_id: int, frame: int, bid: int, xyxy: np.ndarray):
        self.track_id = track_id
        self.appearance_history = [(frame, bid)]
        self.track_history = [(frame, bid)]
        self.kf = BoxKalman(xyxy_to_z(xyxy))
        self.latest_motion = (frame, xyxy)

    def run_motion(self, frame: int) -> None:
        """カルマンフィルタを 1 フレーム進める(公式の KalmanBoxTracker.predict)。"""
        assert frame == self.latest_motion[0] + 1
        self.kf.predict()
        self.latest_motion = (frame, x_to_xyxy(self.kf.x))

    def update(self, frame: int, bid: int, xyxy: np.ndarray, appearance: bool) -> None:
        self.track_history.append((frame, bid))
        self.kf.update(xyxy_to_z(xyxy))
        if appearance:
            self.appearance_history.append((frame, bid))


class PathConsistencyTracker:
    """公式の Tracker(direction_fuse geomean・weight_func 1・mask_invalid_first False)。

    Args:
        cfg: 設定。
        fps: 使わない(公式はフレームの数で決める)。
        align: 照合の確率の元(reid/methods/path_consistency.py を使う AlignSource。keep(boxes, scores) でモデルに入れる検出の印、
            (t) で window_alignment)。
    """

    def __init__(self, cfg: PathConsistencyConfig, fps: float = 30.0, align=None):
        self.cfg, self.align = cfg, align
        self.frame = 0
        self.tracks: dict[int, Tracklet] = {}
        self.next_id = 1

    def keep_output(self, t: _Out) -> bool:
        return True

    def _appearance(self, frame: int, bids: list[int], fw: np.ndarray, bw: np.ndarray) -> tuple[dict, dict]:
        """物体ごとの見た目の点(公式の compute_appearance_simi)。"""
        c = self.cfg
        thres = max(1, frame - c.hist_len)
        tracks = OrderedDict()
        for tid, tk in self.tracks.items():
            hist = [h for h in tk.appearance_history if h[0] >= thres]
            if hist:
                tracks[tid] = hist[-c.len2:]
        if not tracks:
            return {}, {}
        T = fw.shape[0]
        loc = {frame - T + 1 + i: i for i in range(T)}
        simi, scale = {}, {}
        for tid, hist in tracks.items():
            h = [(loc[f], b) for f, b in hist if f in loc]
            if not h:
                continue
            ti, bi = [x[0] for x in h], [x[1] for x in h]
            f_sum = fw[ti, bi][:, bids].sum(0)
            b_sum = bw[ti, bi][:, bids].sum(0)
            simi[tid], scale[tid] = np.sqrt(f_sum * b_sum), float(len(h))
        return simi, scale

    def _motion(self, frame: int, xyxy: np.ndarray) -> dict:
        """物体ごとの動きの点(公式の compute_motion_simi)。"""
        c = self.cfg
        valid, pred, recent = [], [], set()
        for tk in self.tracks.values():
            if not [h for h in tk.track_history if h[0] >= max(1, frame - c.motion_hist_len)]:
                continue
            b = tk.latest_motion[1]
            if np.any(np.isnan(b)):
                continue
            valid.append(tk.track_id)
            pred.append(b)
            if frame - tk.track_history[-1][0] <= 4:
                recent.add(tk.track_id)
        if not valid:
            return {}
        iou = iou_xyxy(np.stack(pred), xyxy)
        out = {}
        for i, t in enumerate(valid):
            m = iou[i].copy()
            if t in recent:
                m[m > 0.8] *= c.confi_motion_weight
            out[t] = m
        return out

    def _save(self, frame: int, xyxy: dict, scores: dict, match: list, unmatched: list) -> list[int]:
        """照合の結果を反映し、新しい物体を始める(公式の save_track_update)。返り値は出力する (検出の番号, ID)。"""
        c = self.cfg
        out = []
        if not xyxy:
            return out
        for bi, ti, s in match:
            self.tracks[ti].update(frame, bi, xyxy[bi], s > c.null_threshold)
            out.append((bi, ti))
        obsolete = frame - c.window_size + 1
        for ti in list(self.tracks):
            tk = self.tracks[ti]
            start = next((i for i, (f, _) in enumerate(tk.track_history) if f > obsolete), None)
            if start is None:
                del self.tracks[ti]
            else:
                tk.track_history = tk.track_history[start:]
        for bi in unmatched:
            if scores[bi] <= c.activate_thresh:
                continue
            ti = self.next_id
            self.next_id += 1
            self.tracks[ti] = Tracklet(ti, frame, bi, xyxy[bi])
            out.append((bi, ti))
        return out

    def update(self, boxes: np.ndarray, scores: np.ndarray, extras: list[dict]) -> list[_Out]:
        """1 フレーム分を処理する(公式の track_step)。

        Args:
            boxes: (N, 4) の (左上の x, 左上の y, 幅, 高さ)(このクラスの全部の検出)。
            scores: (N,)。
            extras: 検出ごとの情報(出力に写す)。

        Returns:
            このフレームで照合した物体と、新しく始めた物体。
        """
        c = self.cfg
        self.frame += 1
        frame = self.frame
        keep = np.nonzero(self.align.keep(boxes, scores))[0]  # モデルに入れた検出(番号 = モデルの中の番号)
        use = [j for j, i in enumerate(keep) if scores[i] > c.det_thr]  # 公式の input_filter_func(確信度 ≤ det_thr を除く)
        xyxy = {j: np.array([*boxes[keep[j], :2], *(boxes[keep[j], :2] + boxes[keep[j], 2:4])]) for j in use}
        sc = {j: float(scores[keep[j]]) for j in use}
        for tk in self.tracks.values():
            tk.run_motion(frame)
        bids = sorted(xyxy)
        if not bids:
            return []
        al = self.align(frame - 1)
        app, scale = ({}, {}) if al is None else self._appearance(frame, bids, *al)
        motion = self._motion(frame, np.stack([xyxy[b] for b in bids]))
        tids = sorted(set(app) | set(motion))
        if not tids:
            res = self._save(frame, xyxy, sc, [], bids)
        else:
            score = np.zeros((len(bids), len(tids)))
            for i, t in enumerate(tids):
                if t in app:
                    score[:, i] += app[t] * c.appear_weight
                if t in motion:
                    score[:, i] += motion[t] * scale.get(t, 1) * c.motion_weight
            thres = c.null_threshold * np.array([scale.get(t, 1) for t in tids])
            match, matched = [], set()
            for bi, tj in zip(*linear_sum_assignment(-score)):
                if score[bi, tj] > thres[tj]:
                    t = tids[tj]
                    match.append((bids[bi], t, app[t][bi] / scale[t] if t in app else 0.0))
                    matched.add(bi)
            match.sort(key=lambda x: x[0])
            res = self._save(frame, xyxy, sc, match, [bids[i] for i in range(len(bids)) if i not in matched])
        return [_Out(ti, boxes[keep[j]].astype(float), sc[j], extras[keep[j]]) for j, ti in res]


class AlignSource:
    """1 本の動画の 1 つのクラスの照合の確率(学習したモデルで、フレームごとの特徴を最初に 1 回だけ計算する)。

    Args:
        method: 学習した PathConsistency(reid/methods/path_consistency.py)。
        paths: セットのフレームの順の画像のパス。
        frames: セットのフレームの順の、このクラスの検出の並び(track_boxes と同じ並び)の (boxes (N, 4), scores (N,))。
        H・W: 画像の大きさ。
    """

    def __init__(self, method, paths: list, frames: list[tuple[np.ndarray, np.ndarray]], H: int, W: int):
        from mot.lib_common.reid.methods.path_consistency import model_inputs
        self.method, self.H, self.W, self.min_score = method, H, W, method.args.min_score
        self._inputs = model_inputs
        dets = []
        for b, s in frames:
            k = self.keep(b, s)
            dets.append(np.concatenate([b[k], s[k, None]], 1) if k.any() else np.zeros((0, 5)))  # 枠は元の値のまま(切り出しの画素の位置)
        self.emb = method.frame_embeddings(paths, dets, H, W)

    def keep(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """モデルに入れる検出の印。"""
        return self._inputs(np.asarray(boxes).reshape(-1, 4), np.asarray(scores).reshape(-1), self.H, self.W, self.min_score)

    def __call__(self, t: int):
        """フレーム t(0 始まり)で終わる窓の (fw, bw)(window_alignment)。"""
        return self.method.window_alignment(self.emb, t)
