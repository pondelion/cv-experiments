"""段階 2〜4: 保存した検出(exp00003)と、その検出ごとの見た目の特徴(make_features.py)で追跡し、評価する。

追跡の手法(--tracker。README の特徴の使い方 U):
    - bytetrack_reid(U1): exp00101 の最良の ByteTrack に、BoT-SORT の見た目の特徴の使い方を足したもの(mot/lib_common/trackers/
      bytetrack.py の with_reid。閾値(appearance_thresh 0.25・proximity_thresh 0.5・指数移動平均の係数 0.9)は BoT-SORT の公式の値)
    - deep_ocsort(U2): Deep OC-SORT(trackers/deep_ocsort.py。公式の既定は grid の特徴なので --feature は "{名前}_grid")
    - hat_reid(U3): HATReID(trackers/hat_reid.py)
    - tracktrack(U4): TrackTrack(trackers/tracktrack.py)
val の役のセットで選ぶのは、確信度の閾値 1 つだけ(make_config。ほかの値は公式の値)。U2・U4 のカメラの動きは画像から計算して
runs/gmc/ に保存する(mot/lib_common/gmc.py)。クラス・KITTI MOTS のマスクの扱いは exp00101 の run_tracker.py と同じ
(mot/lib_common/tracking.py)。
結果: results/{検出のモデル}/{追跡の手法}_{特徴}_{セット}.json に、閾値ごとに足していく。

使い方(このフォルダで):
    ../../.venv/bin/python -u run_tracker.py --feature dinov3_vitb --sets mot17_val dancetrack_val kitti_mots_val \
        --thresh 0.2 0.3 0.4 0.5 0.6
    ../../.venv/bin/python -u run_tracker.py --tracker deep_ocsort --feature dinov3_vitb_grid --sets mot17_val --thresh 0.3 0.4 0.5
    ../../.venv/bin/python -u run_tracker.py --tracker path_consistency --pc-model l8_path_consistency --sets mot17_val \
        --thresh 0.1 0.2 0.3 0.4 0.5 0.6
L8(Path Consistency)は特徴のファイルを使わず、学習したモデルの照合の確率で、公式の追跡(trackers/path_consistency.py)をする。
"""
import argparse
import json
from dataclasses import asdict, replace

import numpy as np

import common
from mot.lib_common.detections import load_detections
from mot.lib_common.evaluate import evaluate_kitti_mots, evaluate_mot, write_kitti_mots_results, write_mot_results
from mot.lib_common.gmc import cached_affines
from mot.lib_common.sets import load_sequences
from mot.lib_common.trackers.botsort import BoTSORTConfig, BoTSORTTracker
from mot.lib_common.trackers.bytetrack import ByteTrackConfig, ByteTracker
from mot.lib_common.trackers.deep_ocsort import DeepOCSortConfig, DeepOCSortTracker
from mot.lib_common.trackers.hat_reid import HATReIDConfig, HATReIDTracker
from mot.lib_common.trackers.path_consistency import AlignSource, PathConsistencyConfig, PathConsistencyTracker
from mot.lib_common.trackers.tracktrack import TrackTrackConfig, TrackTrackTracker
from mot.lib_common.tracking import dataset_of, kitti_rows, track_boxes

# 段階 3 の基準: botsort = 公式と同じ全部入りの BoT-SORT(見た目の特徴を使う)、botsort_noreid = その見た目の特徴なし。
# README の特徴の使い方(U): U1 = bytetrack_reid、U2 = deep_ocsort、U3 = hat_reid、U4 = tracktrack。
# path_consistency は L8(Path Consistency)の公式の追跡(学習したモデルの照合の確率を使う。特徴のファイルは使わない)
TRACKERS = {"bytetrack_reid": ByteTracker, "deep_ocsort": DeepOCSortTracker, "hat_reid": HATReIDTracker, "tracktrack": TrackTrackTracker,
            "path_consistency": PathConsistencyTracker,
            "bytetrack": ByteTracker,  # 見た目の特徴なしの ByteTrack(exp00101 と同じ)
            "botsort": BoTSORTTracker, "botsort_noreid": BoTSORTTracker}
_ALIGN: dict = {}  # L8 の照合の確率の元((セット, 動画, クラス) ごと。閾値を変えても同じなので 1 回だけ作る)


def attach_features(frames: list[list[dict]], start_index: int, path) -> None:
    """保存した特徴を、検出の dict の "feat" に入れる(その場で書き換える。特徴のない検出(確信度が下限以下)には入れない)。

    Args:
        frames: 動画の全部のフレームの検出(exp00003 の形)。
        start_index: セットの最初のフレームの、frames での位置(Sequence.start_index)。
        path: make_features.py が保存した npz。
    """
    z = np.load(path)
    for f, t, j in zip(z["feat"], z["frame"], z["index"]):
        frames[start_index + int(t)][int(j)]["feat"] = f.astype(np.float32)


def make_config(tracker: str, th: float, ds: str):
    """追跡の手法の設定(val で選ぶ閾値 th を入れる)。

    Args:
        tracker: 追跡の手法(TRACKERS の名前)。
        th: val で選ぶ閾値(U1 は track_thresh、U2・U3 は det_thresh、U4 は det_thr)。
        ds: データセット("mot17"・"dancetrack"・"kitti_mots")。

    Returns:
        設定(dataclass)。
    """
    if tracker == "bytetrack":
        return ByteTrackConfig(track_thresh=th)
    if tracker in ("botsort", "botsort_noreid"):  # 公式の既定の値(新しい物体の下限 0.7 は th + 0.1 と同じ)
        return BoTSORTConfig(track_thresh=th, new_track_thresh=th + 0.1, with_reid=tracker == "botsort")
    if tracker == "bytetrack_reid":
        return ByteTrackConfig(track_thresh=th, with_reid=True)
    if tracker == "deep_ocsort":
        return DeepOCSortConfig(det_thresh=th)
    if tracker == "path_consistency":  # 公式の input_filter_func(確信度 ≤ th の検出を追跡に使わない)。ほかは公式の値
        return PathConsistencyConfig(det_thr=th)
    if tracker == "hat_reid":
        # 新しい ID の確信度の下限は、公式の既定(det 0.7・newborn 0.9)の差 0.2 を保つ(検出器が違い、確信度の尺度が違うため)
        return HATReIDConfig(det_thresh=th, newborn_thresh=min(th + 0.2, 0.99))
    # TrackTrack: 公式の set_parameters(MOT17 は init +0.1・match 0.7、それ以外は DanceTrack の値 init +0・match 0.8)。
    # 縦横比の制限は公式どおり MOT17 だけ(KITTI MOTS の歩行者は、この exp のほかの手法と同じく 1.6)
    if ds == "mot17":
        return TrackTrackConfig(det_thr=th, init_thr=th + 0.1, match_thr=0.7, max_aspect=1.6)
    return TrackTrackConfig(det_thr=th, init_thr=th, match_thr=0.8, max_aspect=1.6 if ds == "kitti_mots" else None,
                            dance=ds == "dancetrack")


def run(detector: str, feature: str, set_name: str, tracker: str, th: float, name: str,
        set_relative=None, pc_model=None) -> tuple[dict, dict]:
    """1 つのセットを 1 つの設定で追跡し、評価する。

    Args:
        detector: 検出を作った画像のモデルの名前。
        feature: 特徴の名前(make_features.py の --feature。grid の特徴は "{名前}_grid")。
        set_name: 評価のセットの名前。
        tracker: 追跡の手法の名前。
        th: val で選ぶ閾値。
        name: 結果のフォルダの名前(runs/tracks/{detector}/{セット}/{name}/)。
        set_relative: L11(VLA-ReID)の見た目の類似度の関数(tracktrack だけ。None なら使わない)。
        pc_model: L8(Path Consistency)の学習したモデル(path_consistency だけ)。

    Returns:
        (evaluate_mot・evaluate_kitti_mots の返り値, 設定)。
    """
    ds = dataset_of(set_name)
    tracker_cls = TRACKERS[tracker]
    cfg = make_config(tracker, th, ds)
    if set_relative is not None:
        cfg = replace(cfg, set_relative=set_relative)
    out_dir = common.RUNS_DIR / "tracks" / detector / set_name
    for seq in load_sequences(set_name):
        det = load_detections(common.detections_file(detector, ds, seq.name))
        label = dict(zip(["person", "car"], det["labels"]))
        frames = det["frames"]
        if pc_model is None and tracker not in ("bytetrack", "botsort_noreid"):
            attach_features(frames, seq.start_index, common.RUNS_DIR / "features" / feature / detector / set_name / f"{seq.name}.npz")
        kw = {}
        if getattr(tracker_cls, "needs_affines", False):  # カメラの動き(セットの範囲のフレーム。動画ごとに 1 回だけ計算して保存)
            kw["affines"] = cached_affines(seq.image_paths(), common.RUNS_DIR / "gmc" / set_name / f"{seq.name}.npy")

        def cls_kw(c: str) -> dict:
            """クラスごとの追加の引数(L8 はそのクラスの検出で作った照合の確率の元)。"""
            if pc_model is None:
                return kw
            key = (set_name, seq.name, c)
            if key not in _ALIGN:
                fr = [[d for d in frames[seq.start_index + t] if d["label"] == label[c]] for t in range(seq.num_frames)]
                _ALIGN[key] = AlignSource(pc_model, seq.image_paths(), [(np.array([d["bbox"] for d in f], float).reshape(-1, 4),
                                                                        np.array([d["score"] for d in f], float)) for f in fr],
                                          seq.height, seq.width)
            return kw | {"align": _ALIGN[key]}

        if ds == "kitti_mots":
            cls_cfg = lambda c: replace(cfg, max_aspect=cfg.max_aspect if c == "person" else None) \
                if hasattr(cfg, "max_aspect") else cfg  # noqa: E731
            per_class = {c: track_boxes(tracker_cls, cls_cfg(c), seq, frames, label[c], **cls_kw(c)) for c in ("car", "person")}
            write_kitti_mots_results(out_dir / name / f"{seq.name}.txt", kitti_rows(per_class, seq.height, seq.width))
        else:
            rows = track_boxes(tracker_cls, cfg, seq, frames, label["person"], **cls_kw("person"))
            write_mot_results(out_dir / name / f"{seq.name}.txt", [r[:7] for r in rows])
    rec = {k: v for k, v in asdict(cfg).items() if k != "set_relative"}
    if set_relative is not None:
        rec["set_relative"] = True
    return (evaluate_kitti_mots if ds == "kitti_mots" else evaluate_mot)(set_name, out_dir, name), rec


def main() -> None:
    """引数のセットと閾値の組をすべて追跡・評価して保存する。"""
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default=None, help="特徴の名前(deep_ocsort は grid の特徴 '{名前}_grid'。path_consistency は使わない)")
    p.add_argument("--tracker", default="bytetrack_reid", choices=list(TRACKERS), help="U1〜U4")
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--thresh", nargs="+", type=float, default=[0.6], help="val で選ぶ閾値の候補(make_config を参照)")
    p.add_argument("--detector", default="gtr_cnxtb_dinov3_bighead640s4_frames_cls8_ep100_const")
    p.add_argument("--set-relative", default=None,
                   help="L11(VLA-ReID)の学習の名前(runs/train/{名前}/)。TrackTrack の見た目の項を、その FCAE・CAS の類似度に置き換える")
    p.add_argument("--pc-model", default=None, help="L8(Path Consistency)の学習の名前(runs/train/{名前}/。--tracker path_consistency)")
    a = p.parse_args()
    set_relative, tag, pc_model = None, "", None
    if a.set_relative:
        assert a.tracker == "tracktrack", "VLA-ReID の見た目の項は TrackTrack に入れる(公式と同じ)"
        from mot.lib_common.reid.train import load_trained
        set_relative, tag = load_trained(str(common.RUNS_DIR), a.set_relative).eval().set_relative(), "_setrel"
    if a.tracker == "path_consistency":
        from mot.lib_common.reid.train import load_trained
        assert a.pc_model, "--pc-model が要る"
        pc_model, a.feature = load_trained(str(common.RUNS_DIR), a.pc_model).eval(), a.pc_model
    if a.tracker in ("bytetrack", "botsort_noreid"):
        a.feature = "nofeat"  # 特徴を使わない(結果の名前だけ)
    assert a.feature, "--feature が要る"
    (common.RESULTS_DIR / a.detector).mkdir(parents=True, exist_ok=True)
    for s in a.sets:
        path = common.RESULTS_DIR / a.detector / f"{a.tracker}{tag}_{a.feature}_{s}.json"
        results = json.loads(path.read_text()) if path.exists() else {}
        for th in a.thresh:
            name = f"{a.tracker}{tag}_{a.feature}_th{th:g}"
            res, cfg = run(a.detector, a.feature, s, a.tracker, th, name, set_relative, pc_model)
            results[name] = {"config": cfg, "tracker": a.tracker, "detector": a.detector, "feature": a.feature, "metrics": res}
            print(s, name, {c: {k: round(v, 1) for k, v in m.items()} for c, m in res.items()}, flush=True)
            path.write_text(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
