"""学習の候補の枠と正解の枠を、フレームごとに読む(README の L2 QDTrack・L3 Walker・L8 Path Consistency)。

公式の QDTrack・Walker は検出器の候補(RPN の候補・YOLOX の NMS の後の検出)を候補の枠に使う。この exp は検出器を固定するので、
代わりに exp00003 の保存した検出(全部の確信度。保存の下限 0.05)を候補の枠にする(README の決まり)。
検出の json.gz はマスクを含んで大きいので、枠・確信度・クラスだけを 1 回だけ取り出して npz に置く。
形の記号: N = フレームの中の枠の数。
"""
from pathlib import Path

import numpy as np

from mot.lib_common.detections import load_detections
from mot.lib_common.reid.data import load_instances
from mot.lib_common.sets import load_sequences

DETECTIONS_DIR = Path(__file__).resolve().parents[2] / "exp00003_detections" / "runs"
DETECTOR = "gtr_cnxtb_dinov3_bighead640s4_frames_cls8_ep100_const"  # exp00201 の追跡と同じ検出
CLS_NAMES = {"pedestrian": 0, "car": 1}  # 正解のクラスの番号(この exp の中だけの番号)


def dataset_dir(set_name: str) -> str:
    """セットの名前 → exp00003 の置き場の名前(例 "kitti_mots_train" → "kitti_mots")。"""
    return set_name.rsplit("_", 1)[0]


def load_proposals(set_name: str, cache: Path, detector: str = DETECTOR) -> dict:
    """セットの全部のフレームの候補の枠(保存した検出)を読む。

    Args:
        set_name: セットの名前。
        cache: npz の置き場。
        detector: exp00003 の検出の名前。

    Returns:
        {動画: [フレーム(セットの中の番号、0 始まり)ごとの (N, 6) の float32 = (左上の x, 左上の y, 幅, 高さ, 確信度, クラス)]}。
        クラスは CLS_NAMES の番号(人 0・車 1)。MOT17・DanceTrack は人だけ、KITTI MOTS は人と車(正解と同じクラス)。
    """
    path = cache / f"proposals_{detector}_{set_name}.npz"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for seq in load_sequences(set_name):
            det = load_detections(DETECTIONS_DIR / detector / dataset_dir(set_name) / f"{seq.name}.json.gz")
            label = dict(zip(["person", "car"], det["labels"]))
            keep = {label["person"]: 0} if not set_name.startswith("kitti") else {label["person"]: 0, label["car"]: 1}
            for t in range(seq.num_frames):
                ds = [d for d in det["frames"][seq.first_frame - 1 + t] if d["label"] in keep]
                arrays[f"{seq.name}/{t}"] = np.array([[*d["bbox"], d["score"], keep[d["label"]]] for d in ds],
                                                     np.float32).reshape(-1, 6)
        np.savez(path, **arrays)
    z = np.load(path)
    out: dict[str, list[np.ndarray]] = {}
    for k in sorted(z.files, key=lambda k: (k.rsplit("/", 1)[0], int(k.rsplit("/", 1)[1]))):
        out.setdefault(k.rsplit("/", 1)[0], []).append(z[k])
    return out


def load_frame_gt(set_name: str) -> dict:
    """セットの正解の枠を、フレームごとにまとめる(data.load_instances と同じ正解の物体)。

    Args:
        set_name: セットの名前。

    Returns:
        {動画: {フレーム: (boxes (N, 4) の (左上の x, 左上の y, 幅, 高さ), ids (N,) 動画の中の物体の ID, cls (N,) CLS_NAMES の番号)}}。
    """
    tmp: dict[str, dict[int, list]] = {}
    for i in load_instances(set_name):
        tmp.setdefault(i.seq, {}).setdefault(i.frame, []).append((*i.box, i.track_id, CLS_NAMES[i.cls]))
    return {s: {f: (np.array([r[:4] for r in v], np.float32), np.array([r[4] for r in v], np.int64),
                    np.array([r[5] for r in v], np.int64)) for f, v in fr.items()} for s, fr in tmp.items()}


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """枠どうしの IoU(mmdet の bbox_overlaps と同じく、幅・高さは x2 - x1 で数える)。

    Args:
        a: (N, 4) の (左上の x, 左上の y, 幅, 高さ)。
        b: (M, 4) の同じ形。

    Returns:
        (N, M) の IoU。
    """
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, np.finfo(np.float32).eps)
