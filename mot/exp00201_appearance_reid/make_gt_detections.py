"""正解の物体の枠を、保存した検出(exp00003)と同じ形で書き出す(ReID の特徴の追跡での比べを、検出の誤りなしで行うため)。

追跡の評価の正解と同じ物体だけを入れる:
    - MOT17: gt.txt のうち、評価に使う印(7 列目)が 1 で、クラス(8 列目)が歩行者(1)のもの
    - DanceTrack: gt.txt の全部(全部が人)
    - KITTI MOTS: instances_txt のうち車(1)と歩行者(2)。無視の領域(10)は入れない。マスクは正解のマスク、枠はそれを囲む最小の枠
確信度は全部 1.0。クラスの番号は exp00003 の検出と同じ(人 0・車 2)。
保存: runs/gt_detections/{データセット}/{動画}.json.gz(形は mot/lib_common/detections.py。フレームは動画の最初から全部)。
make_features.py・run_tracker.py で --detector gt にすると、この枠を検出の代わりに使う。

使い方(このフォルダで):
    ../../.venv/bin/python -u make_gt_detections.py
"""
import gzip
import json
from pathlib import Path

from pycocotools import mask as mask_utils

import common
from mot.lib_common.sets import KITTI_MOTS_DIR, load_sequences
from mot.lib_common.tracking import dataset_of

SETS = ["mot17_val", "mot17_test", "dancetrack_val", "dancetrack_test", "kitti_mots_val", "kitti_mots_test"]
PERSON, CAR = 0, 2  # exp00003 の検出のクラスの番号(画像のモデルの 0 始まりのクラス)


def mot_style(gt_path: Path, n_frames: int, mot17: bool) -> list[list[dict]]:
    """MOT17・DanceTrack の gt.txt を、フレームごとの検出の並びにする(フレームの番号は 1 始まり)。

    Args:
        gt_path: gt.txt。
        n_frames: 動画の全部のフレームの数。
        mot17: MOT17 なら、評価に使う印が 1 の歩行者だけにする。

    Returns:
        長さ n_frames の、フレームごとの [{"bbox", "score", "label", "segmentation"}]。
    """
    frames = [[] for _ in range(n_frames)]
    for line in gt_path.read_text().splitlines():
        f = line.split(",")
        if mot17 and not (int(f[6]) == 1 and int(f[7]) == 1):
            continue
        frames[int(f[0]) - 1].append({"bbox": [float(v) for v in f[2:6]], "score": 1.0, "label": PERSON, "segmentation": None})
    return frames


def kitti_mots(txt: Path, n_frames: int) -> list[list[dict]]:
    """KITTI MOTS の instances_txt を、フレームごとの検出の並びにする(フレームの番号は 0 始まり)。

    Args:
        txt: instances_txt/{動画}.txt(行 = フレーム 物体の ID クラス 高さ 幅 RLE)。
        n_frames: 動画の全部のフレームの数。

    Returns:
        長さ n_frames の、フレームごとの [{"bbox", "score", "label", "segmentation"}]。
    """
    frames = [[] for _ in range(n_frames)]
    for line in txt.read_text().splitlines():
        t, _, c, h, w, rle = line.split()
        if c not in ("1", "2"):
            continue
        seg = {"size": [int(h), int(w)], "counts": rle}
        box = mask_utils.toBbox({"size": seg["size"], "counts": rle.encode()}).tolist()
        frames[int(t)].append({"bbox": box, "score": 1.0, "label": CAR if c == "1" else PERSON, "segmentation": seg})
    return frames


def main() -> None:
    """評価のセットの全部の動画の正解の枠を書き出す。"""
    done = set()
    for s in SETS:
        ds = dataset_of(s)
        for seq in load_sequences(s):
            if (ds, seq.name) in done:  # MOT17 は val・test が同じ動画の別の範囲
                continue
            done.add((ds, seq.name))
            first = seq.image_paths()[0]
            n = len(list(first.parent.glob("*" + first.suffix)))  # 動画の全部のフレーム(保存した検出と同じ並び)
            if ds == "kitti_mots":
                frames = kitti_mots(KITTI_MOTS_DIR / "instances_txt" / f"{seq.name}.txt", n)
            else:
                frames = mot_style(Path(seq.image_dir).parent / "gt" / "gt.txt", n, ds == "mot17")
            out = common.detections_file("gt", ds, seq.name)
            out.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(out, "wt") as f:
                json.dump({"model": "gt", "min_score": 1.0, "labels": [PERSON, CAR], "mask_res": "orig", "frames": frames}, f)
            print(ds, seq.name, n, "frames", sum(len(x) for x in frames), "boxes", flush=True)


if __name__ == "__main__":
    main()
