"""保存した検出(exp00003)ごとに見た目の特徴を計算して保存する(段階 2・3 の追跡で使う)。

セットの範囲のフレームの、確信度が下限(ByteTrack の確信度の低い検出の下限 0.1)を超える検出の枠の切り出しを、特徴のモデルに通す。
--min-score: その下限を変える。BoT-SORT は見た目の特徴を確信度が track_thresh を超える検出にしか使わないので、track_thresh の
候補の最小値を下限にしても追跡の結果は同じで、計算する検出の数が減る。
保存: runs/features/{特徴}/{検出のモデル}/{セット}/{動画}.npz(feat (N, C) の float16、frame (N,)(セットの中のフレームの番号、
0 始まり)、index (N,)(そのフレームの検出の並びの中の番号))。
--grid: Deep OC-SORT(U2)の公式の既定の grid の特徴。枠を縦に 3 等分した部分ごとに特徴を出し、feat (N, 3, C) を
runs/features/{特徴}_grid/ に保存する(部分の切り方は公式の embedding.get_horizontal_split_patches: 枠の座標を整数に切り捨て、
画像の中に切り詰めてから、高さの 1/3 ずつに分けて整数にする)。
--feature: "dinov3_vitb"(F2、学習なし)か "train:{学習の名前}"(train.py で学習した方式の最良の重み。方式の評価と同じ前処理。
保存のフォルダの名前は学習の名前)。
使い方(このフォルダで):
    ../../.venv/bin/python -u make_features.py --feature train:l0b_sbs_r50_samevideo_infonce --sets mot17_val dancetrack_val kitti_mots_val
"""
import argparse
import time

import numpy as np
import torch

import common
from eval_reid import build_model
from mot.lib_common.detections import load_detections
from mot.lib_common.reid.features import extract, extract_with_method
from mot.lib_common.reid.train import load_trained
from mot.lib_common.sets import load_sequences
from mot.lib_common.tracking import dataset_of

DETECTIONS_DIR = common.DETECTIONS_DIR
MIN_SCORE = 0.1  # 追跡の手法が使う検出の確信度の下限(ByteTrack の low_thresh)


def grid_boxes(box: tuple, width: int, height: int) -> list[tuple]:
    """枠を縦に 3 等分した部分の枠(公式の Deep OC-SORT の get_horizontal_split_patches と同じ切り方)。

    Args:
        box: 枠 (左, 上, 幅, 高さ)。
        width: 画像の幅。
        height: 画像の高さ。

    Returns:
        3 つの部分の枠 (左, 上, 幅, 高さ)。
    """
    x1, y1, x2, y2 = np.array([box[0], box[1], box[0] + box[2], box[1] + box[3]]).astype(int)
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
    w, h = x2 - x1, y2 - y1
    parts = np.array([[x1, y1, x1 + w, y1 + h / 3], [x1, y1 + h / 3, x1 + w, y1 + 2 / 3 * h], [x1, y1 + 2 / 3 * h, x1 + w, y1 + h]],
                     dtype="int")
    return [(float(a), float(b), float(c - a), float(d - b)) for a, b, c, d in parts]


def main() -> None:
    """指定したセットの全部の動画の検出の特徴を計算して保存する。"""
    p = argparse.ArgumentParser()
    p.add_argument("--feature", required=True)
    p.add_argument("--detector", default="gtr_cnxtb_dinov3_bighead640s4_frames_cls8_ep100_const")
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-vram-gb", type=float, default=3.0)
    p.add_argument("--grid", action="store_true", help="枠を縦に 3 等分した部分ごとの特徴(U2 の Deep OC-SORT)")
    p.add_argument("--min-score", type=float, default=MIN_SCORE, help="特徴を計算する検出の確信度の下限(これを超える検出だけ)")
    a = p.parse_args()
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.max_vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    trained = a.feature.startswith("train:")  # 学習した方式(runs/train/{名前}/ の最良の重み)
    if trained:
        method = load_trained(str(common.RUNS_DIR), a.feature[len("train:"):], a.device)
        a.feature = a.feature[len("train:"):]
    else:
        model = build_model(a.feature).to(a.device)
    for s in a.sets:
        t0, n = time.time(), 0
        out_dir = common.RUNS_DIR / "features" / (a.feature + ("_grid" if a.grid else "")) / a.detector / s
        out_dir.mkdir(parents=True, exist_ok=True)
        for seq in load_sequences(s):
            frames = load_detections(common.detections_file(a.detector, dataset_of(s), seq.name))["frames"]
            paths = seq.image_paths()
            items, fr, idx = [], [], []
            for t in range(seq.num_frames):
                for j, d in enumerate(frames[seq.start_index + t]):
                    if d["score"] > a.min_score:
                        if a.grid:
                            items += [(paths[t], b) for b in grid_boxes(d["bbox"], seq.width, seq.height)]
                        else:
                            items.append((paths[t], tuple(d["bbox"])))
                        fr.append(t)
                        idx.append(j)
            if trained:
                feats = extract_with_method(method, items, device=a.device)
            else:
                feats = extract(model, items, model.crop_size, batch=256, device=a.device)
            if a.grid:
                feats = feats.reshape(len(fr), 3, -1)  # (N × 3, C) -> (N, 3, C)
            np.savez(out_dir / f"{seq.name}.npz", feat=feats.astype(np.float16), frame=np.array(fr, np.int32),
                     index=np.array(idx, np.int32))
            n += len(fr)  # 検出の数(grid でも 1 検出 1 つ)
        print(f"{s}: 検出 {n} 個、{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
