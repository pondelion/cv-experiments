"""F3(クエリの埋め込み)・F4(マスクの中の画素の特徴の平均)を、保存した検出(exp00003)ごとに取り出して保存する(段階 3 の追跡で使う)。

検出を作った画像のモデル(保存した検出の "model" の重み)でセットの範囲のフレームを推論し直し、検出を保存したときと同じ後処理で
予測を作って、各予測を出したクエリの特徴を取り出す(mot/lib_common/detections.detect_video の with_features)。保存した検出ごとに、
推論し直した予測から同じもの(クラス・枠 0.5 画素・確信度 1e-3 以内)を対応させる。特徴が要る検出(確信度 0.1 超)で対応が取れなければ
止める(推論のまとめ方が保存のときと違うと bf16 の計算が少しゆらぎ、保存の下限 0.05 すれすれの予測が入れ替わることがあるため)。
    - F3: そのクエリの最後の層の埋め込み(GTR 系は decoder の出力 256 次元、Mask2Former は LayerNorm の後のクエリ)
    - F4: マスクを作る画素の特徴を、その予測のマスクの中(マスクの head の解像度)で平均したもの(detections.mask_pooled)
保存: runs/features/{f3|f4}/{検出のモデル}/{セット}/{動画}.npz(make_features.py と同じ形: 確信度が 0.1 を超える検出だけ)。
使い方(このフォルダで):
    ../../.venv/bin/python -u make_det_features.py --sets mot17_val dancetrack_val kitti_mots_val --max-vram-gb 4
"""
import argparse
import time

import numpy as np
import torch

import common
from make_features import DETECTIONS_DIR, MIN_SCORE
from mot.lib_common.detections import detect_video, load_detections, load_detector
from mot.lib_common.sets import load_sequences
from mot.lib_common.tracking import dataset_of


def find_run(detector: str) -> str:
    """検出のモデルの名前から、学習の重みを探す(segmentation/instance_segmentation/*/runs/{名前}/best.pt。ちょうど 1 つ)。"""
    hits = sorted((common.EXP_DIR.parents[1] / "segmentation" / "instance_segmentation").glob(f"*/runs/{detector}/best.pt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{detector} の重みが 1 つに決まらない: {hits}")
    return str(hits[0])


def same_detection(a: dict, b: dict) -> bool:
    """保存した検出と推論し直した予測が同じか(bf16 の計算のゆらぎを見込み、枠は 0.5 画素・確信度は 1e-3 まで)。"""
    return a["label"] == b["label"] and abs(a["score"] - b["score"]) <= 1e-3 and \
        max(abs(x - y) for x, y in zip(a["bbox"], b["bbox"])) <= 0.5


def main() -> None:
    """指定したセットの全部の動画の検出の F3・F4 を保存する。"""
    p = argparse.ArgumentParser()
    p.add_argument("--detector", default="gtr_cnxtb_dinov3_bighead640s4_frames_cls8_ep100_const")
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--max-vram-gb", type=float, default=4.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.max_vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    seg = cfg = None
    for s in a.sets:
        t0, n, unmatched, extra = time.time(), 0, [], 0
        ds = dataset_of(s)
        for seq in load_sequences(s):
            saved = load_detections(DETECTIONS_DIR / a.detector / ds / f"{seq.name}.json.gz")
            if seg is None:
                seg, cfg = load_detector(find_run(saved["model"]))
            # 保存のとき(exp00003)は動画の先頭から batch_size 枚ずつ推論した。まとめ方が違うと bf16 の計算の結果が少し変わる
            # (MOT17-02 で、最後の 2 枚のまとまりの枠が最大 1 画素ずれた)ので、同じ区切りにそろえた範囲を推論し、セットの範囲を使う
            first = seq.image_paths()[0]
            video = sorted(first.parent.glob("*" + first.suffix))
            s0 = (seq.first_frame - 1) // a.batch_size * a.batch_size
            s1 = min(-(-(seq.first_frame - 1 + seq.num_frames) // a.batch_size) * a.batch_size, len(video))
            assert video[seq.first_frame - 1] == first and len(video) == len(saved["frames"])
            frames = detect_video(seg, cfg, video[s0:s1], saved["labels"], saved["min_score"], a.batch_size, a.workers,
                                  saved.get("mask_res", "orig"), with_features=True)
            frames = frames[seq.first_frame - 1 - s0: seq.first_frame - 1 - s0 + seq.num_frames]
            out = {k: ([], [], []) for k in ("f3", "f4")}
            for t, dets in enumerate(frames):
                ref = saved["frames"][seq.first_frame - 1 + t]
                used = set()
                for j, r in enumerate(ref):  # 保存した検出ごとに、推論し直した予測から同じものを探す
                    hit = next((i for i, d in enumerate(dets) if i not in used and same_detection(r, d)), None)
                    if hit is None:
                        if r["score"] > MIN_SCORE:  # 特徴が要る検出(確信度 0.1 超)は必ず対応させる
                            raise RuntimeError(f"{seq.name} フレーム {t}: 保存した検出 {j}(確信度 {r['score']})が見つからない")
                        unmatched.append(r["score"])
                        continue
                    used.add(hit)
                    if r["score"] > MIN_SCORE:
                        for k in out:
                            out[k][0].append(dets[hit][k])
                            out[k][1].append(t)
                            out[k][2].append(j)
                extra += len(dets) - len(used)
            for k, (f, fr, idx) in out.items():
                d = common.RUNS_DIR / "features" / k / a.detector / s
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / f"{seq.name}.npz", feat=np.array(f, np.float16).reshape(len(fr), -1), frame=np.array(fr, np.int32),
                         index=np.array(idx, np.int32))
            n += len(out["f3"][1])
        print(f"{s}: 特徴を保存した検出 {n} 個、{time.time() - t0:.0f} 秒。推論し直して対応が取れなかった保存の検出 "
              f"{len(unmatched)} 個(確信度 {sorted(unmatched)[:10]}…)、推論し直しでだけ出た予測 {extra} 個", flush=True)


if __name__ == "__main__":
    main()
