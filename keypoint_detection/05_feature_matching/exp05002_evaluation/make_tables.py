"""Print the README result tables (one per benchmark) from results/*.json.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/05_feature_matching/exp05002_evaluation/make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
# (file prefix, feature name, matcher name) in table order
ROWS = [
    ("superpoint+mnn", "SuperPoint", "MNN"),
    ("superpoint+lightglue", "SuperPoint", "LightGlue"),
    ("superpoint+superglue", "SuperPoint", "SuperGlue"),
    ("aliked+mnn", "ALIKED", "MNN"),
    ("aliked+lightglue", "ALIKED", "LightGlue"),
    ("disk+mnn", "DISK", "MNN"),
    ("disk+lightglue", "DISK", "LightGlue"),
    ("sift+mnn", "SIFT", "MNN"),
    ("sift+lightglue", "SIFT", "LightGlue"),
    ("dense+loftr", "—（特徴点なし）", "LoFTR"),
]
BENCHMARKS = {
    "hpatches": ("HPatches", "ホモグラフィ誤差の AUC（RANSAC、1 / 3 / 5 px）", "H_error_ransac", ("1px", "3px", "5px")),
    "coco_val": ("COCO の val", "ホモグラフィ誤差の AUC（RANSAC、1 / 3 / 5 px）", "H_error_ransac", ("1px", "3px", "5px")),
    "megadepth1500": ("MegaDepth-1500", "姿勢誤差の AUC（5 / 10 / 20 度）", "rel_pose_error", ("5deg", "10deg", "20deg")),
}


def cells(summary: dict, key: str, thresholds: tuple[str, ...], homography: bool) -> str:
    """Metric cells of one row."""
    auc = " / ".join(f"{summary[f'{key}@{t}']:.3f}" for t in thresholds)
    if homography:
        extra = f"{summary['mprec@1px']:.3f} / {summary['mprec@3px']:.3f}"
    else:
        extra = " / ".join(f"{summary[f'mepi_prec@{t}']:.3f}" for t in ("1e-4", "5e-4", "1e-3"))
    return f"{auc} | {extra} | {summary['mnum_matches']:.1f} | {summary['seconds_per_pair']:.3f}"


def main() -> None:
    for benchmark, (title, auc_name, key, thresholds) in BENCHMARKS.items():
        homography = benchmark != "megadepth1500"
        extra = "対応点の正解率（1 / 3 px）" if homography else "エピポーラ誤差の正解率（1e-4 / 5e-4 / 1e-3）"
        print(f"#### {title}\n")
        print(f"| 特徴点 | 対応付け | {auc_name} | {extra} | 対応点の数 | 1 対の秒数 |")
        print("|---|---|---|---|---|---|")
        for prefix, feature, matcher in ROWS:
            path = RESULTS / f"{prefix}_{benchmark}.json"
            if path.exists():
                print(f"| {feature} | {matcher} | {cells(json.loads(path.read_text())['summary'], key, thresholds, homography)} |")
            else:
                print(f"| {feature} | {matcher} | 未測定 | 未測定 | 未測定 | 未測定 |")
        print()


if __name__ == "__main__":
    main()
