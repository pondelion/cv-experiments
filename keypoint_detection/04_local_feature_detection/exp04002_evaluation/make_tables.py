"""Print the README result tables (one per benchmark) from results/*.json.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/04_local_feature_detection/exp04002_evaluation/make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
EXTRACTORS = {"aliked": "ALIKED", "superpoint": "SuperPoint", "disk": "DISK", "sift": "SIFT"}
BENCHMARKS = {
    "hpatches": ("HPatches", "ホモグラフィ誤差の AUC（RANSAC、1 / 3 / 5 px）", "H_error_ransac", ("1px", "3px", "5px")),
    "coco_val": ("COCO の val", "ホモグラフィ誤差の AUC（RANSAC、1 / 3 / 5 px）", "H_error_ransac", ("1px", "3px", "5px")),
    "megadepth1500": ("MegaDepth-1500", "姿勢誤差の AUC（5 / 10 / 20 度）", "rel_pose_error", ("5deg", "10deg", "20deg")),
}


def row(name: str, summary: dict, key: str, thresholds: tuple[str, ...], homography: bool) -> str:
    """One markdown table row for one extractor."""
    auc = " / ".join(f"{summary[f'{key}@{t}']:.3f}" for t in thresholds)
    if homography:
        extra = f"{summary['mprec@1px']:.3f} / {summary['mprec@3px']:.3f}"
    else:
        extra = " / ".join(f"{summary[f'mepi_prec@{t}']:.3f}" for t in ("1e-4", "5e-4", "1e-3"))
    return f"| {name} | {auc} | {extra} | {summary['mnum_matches']:.1f} | {summary['seconds_per_image']:.3f} |"


def main() -> None:
    for benchmark, (title, auc_name, key, thresholds) in BENCHMARKS.items():
        homography = benchmark != "megadepth1500"
        rows, devices = [], set()
        for extractor, name in EXTRACTORS.items():
            path = RESULTS / f"{extractor}_{benchmark}.json"
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            devices.add(result["device"])
            rows.append(row(name, result["summary"], key, thresholds, homography))
        if not rows:
            continue
        extra = "対応点の正解率（1 / 3 px）" if homography else "エピポーラ誤差の正解率（1e-4 / 5e-4 / 1e-3）"
        print(f"#### {title}（{'・'.join(sorted(devices)).upper()}）\n")
        print(f"| 方式 | {auc_name} | {extra} | 対応点の数 | 1 枚の抽出の秒数 |")
        print("|---|---|---|---|---|")
        print("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
