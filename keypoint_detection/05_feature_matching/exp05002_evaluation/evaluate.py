"""Score a public image-pair matcher on HPatches, the COCO val pairs and MegaDepth-1500.

The data, keypoint budget (top 1024 on HPatches and the COCO val pairs, top
2048 on MegaDepth-1500, detection threshold 0), RANSAC (0.5 px, OpenCV) and
summaries are those of 04xxx (exp04002); only the matcher changes. Dense
matchers get the same resized images and return their own matches.

Several sparse matchers can be given at once: they share the extracted
features (each image is extracted once per run). Results go to
``<out_dir>/<extractor>+<matcher>_<benchmark>.json`` (summary) and
``.pairs.jsonl`` (per pair). 2 threads by default: with 2 threads the MNN
values equal exp04002's exactly (4 threads change the last digits).

Usage (from the repository root):
    .venv/bin/python -u keypoint_detection/05_feature_matching/exp05002_evaluation/evaluate.py \
        --extractor superpoint --matchers mnn,lightglue,superglue --benchmark hpatches \
        --out_dir keypoint_detection/05_feature_matching/exp05002_evaluation/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from feature_matching.evaluate import evaluate_homography, evaluate_pose  # noqa: E402
from feature_matching.public import build_pair_matchers  # noqa: E402
from feature_matching.shared04 import CocoHomographyVal, HPatches, MegaDepth1500  # noqa: E402

DATASETS = HERE.parents[2] / "datasets"
BUDGET = {"hpatches": 1024, "coco_val": 1024, "megadepth1500": 2048}


def load_benchmark(name: str, limit: int | None):
    """The 04xxx benchmark, optionally cut to its first ``limit`` pairs."""
    if name == "megadepth1500":
        dataset = MegaDepth1500(DATASETS / "megadepth1500" / "megadepth1500")
        if limit:
            dataset.pairs = dataset.pairs[:limit]
    elif name == "hpatches":
        dataset = HPatches(DATASETS / "hpatches" / "hpatches-sequences-release")
        if limit:
            dataset.items = dataset.items[:limit]
    else:
        dataset = CocoHomographyVal(DATASETS / "sets" / "local_features" / "coco_homography_val_500_v1.json",
                                    DATASETS, limit)
    return dataset


def main() -> None:
    """Parse arguments, evaluate, write the summary and per-pair records."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extractor", default=None, help="aliked / superpoint / disk / sift (sparse matchers)")
    parser.add_argument("--matchers", required=True, help="comma list of mnn / lightglue / superglue, or loftr")
    parser.add_argument("--benchmark", required=True, choices=sorted(BUDGET))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, help="first N pairs only (code checks)")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    matchers = build_pair_matchers(args.extractor, args.matchers.split(","), BUDGET[args.benchmark], device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, matcher in matchers.items():
        dataset = load_benchmark(args.benchmark, args.limit)
        if args.benchmark == "megadepth1500":
            summary, records = evaluate_pose(matcher, dataset)
        else:
            summary, records = evaluate_homography(matcher, dataset)
        result = {"extractor": args.extractor, "matcher": name, "benchmark": args.benchmark,
                  "pairs": len(records), "max_keypoints": BUDGET[args.benchmark] if args.extractor else None,
                  "device": args.device, "threads": args.threads, "summary": summary}
        out = out_dir / f"{args.extractor or 'dense'}+{name}_{args.benchmark}.json"
        out.write_text(json.dumps(result, indent=1) + "\n")
        out.with_suffix(".pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
