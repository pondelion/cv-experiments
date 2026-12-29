"""Score a feature extractor on HPatches, MegaDepth-1500 and the COCO val pairs.

The matcher is fixed (mutual nearest neighbour) and so is the keypoint
budget per benchmark (top 1024 on HPatches and the COCO val pairs, top 2048
on MegaDepth-1500, detection threshold 0), as in glue-factory's ``*+NN``
configurations. RANSAC thresholds are the same for every method: 0.5 px
(OpenCV) for both the homography and the essential matrix.

Public extractors (LightGlue package, official weights) are available as
reference points: ``aliked`` (aliked-n16), ``superpoint``, ``disk``, ``sift``
(OpenCV, RootSIFT; keeps its COLMAP detection threshold).

Usage (from the repository root):
    .venv/bin/python -u keypoint_detection/04_local_feature_detection/exp04002_evaluation/evaluate.py \
        --extractor aliked --benchmark hpatches --device cpu --out .../results/aliked_hpatches.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from local_features.benchmarks import CocoHomographyVal, HPatches, MegaDepth1500  # noqa: E402
from local_features.evaluate import evaluate_hpatches, evaluate_megadepth  # noqa: E402

DATASETS = HERE.parents[2] / "datasets"
BUDGET = {"hpatches": 1024, "coco_val": 1024, "megadepth1500": 2048}


def public_extractor(name: str, max_keypoints: int, device: torch.device):
    """A LightGlue-package extractor wrapped to the 04xxx interface.

    Args:
        name: aliked / superpoint / disk / sift.
        max_keypoints: Keypoint budget.
        device: Device.

    Returns:
        Callable image (1, 3, H, W) -> keypoints (N, 2), descriptors (N, D), keypoint_scores (N,).
    """
    import lightglue

    if name == "aliked":
        model = lightglue.ALIKED(max_num_keypoints=max_keypoints, detection_threshold=0.0)
    elif name == "superpoint":
        model = lightglue.SuperPoint(max_num_keypoints=max_keypoints, detection_threshold=0.0, nms_radius=3)
    elif name == "disk":
        model = lightglue.DISK(max_num_keypoints=max_keypoints, detection_threshold=0.0)
    elif name == "sift":
        model = lightglue.SIFT(max_num_keypoints=max_keypoints, backend="opencv")
    else:
        raise KeyError(name)
    model = model.eval().to(device)

    def run(image: torch.Tensor) -> dict:
        out = model({"image": image})
        descriptors = torch.nn.functional.normalize(out["descriptors"][0], dim=-1)
        return {"keypoints": out["keypoints"][0], "descriptors": descriptors,
                "keypoint_scores": out["keypoint_scores"][0]}

    return run


def main() -> None:
    """Parse arguments, evaluate, write the summary and per-pair records."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extractor", required=True)
    parser.add_argument("--benchmark", required=True, choices=sorted(BUDGET))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="first N pairs only (code checks)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    extractor = public_extractor(args.extractor, BUDGET[args.benchmark], device)
    if args.benchmark == "megadepth1500":
        dataset = MegaDepth1500(DATASETS / "megadepth1500" / "megadepth1500")
        if args.limit:
            dataset.pairs = dataset.pairs[: args.limit]
        summary, records = evaluate_megadepth(extractor, dataset, device)
    else:
        if args.benchmark == "hpatches":
            dataset = HPatches(DATASETS / "hpatches" / "hpatches-sequences-release")
            if args.limit:
                dataset.items = dataset.items[: args.limit]
        else:
            dataset = CocoHomographyVal(DATASETS / "sets" / "local_features" / "coco_homography_val_500_v1.json",
                                        DATASETS, args.limit)
        summary, records = evaluate_hpatches(extractor, dataset, device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"extractor": args.extractor, "benchmark": args.benchmark, "pairs": len(records),
              "max_keypoints": BUDGET[args.benchmark], "device": args.device, "summary": summary}
    out.write_text(json.dumps(result, indent=1) + "\n")
    out.with_suffix(".pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
