"""Score 3D joint predictions against a 03xxx evaluation set.

Predictions are a JSON list ``[{"id": annotation_id, "joints_3d": 24 x 3}]``
in meters, camera frame, SMPL joint order. Only the scored joints
(``EVAL_JOINTS``) are read, so a method without hands / feet / spine may put
any finite value there. The absolute position does not matter: both sides
are made relative to the hip midpoint. A missing prediction is an error.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/03_3d_keypoint_detection/exp03002_evaluation/evaluate.py \
        --set datasets/sets/keypoint3d/threedpw_test.json --pred PRED.json --out metrics.json
    # Reference baseline (no image input): predict the mean val pose for everyone.
    .venv/bin/python .../evaluate.py --set .../threedpw_test.json --mean-pose-from .../threedpw_val_every10.json --out ...
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parent / "lib_common"))

from keypoints3d.metrics import joint_errors, root_relative  # noqa: E402


def score(set_path: Path, predictions: dict[int, np.ndarray]) -> dict:
    """Overall and per-sequence MPJPE / PA-MPJPE.

    Args:
        set_path: Evaluation set JSON.
        predictions: Annotation id -> (24, 3) joints in meters.

    Returns:
        Metrics dict (millimetres).

    Raises:
        ValueError: A prediction is missing, malformed or not finite.
    """
    data = json.loads(set_path.read_text())
    anns = data["annotations"]
    missing = [a["id"] for a in anns if a["id"] not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} annotations have no prediction, e.g. {missing[:5]}")
    gt = np.asarray([a["joints_3d"] for a in anns])  # (N, 24, 3)
    pred = np.stack([predictions[a["id"]] for a in anns])  # (N, 24, 3)
    if not np.isfinite(pred).all():
        raise ValueError("Predictions contain NaN or inf")
    errors = joint_errors(pred, gt)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, a in enumerate(anns):
        groups[a.get("sequence", "all")].append(index)
    return {
        "set": data["info"],
        "people": len(anns),
        "mpjpe_mm": float(errors["mpjpe"].mean()),
        "pa_mpjpe_mm": float(errors["pa_mpjpe"].mean()),
        "per_sequence": {
            name: {
                "people": len(idx),
                "mpjpe_mm": float(errors["mpjpe"][idx].mean()),
                "pa_mpjpe_mm": float(errors["pa_mpjpe"][idx].mean()),
            }
            for name, idx in sorted(groups.items())
        },
    }


def main() -> None:
    """Evaluate a prediction file, or the mean-pose reference baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pred", type=Path)
    source.add_argument("--mean-pose-from", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    anns = json.loads(args.set.read_text())["annotations"]
    if args.pred:
        rows = json.loads(args.pred.read_text())
        predictions = {r["id"]: np.asarray(r["joints_3d"], dtype=float) for r in rows}
        method = str(args.pred)
    else:
        reference = np.asarray(
            [a["joints_3d"] for a in json.loads(args.mean_pose_from.read_text())["annotations"]]
        )
        mean_pose = root_relative(reference).mean(axis=0)  # (24, 3)
        predictions = {a["id"]: mean_pose for a in anns}
        method = f"mean root-relative pose of {args.mean_pose_from.name}"
    result = {"method": method, **score(args.set, predictions)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("method", "people", "mpjpe_mm", "pa_mpjpe_mm")}))


if __name__ == "__main__":
    main()
