"""Check that the 04xxx data reused by 05xxx are unchanged.

05xxx matches image pairs with the same data as 04xxx (exp04001): COCO
train2017 images for training (homography pairs made on the fly), the 500
fixed COCO val homography pairs for validation, HPatches and MegaDepth-1500
for the test. Nothing is downloaded. This script recomputes what exp04001
recorded (SHA-256 of the image lists, completeness of the benchmarks) and
writes ``split_sets/reuse_check.json`` with the comparison.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/05_feature_matching/exp05001_dataset_preparation/check_sets.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
EXP04001 = REPOSITORY / "keypoint_detection" / "04_local_feature_detection" / "exp04001_dataset_preparation"


def load_exp04001():
    """The check functions of exp04001's ``prepare_benchmarks.py`` (no download is triggered)."""
    spec = importlib.util.spec_from_file_location("prepare_benchmarks", EXP04001 / "prepare_benchmarks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    """Compare the current files with exp04001's manifests and write the result."""
    prepare = load_exp04001()
    results = {}
    for name in ("coco_homography_train_20k_v1", "coco_homography_val_500_v1"):
        recorded = json.loads((EXP04001 / "split_sets" / name / "manifest.json").read_text())
        path = REPOSITORY / recorded["file"]
        count = len(json.loads(path.read_text())["file_names"]) if "train" in name else None
        now = {"sha256": prepare.sha256(path)}
        results[name] = {"file": recorded["file"], "same_sha256": now["sha256"] == recorded["sha256"],
                         "count": recorded["count"] if count is None else count}
    for name, check in (("hpatches", prepare.check_hpatches), ("megadepth1500", prepare.check_megadepth)):
        recorded = json.loads((EXP04001 / "split_sets" / name / "manifest.json").read_text())
        now = check(REPOSITORY / recorded["root"])
        same = all(now[k] == recorded[k] for k in now)
        results[name] = {"root": recorded["root"], "same_counts": same, **now}
    out = HERE / "split_sets" / "reuse_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
