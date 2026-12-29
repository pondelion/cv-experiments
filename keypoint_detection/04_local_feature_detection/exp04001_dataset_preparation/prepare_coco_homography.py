"""COCO image lists for synthetic-homography training, and fixed val pairs.

04xxx trains without annotations: two random homographies of the same COCO
image give an image pair whose point correspondence is known exactly
(SuperPoint trains on COCO this way; XFeat mixes such COCO pairs with
MegaDepth). The test sets are real (HPatches, MegaDepth-1500), so the model
selection uses a separate synthetic val set made here once, with fixed
homographies, from COCO val2017 (never used for training).

Outputs (``datasets/sets/local_features/``):
  - ``coco_homography_train_20k_v1.json``: 20,000 COCO train2017 file names
    (random, seed 0), the size XFeat uses ("COCO_20k").
  - ``coco_homography_train_2k_v1.json``: 2,000 of those 20,000 (random,
    seed 3), the training set of the method comparisons: small enough that
    every method can be trained to convergence (up to 100 epochs) in time.
  - ``coco_homography_val_500_v1.json``: 500 COCO val2017 images (seed 1),
    each with two 640 x 480 views; per pair H0 (image -> view0), H1
    (image -> view1) and H_0to1 = H1 H0^-1. Homographies follow glue-factory's
    LightGlue homography pre-training settings (difficulty 0.7, max angle 45).
    No photometric change is applied to the val views.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/04_local_feature_detection/exp04001_dataset_preparation/prepare_coco_homography.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from local_features.homography import sample_homography  # noqa: E402

DATASETS = HERE.parents[2] / "datasets"
OUT = DATASETS / "sets" / "local_features"
PATCH = (640, 480)


def main() -> None:
    """Write both files and their manifests."""
    OUT.mkdir(parents=True, exist_ok=True)
    train_names = sorted(p.name for p in (DATASETS / "coco" / "train2017").glob("*.jpg"))
    train = sorted(np.random.default_rng(0).choice(train_names, 20_000, replace=False).tolist())
    train_2k = sorted(np.random.default_rng(3).choice(train, 2_000, replace=False).tolist())  # subset of the 20k
    val_names = sorted(p.name for p in (DATASETS / "coco" / "val2017").glob("*.jpg"))
    val_pick = sorted(np.random.default_rng(1).choice(val_names, 500, replace=False).tolist())
    rng = np.random.RandomState(2)  # same generator type as the official sampler
    pairs = []
    for name in val_pick:
        with Image.open(DATASETS / "coco" / "val2017" / name) as image:
            size = image.size  # (W, H)
        h0, _ = sample_homography(size, PATCH, rng)
        h1, _ = sample_homography(size, PATCH, rng)
        pairs.append({"file_name": f"coco/val2017/{name}", "image_size": list(size), "view_size": list(PATCH),
                      "H0": np.round(h0, 8).tolist(), "H1": np.round(h1, 8).tolist(),
                      "H_0to1": np.round(h1 @ np.linalg.inv(h0), 8).tolist()})
    files = {
        "coco_homography_train_20k_v1.json": {"info": {"source": "coco/train2017", "seed": 0},
                                              "file_names": [f"coco/train2017/{n}" for n in train]},
        "coco_homography_train_2k_v1.json": {"info": {"source": "coco/train2017", "subset_of":
                                                      "coco_homography_train_20k_v1", "seed": 3},
                                             "file_names": [f"coco/train2017/{n}" for n in train_2k]},
        "coco_homography_val_500_v1.json": {"info": {"source": "coco/val2017", "seed_images": 1, "seed_homography": 2,
                                                     "homography": "difficulty 0.7, max_angle 45, translation 1, "
                                                                   "n_angles 10, min_convexity 0.05, view 640x480"},
                                            "pairs": pairs},
    }
    for file_name, content in files.items():
        text = json.dumps(content) + "\n"
        (OUT / file_name).write_text(text)
        count = len(content.get("file_names", content.get("pairs", [])))
        manifest = {"file": f"datasets/sets/local_features/{file_name}", "count": count,
                    "sha256": hashlib.sha256(text.encode()).hexdigest()}
        folder = HERE / "split_sets" / file_name.removesuffix(".json")  # same layout as exp01001 / exp03001
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        print(manifest)


if __name__ == "__main__":
    main()
