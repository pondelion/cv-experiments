"""Build the 3DPW evaluation sets (val for checkpoint selection, test).

- ``threedpw_val_every10``: 3DPW validation, every 10th frame (in-training
  evaluation, about 1,000 people).
- ``threedpw_test``: 3DPW test, every frame (final evaluation).

Writes the sets to ``datasets/sets/keypoint3d/`` and a manifest (counts and
checksums) to ``split_sets/{name}/manifest.json`` next to this script.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/03_3d_keypoint_detection/exp03001_dataset_preparation/prepare_3dpw.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[2]
sys.path.insert(0, str(EXP.parent / "lib_common"))

from keypoints3d.sets import annotation, write_set  # noqa: E402
from keypoints3d.threedpw import sequence_records  # noqa: E402

SOURCE = ROOT / "datasets/3dpw"
SETS = {"threedpw_val_every10": ("validation", 10), "threedpw_test": ("test", 1)}
# In this validation sequence jointPositions, trans and cam_poses are the same
# in every frame while the body pose changes, so the 3D joints are wrong (the
# pelvis sits 0.37 m behind the camera; projections are ~18,000 px off the
# dataset's 2D detections, vs <= 17 px for every other val/test sequence).
EXCLUDED = {"outdoors_crosscountry_00.pkl"}


def build(name: str, split: str, every: int) -> dict:
    """Convert one 3DPW split and return its manifest entry.

    Args:
        name: Set name.
        split: 3DPW split folder (validation / test).
        every: Frame stride.

    Returns:
        Manifest dict with counts and checksums.
    """
    images, annotations, image_ids, sources = [], [], {}, {}
    paths = sorted((SOURCE / "sequenceFiles" / split).glob("*.pkl"))
    excluded = sorted(p.name for p in paths if p.name in EXCLUDED)
    for path in (p for p in paths if p.name not in EXCLUDED):
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        records = sequence_records(path, every)
        if not records:
            continue
        # All frames of a sequence share one camera, so one image gives the size.
        width, height = Image.open(SOURCE / records[0]["image"]).size
        for record in records:
            file_name = f"3dpw/{record['image']}"
            if file_name not in image_ids:
                image_ids[file_name] = len(images) + 1
                images.append(
                    {
                        "id": image_ids[file_name],
                        "file_name": file_name,
                        "width": width,
                        "height": height,
                        "K": record["intrinsics"].round(4).tolist(),
                    }
                )
            annotations.append(
                annotation(
                    len(annotations) + 1,
                    image_ids[file_name],
                    record["joints_cam"],
                    record["joints_2d"],
                    width,
                    height,
                    sequence=record["sequence"],
                    frame=record["frame"],
                    person=record["person"],
                )
            )
    missing = sum(not (ROOT / "datasets" / i["file_name"]).exists() for i in images)
    info = {"source": "3DPW", "split": split, "frame_stride": every}
    out = ROOT / "datasets/sets/keypoint3d" / f"{name}.json"
    digest = write_set(out, images, annotations, info)
    return {
        **info,
        "sequences": len(sources),
        "excluded_sequences": excluded,
        "images": len(images),
        "people": len(annotations),
        "missing_image_files": missing,
        "json": str(out.relative_to(ROOT)),
        "sha256": digest,
        "source_sha256": sources,
    }


def main() -> None:
    """Build every 3DPW set and save the manifests."""
    for name, (split, every) in SETS.items():
        manifest = {"name": name, **build(name, split, every)}
        target = EXP / "split_sets" / name / "manifest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2) + "\n")
        print(name, {k: manifest[k] for k in ("sequences", "images", "people", "missing_image_files")})


if __name__ == "__main__":
    main()
