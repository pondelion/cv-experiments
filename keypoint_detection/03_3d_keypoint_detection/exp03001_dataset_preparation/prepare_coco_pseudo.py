"""Build COCO training sets with 3D joints from the pseudo SMPL annotations.

For every person with 2D keypoints (``num_keypoints > 0``, not crowd) in the
images of the 01xxx split ``coco_keypoints_2k_v1`` (train and val, both from
COCO train2017), the pseudo SMPL parameters are passed through the neutral
SMPL body model. Its first 24 output joints are the SMPL joints, already in
the camera frame (the parameters include the translation), and are projected
with the annotation's focal length and principal point.

Needs the SMPL body model: ``datasets/body_models/smpl/SMPL_NEUTRAL.pkl``.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/03_3d_keypoint_detection/exp03001_dataset_preparation/prepare_coco_pseudo.py --source three_recipes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[2]
sys.path.insert(0, str(EXP.parent / "lib_common"))

from keypoints3d.sets import annotation, write_set  # noqa: E402

PSEUDO = {
    "neuralannot": "datasets/coco_3d_pseudo/neuralannot_MSCOCO_train_SMPL.json",
    "three_recipes": "datasets/coco_3d_pseudo/three_recipes_MSCOCO_train_SMPL.json",
}
SPLIT_IDS = (
    ROOT
    / "keypoint_detection/01_2d_keypoint_detection/exp01001_dataset_preparation"
    / "split_sets/coco_keypoints_2k_v1"
)
COCO = ROOT / "datasets/coco/annotations/person_keypoints_train2017.json"
BODY_MODELS = ROOT / "datasets/body_models"


def smpl_joints(params: list[dict], batch: int = 512) -> np.ndarray:
    """Camera-frame SMPL joints for a list of pseudo annotations.

    Args:
        params: ``smpl_param`` dicts with pose (72), shape (10), trans (3).
        batch: People per forward pass.

    Returns:
        (N, 24, 3) joints in meters.
    """
    import smplx

    model = smplx.create(str(BODY_MODELS), "smpl", gender="neutral")
    out = []
    with torch.no_grad():
        for start in range(0, len(params), batch):
            chunk = params[start : start + batch]
            pose = torch.tensor([p["pose"] for p in chunk], dtype=torch.float32)
            output = model(
                global_orient=pose[:, :3],
                body_pose=pose[:, 3:],
                betas=torch.tensor([p["shape"] for p in chunk], dtype=torch.float32),
                transl=torch.tensor([p["trans"] for p in chunk], dtype=torch.float32),
            )
            # smplx appends extra vertex-based joints after the 24 SMPL ones.
            out.append(output.joints[:, :24].numpy())
    return np.concatenate(out)


def main() -> None:
    """Build the train and val sets for one pseudo-annotation source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(PSEUDO), required=True)
    args = parser.parse_args()
    pseudo_path = ROOT / PSEUDO[args.source]
    pseudo = json.loads(pseudo_path.read_text())
    coco = json.loads(COCO.read_text())
    images = {i["id"]: i for i in coco["images"]}
    for split in ("train", "val"):
        wanted = set(json.loads((SPLIT_IDS / f"{split}_image_ids.json").read_text()))
        people = [
            a
            for a in coco["annotations"]
            if a["image_id"] in wanted and a["num_keypoints"] > 0 and not a["iscrowd"]
        ]
        missing = [a["id"] for a in people if str(a["id"]) not in pseudo]
        people = [a for a in people if str(a["id"]) in pseudo]
        joints = smpl_joints([pseudo[str(a["id"])]["smpl_param"] for a in people])
        out_images, out_anns, seen = [], [], set()
        for person, cam in zip(people, joints):
            image = images[person["image_id"]]
            cam_param = pseudo[str(person["id"])]["cam_param"]
            # Pinhole projection with the annotation's own intrinsics.
            k = np.array(
                [
                    [cam_param["focal"][0], 0, cam_param["princpt"][0]],
                    [0, cam_param["focal"][1], cam_param["princpt"][1]],
                    [0, 0, 1],
                ]
            )
            uvw = cam @ k.T
            uv = uvw[:, :2] / uvw[:, 2:]
            if image["id"] not in seen:
                seen.add(image["id"])
                out_images.append(
                    {
                        "id": image["id"],
                        "file_name": f"coco/train2017/{image['file_name']}",
                        "width": image["width"],
                        "height": image["height"],
                    }
                )
            entry = annotation(
                person["id"], image["id"], cam, uv, image["width"], image["height"],
                coco_bbox=person["bbox"],
            )
            # Each COCO person has its own fitted camera, so K lives here.
            entry["K"] = k.round(4).tolist()
            # Body-model methods also learn the parameters themselves:
            # axis-angle pose (24 x 3, root first, camera frame) and shape.
            smpl = pseudo[str(person["id"])]["smpl_param"]
            entry["smpl_pose"] = np.round(smpl["pose"], 5).tolist()
            entry["smpl_betas"] = np.round(smpl["shape"], 5).tolist()
            out_anns.append(entry)
        name = f"coco_kpt3d_{args.source}_2k_v1_{split}"
        info = {"source": f"COCO train2017 + {args.source}", "split": split}
        out = ROOT / "datasets/sets/keypoint3d" / f"{name}.json"
        digest = write_set(out, out_images, out_anns, info)
        manifest = {
            "name": name,
            **info,
            "images": len(out_images),
            "people": len(out_anns),
            "people_without_pseudo": missing,
            "json": str(out.relative_to(ROOT)),
            "sha256": digest,
            "pseudo_sha256": hashlib.sha256(pseudo_path.read_bytes()).hexdigest(),
        }
        target = EXP / "split_sets" / name / "manifest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2) + "\n")
        print(name, {k: manifest[k] for k in ("images", "people")}, "without pseudo", len(missing))


if __name__ == "__main__":
    main()
