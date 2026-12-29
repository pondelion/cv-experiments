"""Write the point schema of the 24 SMPL joints (configs/smpl24.json).

The schema is the only place where the object category enters the models:
names, kinematic tree, mirror partners, origin, and a template position per
point (the SMPL rest pose with mean shape, relative to the hip midpoint),
used by the methods that query points by template position (P3 NLF). For
another category, write the same file from that category's definition.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/03_3d_keypoint_detection/exp03004_arch_comparison/make_smpl_schema.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from keypoints3d.body_model import SMPLPoints  # noqa: E402
from keypoints3d.joints import FLIP_INDEX, ROOT_JOINTS, SMPL_JOINT_NAMES  # noqa: E402
from keypoints3d.schema import PointSchema  # noqa: E402

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
BODY_MODELS = HERE.parents[2] / "datasets" / "body_models"


def main() -> None:
    """Compute the template joints and write the schema."""
    smpl = SMPLPoints(BODY_MODELS)
    with torch.no_grad():
        # Identity rotations for all 24 joints and zero shape = rest pose.
        joints = smpl(torch.eye(3).expand(1, 24, 3, 3), torch.zeros(1, 10))[0]
    template = joints - joints[list(ROOT_JOINTS)].mean(0)
    schema = {
        "names": list(SMPL_JOINT_NAMES),
        "parents": list(PARENTS),
        "flip_indices": list(FLIP_INDEX),
        "root_indices": list(ROOT_JOINTS),
        "canonical": [[round(float(v), 5) for v in p] for p in template],
    }
    PointSchema(tuple(schema["names"]), PARENTS, tuple(FLIP_INDEX), tuple(ROOT_JOINTS))  # validate
    out = HERE / "configs" / "smpl24.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(schema, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE)}; template height {float(template[:, 1].max() - template[:, 1].min()):.3f} m")


if __name__ == "__main__":
    main()
