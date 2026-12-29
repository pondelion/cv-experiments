"""The common file format of 03xxx data sets (training and evaluation).

One JSON file per set, close to COCO so the 2D tools stay familiar:

- ``images``: id, file_name (relative to ``datasets/``), width, height,
  ``K`` (3x3 camera intrinsics).
- ``annotations``: id, image_id, ``bbox`` [x, y, w, h], ``joints_3d``
  (24 x 3, meters, camera frame), ``joints_2d`` (24 x 2, pixels, the
  projection of joints_3d), ``in_image`` (24 flags), plus source fields.
  COCO pseudo-annotation sets also carry ``K`` per annotation and the
  SMPL parameters ``smpl_pose`` (24 x 3 axis-angle, camera frame, root
  first) and ``smpl_betas`` (10), used by the body-model methods.

The bbox is the tight box around the projected 24 joints, clipped to the
image. Both COCO and 3DPW use this same definition so that training and
evaluation crops have the same scale; how much to pad is a training setting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .joints import SMPL_JOINT_NAMES


def joint_box(joints_2d: np.ndarray, width: int, height: int) -> list[float]:
    """Tight [x, y, w, h] around the joints, clipped to the image.

    Args:
        joints_2d: (J, 2) pixel coordinates.
        width: Image width.
        height: Image height.

    Returns:
        Box as [x, y, w, h] in pixels.
    """
    x0, y0 = np.clip(joints_2d.min(axis=0), 0, [width, height])
    x1, y1 = np.clip(joints_2d.max(axis=0), 0, [width, height])
    return [round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)]


def annotation(
    ann_id: int,
    image_id: int,
    joints_3d: np.ndarray,
    joints_2d: np.ndarray,
    width: int,
    height: int,
    **source: object,
) -> dict:
    """One person entry in the common format.

    Args:
        ann_id: Unique annotation id within the set.
        image_id: Id of the image entry.
        joints_3d: (J, 3) camera-frame joints in meters.
        joints_2d: (J, 2) projected joints in pixels.
        width: Image width.
        height: Image height.
        **source: Fields that identify the source (sequence, frame, ...).

    Returns:
        JSON-ready dict.
    """
    inside = (
        (joints_2d[:, 0] >= 0)
        & (joints_2d[:, 0] < width)
        & (joints_2d[:, 1] >= 0)
        & (joints_2d[:, 1] < height)
    )
    return {
        "id": ann_id,
        "image_id": image_id,
        "bbox": joint_box(joints_2d, width, height),
        # 0.1 mm and 0.1 px precision keep the files small.
        "joints_3d": np.round(joints_3d, 4).tolist(),
        "joints_2d": np.round(joints_2d, 1).tolist(),
        "in_image": inside.astype(int).tolist(),
        **source,
    }


def write_set(path: Path, images: list[dict], annotations: list[dict], info: dict) -> str:
    """Write a set file and return its sha256.

    Args:
        path: Output JSON path.
        images: Image entries.
        annotations: Annotation entries.
        info: Description of how the set was made.

    Returns:
        Hex digest of the written bytes.
    """
    data = {
        "info": info,
        "joint_names": list(SMPL_JOINT_NAMES),
        "images": images,
        "annotations": annotations,
    }
    payload = json.dumps(data, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def load_joints(path: Path) -> tuple[list[int], np.ndarray]:
    """Annotation ids and ground-truth joints of a set.

    Args:
        path: Set JSON path.

    Returns:
        Ids (N,) and joints (N, 24, 3) in meters.
    """
    data = json.loads(path.read_text())
    ids = [a["id"] for a in data["annotations"]]
    joints = np.asarray([a["joints_3d"] for a in data["annotations"]])
    return ids, joints
