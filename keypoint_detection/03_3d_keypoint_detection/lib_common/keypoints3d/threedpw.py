"""Read 3DPW sequence files into per-person, per-frame records.

3DPW stores, per sequence, the 24 SMPL joint positions of each actor in world
coordinates, one world-to-camera matrix per frame, and the camera intrinsics.
We convert the joints to the camera frame and project them to pixels.

Shape legend: F = frames, J = 24 joints, 3 = xyz (meters) or 2 = uv (pixels).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from einops import rearrange


def project(joints_cam: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Pinhole projection of camera-frame points.

    Args:
        joints_cam: (J, 3) points in the camera frame (meters).
        intrinsics: (3, 3) matrix K.

    Returns:
        (J, 2) pixel coordinates.
    """
    uvw = joints_cam @ intrinsics.T  # (J, 3)
    return uvw[:, :2] / uvw[:, 2:]


def sequence_records(path: Path, every: int = 1) -> list[dict]:
    """Records for every actor in every ``every``-th valid frame.

    Frames whose camera pose was not aligned to the image
    (``campose_valid`` false) are skipped, as in the official evaluation.

    Args:
        path: A ``sequenceFiles/{split}/{name}.pkl`` file.
        every: Keep frames whose index is a multiple of this value.

    Returns:
        Dicts with sequence, frame, person, image name, K, camera-frame
        joints (J, 3) and projected joints (J, 2).
    """
    with path.open("rb") as handle:
        seq = pickle.load(handle, encoding="latin1")
    name = str(seq["sequence"])
    intrinsics = np.asarray(seq["cam_intrinsics"], dtype=np.float64)
    records = []
    for person, flat in enumerate(seq["jointPositions"]):
        # (F, 72) -> (F, 24, 3)
        world = rearrange(np.asarray(flat), "f (j c) -> f j c", c=3)
        valid = np.asarray(seq["campose_valid"][person], dtype=bool)
        for frame in range(0, len(world), every):
            if not valid[frame]:
                continue
            # World -> camera: x_cam = R x_world + t (checked against the
            # dataset's 2D detections: median 8 px vs 659 px when inverted).
            extrinsic = np.asarray(seq["cam_poses"][frame])
            cam = world[frame] @ extrinsic[:3, :3].T + extrinsic[:3, 3]
            records.append(
                {
                    "sequence": name,
                    "frame": frame,
                    "person": person,
                    "image": f"imageFiles/{name}/image_{frame:05d}.jpg",
                    "intrinsics": intrinsics,
                    "joints_cam": cam,
                    "joints_2d": project(cam, intrinsics),
                }
            )
    return records
