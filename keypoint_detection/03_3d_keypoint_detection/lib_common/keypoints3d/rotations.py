"""Rotation representations used by the body-model methods."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """Continuous 6D representation (Zhou et al. 2019) to rotation matrices.

    The 6 numbers are read as a 2 x 3 array whose rows are the first two
    columns of the matrix (HMR 2.0's convention); Gram-Schmidt makes them
    orthonormal and the cross product gives the third column.

    Args:
        x: (..., 6) values.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    pair = rearrange(x, "... (c r) -> ... r c", c=2, r=3)  # (..., 3 rows, 2 cols)
    a1, a2 = pair[..., 0], pair[..., 1]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def axis_angle_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula.

    Args:
        x: (..., 3) axis times angle (radians).

    Returns:
        (..., 3, 3) rotation matrices.
    """
    angle = x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    axis = x / angle
    cos, sin = torch.cos(angle)[..., None], torch.sin(angle)[..., None]
    ax, ay, az = axis.unbind(-1)
    zero = torch.zeros_like(ax)
    skew = torch.stack((zero, -az, ay, az, zero, -ax, -ay, ax, zero), -1)
    skew = rearrange(skew, "... (r c) -> ... r c", r=3, c=3)
    eye = torch.eye(3, dtype=x.dtype, device=x.device).expand_as(skew)
    outer = axis[..., :, None] * axis[..., None, :]
    return cos * eye + sin * skew + (1 - cos) * outer


def flip_axis_angle(pose: np.ndarray, flip_indices: tuple[int, ...]) -> np.ndarray:
    """Body pose of the mirrored image (x -> -x in the camera frame).

    Mirroring conjugates every rotation by diag(-1, 1, 1), which negates the
    y and z components of an axis-angle vector; left and right joints swap.

    Args:
        pose: (J, 3) axis-angle per joint, root first.
        flip_indices: Mirror partner of each joint.

    Returns:
        (J, 3) mirrored pose.
    """
    flipped = np.asarray(pose)[list(flip_indices)].copy()
    flipped[:, 1:] *= -1
    return flipped
