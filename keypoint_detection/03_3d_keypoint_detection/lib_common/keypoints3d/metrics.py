"""3D joint error metrics: MPJPE and PA-MPJPE.

Shape legend: N = people, J = joints (24 SMPL joints), E = scored joints,
3 = xyz in meters.
"""

from __future__ import annotations

import numpy as np

from .joints import EVAL_JOINTS, ROOT_JOINTS


def root_relative(joints: np.ndarray) -> np.ndarray:
    """Move the origin to the midpoint of the two hips.

    Args:
        joints: (N, J, 3) joint positions.

    Returns:
        (N, J, 3) positions relative to the hip midpoint.
    """
    # (N, 2, 3) -> (N, 1, 3)
    root = joints[:, list(ROOT_JOINTS)].mean(axis=1, keepdims=True)
    return joints - root


def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Best rotation, translation and uniform scale from pred onto gt.

    Solves the similarity transform that minimises the squared distance
    (Umeyama's closed form via SVD), separately for each person.

    Args:
        pred: (N, E, 3) predicted joints.
        gt: (N, E, 3) ground-truth joints.

    Returns:
        (N, E, 3) predictions after the transform.
    """
    # Centre both point sets: (N, E, 3)
    mu_pred = pred.mean(axis=1, keepdims=True)
    mu_gt = gt.mean(axis=1, keepdims=True)
    p, g = pred - mu_pred, gt - mu_gt
    # Cross-covariance (N, 3, 3) = sum_e p_e^T g_e
    cov = np.einsum("nei,nej->nij", p, g)
    u, s, vt = np.linalg.svd(cov)
    # Flip the last axis when needed so the result is a rotation, not a
    # reflection.
    sign = np.sign(np.linalg.det(np.einsum("nij,njk->nik", u, vt)))
    d = np.ones_like(s)
    d[:, -1] = sign
    # Rotation that maps centred pred onto centred gt: R = U diag(d) V^T
    rotation = np.einsum("nij,nj,njk->nik", u, d, vt)
    scale = (s * d).sum(axis=1) / (p**2).sum(axis=(1, 2))
    # Row vectors: x' = s * x R + mu_gt
    return scale[:, None, None] * np.einsum("nei,nij->nej", p, rotation) + mu_gt


def joint_errors(pred: np.ndarray, gt: np.ndarray) -> dict[str, np.ndarray]:
    """Per-person MPJPE and PA-MPJPE in millimetres on the scored joints.

    Args:
        pred: (N, J, 3) predicted joints in meters (any camera translation).
        gt: (N, J, 3) ground-truth joints in meters.

    Returns:
        ``{"mpjpe": (N,), "pa_mpjpe": (N,)}`` in millimetres.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {gt.shape}")
    # Root-relative, then keep the scored joints: (N, J, 3) -> (N, E, 3)
    p = root_relative(pred)[:, list(EVAL_JOINTS)]
    g = root_relative(gt)[:, list(EVAL_JOINTS)]
    mpjpe = np.linalg.norm(p - g, axis=-1).mean(axis=-1)
    pa = np.linalg.norm(procrustes_align(p, g) - g, axis=-1).mean(axis=-1)
    return {"mpjpe": 1000.0 * mpjpe, "pa_mpjpe": 1000.0 * pa}
