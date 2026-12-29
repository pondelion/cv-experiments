"""Matching and the benchmark metrics of 04xxx (same logic as glue-factory).

04xxx compares keypoints + descriptors with the matcher fixed to the mutual
nearest neighbour of L2-normalized descriptors, so that the metrics measure
the features, not the matcher (05xxx does the opposite).

Metrics per benchmark:
- HPatches: homography error = mean distance of the 4 image corners mapped
  by the estimated vs. true homography (px); AUC of its recall curve up to
  1 / 3 / 5 px, for RANSAC (OpenCV) and DLT (all matches, no outlier
  rejection); match precision at 1 / 3 px (symmetric transfer error).
- MegaDepth-1500: pose error = max(rotation angle error, translation
  direction angle error) of the essential-matrix pose (OpenCV RANSAC);
  AUC up to 5 / 10 / 20 deg; epipolar precision of the matches.

Shapes: N, M keypoints of image 0 / 1; D descriptor width; K matches.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def mutual_nearest_neighbours(desc0: torch.Tensor, desc1: torch.Tensor) -> torch.Tensor:
    """Mutual nearest neighbours by cosine similarity.

    Args:
        desc0: (N, D) L2-normalized descriptors.
        desc1: (M, D) L2-normalized descriptors.

    Returns:
        (N,) index into image 1 for each keypoint of image 0, -1 if unmatched.
    """
    if len(desc0) == 0 or len(desc1) == 0:
        return torch.full((len(desc0),), -1, dtype=torch.long)
    similarity = desc0 @ desc1.T  # (N, M)
    nn01 = similarity.argmax(1)
    nn10 = similarity.argmax(0)
    mutual = nn10[nn01] == torch.arange(len(desc0), device=desc0.device)
    return torch.where(mutual, nn01, torch.full_like(nn01, -1))


def apply_homography(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Map (K, 2) points through a 3 x 3 homography."""
    mapped = np.concatenate((points, np.ones((len(points), 1))), 1) @ homography.T
    return mapped[:, :2] / mapped[:, 2:]


def symmetric_transfer_error(pts0: np.ndarray, pts1: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Mean of the forward and backward transfer distances (px).

    Args:
        pts0: (K, 2) matched points in image 0.
        pts1: (K, 2) matched points in image 1.
        homography: (3, 3) true homography 0 -> 1.

    Returns:
        (K,) errors.
    """
    forward = np.linalg.norm(apply_homography(pts0, homography) - pts1, axis=1)
    backward = np.linalg.norm(apply_homography(pts1, np.linalg.pinv(homography)) - pts0, axis=1)
    return (forward + backward) / 2


def corner_error(estimate: np.ndarray, truth: np.ndarray, size: tuple[int, int]) -> float:
    """Mean distance of the image corners mapped by both homographies (px).

    Args:
        estimate: (3, 3) estimated homography.
        truth: (3, 3) true homography.
        size: (W, H) of image 0.

    Returns:
        Error in pixels.
    """
    w, h = size
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    return float(np.linalg.norm(apply_homography(corners, estimate) - apply_homography(corners, truth), axis=1).mean())


def homography_dlt(pts0: np.ndarray, pts1: np.ndarray) -> np.ndarray | None:
    """Least-squares homography from all matches (kornia's weighted DLT, unit weights).

    Args:
        pts0: (K, 2) points.
        pts1: (K, 2) points.

    Returns:
        (3, 3) homography, or None with fewer than 4 matches.
    """
    from kornia.geometry.homography import find_homography_dlt

    if len(pts0) < 4:
        return None
    p0 = torch.tensor(pts0, dtype=torch.float32)[None]
    p1 = torch.tensor(pts1, dtype=torch.float32)[None]
    return find_homography_dlt(p0, p1, torch.ones(1, len(pts0)))[0].double().numpy()


def homography_ransac(pts0: np.ndarray, pts1: np.ndarray, threshold: float) -> np.ndarray | None:
    """OpenCV RANSAC homography (3000 iterations, confidence 0.995).

    Returns:
        (3, 3) homography, or None on failure.
    """
    if len(pts0) < 4:
        return None
    try:
        h, _ = cv2.findHomography(pts0, pts1, cv2.RANSAC, threshold, maxIters=3000, confidence=0.995)
    except cv2.error:
        return None
    return h


def angle_between(v0: np.ndarray, v1: np.ndarray) -> float:
    """Angle between two vectors (deg)."""
    cos = np.dot(v0, v1) / max(np.linalg.norm(v0) * np.linalg.norm(v1), 1e-10)
    return float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))


def pose_error(rotation: np.ndarray, translation: np.ndarray, true_rotation: np.ndarray,
               true_translation: np.ndarray) -> float:
    """max(rotation error, translation direction error) in degrees.

    The translation sign is ambiguous for an essential matrix, so the
    smaller of the angle and 180 - angle is used.
    """
    t_error = angle_between(translation, true_translation)
    t_error = min(t_error, 180 - t_error)
    cos = (np.trace(rotation.T @ true_rotation) - 1) / 2
    r_error = float(np.rad2deg(np.abs(np.arccos(np.clip(cos, -1.0, 1.0)))))
    return max(t_error, r_error)


def essential_ransac(pts0: np.ndarray, pts1: np.ndarray, k0: np.ndarray, k1: np.ndarray,
                     threshold: float) -> tuple[np.ndarray, np.ndarray] | None:
    """OpenCV essential matrix (RANSAC, confidence 0.99999) and the recovered pose.

    The pixel threshold is divided by the mean focal length of both cameras
    because the points are normalized by the intrinsics first.

    Returns:
        (R, t) of the candidate with most cheirality inliers, or None.
    """
    if len(pts0) < 5:
        return None
    f_mean = np.mean([k0[0, 0], k0[1, 1], k1[0, 0], k1[1, 1]])
    n0 = (pts0 - k0[[0, 1], [2, 2]]) / k0[[0, 1], [0, 1]]
    n1 = (pts1 - k1[[0, 1], [2, 2]]) / k1[[0, 1], [0, 1]]
    e, mask = cv2.findEssentialMat(n0, n1, np.eye(3), threshold=threshold / f_mean, prob=0.99999, method=cv2.RANSAC)
    if e is None:
        return None
    best, result = 0, None
    for candidate in np.split(e, len(e) / 3):
        n, r, t, _ = cv2.recoverPose(candidate, n0, n1, np.eye(3), 1e9, mask=mask)
        if n > best:
            best, result = n, (r, t[:, 0])
    return result


def epipolar_error(pts0: np.ndarray, pts1: np.ndarray, k0: np.ndarray, k1: np.ndarray,
                   rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Symmetric epipolar distance in normalized image coordinates.

    Returns:
        (K,) |x1^T E x0| * (1 / |E x0|_xy + 1 / |E^T x1|_xy) / 2.
    """
    tx = np.array([[0, -translation[2], translation[1]], [translation[2], 0, -translation[0]],
                   [-translation[1], translation[0], 0]])
    e = tx @ rotation
    x0 = np.concatenate(((pts0 - k0[[0, 1], [2, 2]]) / k0[[0, 1], [0, 1]], np.ones((len(pts0), 1))), 1)
    x1 = np.concatenate(((pts1 - k1[[0, 1], [2, 2]]) / k1[[0, 1], [0, 1]], np.ones((len(pts1), 1))), 1)
    residual = np.einsum("ni,ij,nj->n", x1, e, x0)
    e_x0 = x0 @ e.T
    et_x1 = x1 @ e
    d0 = np.clip(e_x0[:, 0] ** 2 + e_x0[:, 1] ** 2, 1e-6, None)
    d1 = np.clip(et_x1[:, 0] ** 2 + et_x1[:, 1] ** 2, 1e-6, None)
    return np.abs(residual) * (1 / np.sqrt(d0) + 1 / np.sqrt(d1)) / 2


def error_auc(errors: list[float], thresholds: tuple[float, ...]) -> list[float]:
    """Area under the recall-vs-error curve up to each threshold, normalized.

    Args:
        errors: One error per pair (inf for failures).
        thresholds: Upper limits.

    Returns:
        AUC per threshold, rounded to 4 digits like glue-factory.
    """
    errors = np.sort(np.asarray(errors, dtype=np.float64))
    recall = np.arange(1, len(errors) + 1) / len(errors)
    errors, recall = np.r_[0.0, errors], np.r_[0.0, recall]
    out = []
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], t]
        out.append(round(float(np.trapezoid(r, x=e) / t), 4))
    return out
