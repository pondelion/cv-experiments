"""Random homographies for synthetic image pairs (COCO training / val pairs).

Same sampling rules as glue-factory's ``sample_homography_corners`` (used to
pre-train LightGlue on homographies): the four corners of the full image are
pulled inwards by random offsets (up to ``difficulty`` of the size), the
quadrilateral must stay convex, it is rotated by one of ``n_angles`` evenly
spaced angles within +-``max_angle * difficulty`` that keep it inside the
image, and shifted by a random translation. The homography maps this
quadrilateral of the source image onto a ``patch_shape`` output view.

Coordinates: (x, y) in pixels; shapes are (width, height).
"""

from __future__ import annotations

import math

import numpy as np


def center_patch(shape: tuple[float, float], patch: tuple[float, float] | None = None) -> np.ndarray:
    """Corners of a centered rectangle (integer-truncated like the official code).

    Args:
        shape: (W, H) of the frame.
        patch: (w, h) of the rectangle; the whole frame if None.

    Returns:
        (4, 2) corners in the order (left, bottom), (left, top), (right, top), (right, bottom).
    """
    width, height = shape
    pw, ph = patch if patch is not None else shape
    left, right = int((width - pw) / 2), int((width + pw) / 2)
    low, high = int((height - ph) / 2), int((height + ph) / 2)
    return np.array([[left, low], [left, high], [right, high], [right, low]])


def is_convex(quad: np.ndarray, min_convexity: float) -> bool:
    """True if every turn of the polygon has a cross product below -min_convexity."""
    for i in range(len(quad)):
        (x1, y1), (x2, y2), (x3, y3) = quad[i - 1], quad[i], quad[(i + 1) % len(quad)]
        if (x2 - x1) * (y3 - y2) - (x3 - x2) * (y2 - y1) > -min_convexity:
            return False
    return True


def four_point_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Exact homography with H src_i ~ dst_i for 4 correspondences (h33 = 1).

    Args:
        src: (4, 2) points.
        dst: (4, 2) points.

    Returns:
        (3, 3) homography.
    """
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -x * u, -y * u])
        rows.append([0, 0, 0, x, y, 1, -x * v, -y * v])
        rhs += [u, v]
    h = np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def sample_homography(
    shape: tuple[int, int],
    patch_shape: tuple[int, int],
    rng: np.random.Generator | np.random.RandomState,
    difficulty: float = 0.7,
    translation: float = 1.0,
    n_angles: int = 10,
    max_angle: float = 45.0,
    min_convexity: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Random homography from the source image to a patch-sized view.

    Defaults are glue-factory's LightGlue homography pre-training settings
    (difficulty 0.7, max_angle 45, translation 1, 10 angles, convexity 0.05).

    Args:
        shape: (W, H) of the source image.
        patch_shape: (w, h) of the output view.
        rng: Random generator (``uniform`` and ``shuffle`` are used).
        difficulty: Fraction of the size the corners may move inwards.
        translation: Fraction of the free translation range used.
        n_angles: Number of candidate rotation angles.
        max_angle: Largest rotation (deg) at difficulty 1.
        min_convexity: Required convexity margin.

    Returns:
        (3, 3) homography source -> view, and the (4, 2) source quadrilateral
        that maps onto the view corners.
    """
    shape_arr = np.array(shape, dtype=np.float64)
    full = center_patch(shape)
    inner = center_patch(shape, (shape[0] * (1 - difficulty), shape[1] * (1 - difficulty)))
    scale = inner - full
    while True:
        quad = full + rng.uniform(0.0, 1.0, size=(4, 2)) * scale
        if is_convex(quad / shape_arr, min_convexity):
            break
    quad = quad - quad.mean(0, keepdims=True) + inner.mean(0, keepdims=True)
    if n_angles > 0 and difficulty > 0:
        limit = math.radians(max_angle) * difficulty
        angles = np.linspace(-limit, limit, n_angles)
        rng.shuffle(angles)
        rng.shuffle(angles)
        angles = np.concatenate([[0.0], angles])
        center = quad.mean(0, keepdims=True)
        rotations = np.stack([np.cos(angles), -np.sin(angles), np.sin(angles), np.cos(angles)], 1).reshape(-1, 2, 2)
        rotated = (quad - center)[None] @ rotations + center  # (n_angles + 1, 4, 2)
        # As in the official loop, candidates 1 .. n_angles - 1 are tried in order.
        for candidate in rotated[1:n_angles]:
            relative = candidate / shape_arr
            if np.all((relative >= 0.0) & (relative < 1.0)):
                quad = candidate
                break
    if translation > 0:
        low, high = -quad.min(0), shape_arr - quad.max(0)
        quad = quad + rng.uniform(low, high)[None] * translation * difficulty
    view = center_patch(patch_shape)
    return four_point_homography(quad, view), quad
