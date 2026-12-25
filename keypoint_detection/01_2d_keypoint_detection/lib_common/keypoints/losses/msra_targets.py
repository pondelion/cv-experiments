"""Gaussian heatmap targets of the MSRA (SimpleBaseline) and DARK codecs.

Both functions draw, for every labelled point, a 2D Gaussian on a map of the
output resolution and merge overlapping instances with an elementwise maximum.

- ``generate_gaussian_heatmaps`` (SimpleBaseline): the center is rounded to an
  integer pixel and the Gaussian is cut to a square window of half-width
  3 sigma around it.
- ``generate_unbiased_gaussian_heatmaps`` (DARK): the center keeps its
  fractional position and the Gaussian covers the whole map.

Shapes: N = instances, K = points, H/W = map height/width.
"""

from __future__ import annotations

import numpy as np


def _window_bounds(
    center: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first and one-past-last pixel of a Gaussian window.

    The bounds are truncated toward zero, which is how the reference codec
    turns ``center - radius`` and ``center + radius + 1`` into integers.

    Args:
        center: (2,) integer x/y center of the window.
        radius: Half-width of the window (3 sigma).

    Returns:
        (2,) first pixel and (2,) one-past-last pixel, both int64.
    """
    first = np.trunc(center - radius).astype(np.int64)
    stop = np.trunc(center + radius + 1).astype(np.int64)
    return first, stop


def generate_gaussian_heatmaps(
    heatmap_size: tuple[int, int],
    keypoints: np.ndarray,
    keypoints_visible: np.ndarray,
    sigma: float | tuple[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw window-limited Gaussians around rounded point centers.

    The window covers pixels [first, stop) on each axis. Inside it the Gaussian
    peak sits at ``first + floor((2 * radius + 1) / 2)``, which equals the
    rounded center whenever 3 sigma is an integer.

    Args:
        heatmap_size: Map (W, H).
        keypoints: (N, K, >=2) point coordinates in map pixels, x/y first.
        keypoints_visible: (N, K) target weights; points below 0.5 are skipped.
        sigma: Gaussian standard deviation in map pixels, shared or per instance.

    Returns:
        (K, H, W) float32 maps and (N, K) weights, with points whose window lies
        entirely outside the map set to 0.
    """
    width, height = heatmap_size
    num_instances, num_points = keypoints.shape[:2]
    maps = np.zeros((num_points, height, width), dtype=np.float32)
    weights = keypoints_visible.copy()
    sigmas = [sigma] * num_instances if isinstance(sigma, (int, float)) else sigma
    columns = np.arange(width, dtype=np.int64)
    rows = np.arange(height, dtype=np.int64)
    for instance, deviation in enumerate(sigmas):
        radius = 3 * deviation
        # Peak offset inside the window: floor((2 * radius + 1) / 2), i.e. radius
        # for integer radii (the reference codec's patch center)
        offset = int((2 * radius + 1) // 2)
        for point in np.flatnonzero(keypoints_visible[instance] >= 0.5):
            # "+0.5 then truncate toward zero", as in the reference codec
            # (differs from rounding for coordinates below -0.5)
            center = np.trunc(keypoints[instance, point, :2] + 0.5)
            first, stop = _window_bounds(center, radius)
            if first[0] >= width or first[1] >= height or stop[0] < 0 or stop[1] < 0:
                weights[instance, point] = 0
                continue
            peak = first + offset
            # Pixels inside the window, per axis: (W,) and (H,) masks.
            inside_x = (columns >= first[0]) & (columns < stop[0])
            inside_y = (rows >= first[1]) & (rows < stop[1])
            dx = (columns[inside_x] - peak[0]).astype(np.float32)
            dy = (rows[inside_y] - peak[1]).astype(np.float32)
            # (h, 1) + (1, w) -> (h, w) Gaussian values on the window
            window = np.exp(-(dy[:, None] ** 2 + dx[None, :] ** 2) / (2 * deviation**2))
            region = maps[point][np.ix_(inside_y, inside_x)]
            maps[point][np.ix_(inside_y, inside_x)] = np.maximum(region, window)
    return maps, weights


def generate_unbiased_gaussian_heatmaps(
    heatmap_size: tuple[int, int],
    keypoints: np.ndarray,
    keypoints_visible: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw full-map Gaussians at fractional point centers (DARK targets).

    Args:
        heatmap_size: Map (W, H).
        keypoints: (N, K, >=2) point coordinates in map pixels, x/y first.
        keypoints_visible: (N, K) target weights; points below 0.5 are skipped.
        sigma: Gaussian standard deviation in map pixels.

    Returns:
        (K, H, W) float32 maps and (N, K) weights, with points farther than
        3 sigma outside the map set to 0.
    """
    width, height = heatmap_size
    maps = np.zeros((keypoints.shape[1], height, width), dtype=np.float32)
    weights = keypoints_visible.copy()
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    reach = 3 * sigma
    for instance, point in zip(*np.nonzero(keypoints_visible >= 0.5)):
        x, y = keypoints[instance, point, :2]
        if x - reach >= width or y - reach >= height or x + reach + 1 < 0 or y + reach + 1 < 0:
            weights[instance, point] = 0
            continue
        # (H, 1) + (1, W) -> (H, W)
        gaussian = np.exp(-((ys[:, None] - y) ** 2 + (xs[None, :] - x) ** 2) / (2 * sigma**2))
        np.maximum(maps[point], gaussian, out=maps[point])
    return maps, weights
