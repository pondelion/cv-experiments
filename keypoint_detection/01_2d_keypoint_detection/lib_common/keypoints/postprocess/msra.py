"""Read point locations from heatmaps: arg-max, quarter-pixel shift and DARK.

- ``get_heatmap_maximum``: integer location and value of each map's maximum.
- ``refine_keypoints`` (SimpleBaseline): move each peak 0.25 pixel toward the
  larger of its two neighbors, separately along x and y.
- ``refine_keypoints_dark`` (DARK): smooth the map, take its logarithm and apply
  one Newton step (second-order Taylor expansion) around the peak.

All refinements are vectorized over instances and points.
Shapes: N = instances, K = points, H/W = map height/width.
"""

from __future__ import annotations

import cv2
import numpy as np


def get_heatmap_maximum(heatmaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find each map's maximum response and its integer pixel location.

    Args:
        heatmaps: (K, H, W) or (B, K, H, W) point maps.

    Returns:
        (..., 2) float32 x/y locations and (...) maximum values. Maps whose
        maximum is not positive get location (-1, -1).

    Raises:
        ValueError: Input is not a 3D or 4D numpy array.
    """
    if not isinstance(heatmaps, np.ndarray) or heatmaps.ndim not in (3, 4):
        raise ValueError("Expected point maps shaped K,H,W or B,K,H,W")
    *leading, height, width = heatmaps.shape
    flat = heatmaps.reshape(*leading, height * width)
    index = flat.argmax(axis=-1)
    values = np.take_along_axis(flat, index[..., None], axis=-1)[..., 0]
    y, x = np.divmod(index, width)
    locations = np.stack([x, y], axis=-1).astype(np.float32)
    locations[values <= 0] = -1
    return locations, values


def gaussian_blur(heatmaps: np.ndarray, kernel: int = 11) -> np.ndarray:
    """Smooth each map (zero outside the map) and restore its original maximum.

    Modifies ``heatmaps`` in place.

    Args:
        heatmaps: (K, H, W) float32 point maps.
        kernel: Odd Gaussian window size; sigma follows OpenCV's default for it.

    Returns:
        The modified input array.

    Raises:
        ValueError: Kernel is not a positive odd integer.
    """
    if kernel < 1 or kernel % 2 != 1:
        raise ValueError("Gaussian kernel must be a positive odd integer")
    for response in heatmaps:
        peak = response.max()
        blurred = cv2.GaussianBlur(response, (kernel, kernel), 0, borderType=cv2.BORDER_CONSTANT)
        response[:] = blurred * (peak / blurred.max())
    return heatmaps


def _gather(heatmaps: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Read heatmap values at integer locations, clipping to the map.

    Args:
        heatmaps: (K, H, W) maps.
        x: (N, K) integer columns.
        y: (N, K) integer rows.

    Returns:
        (N, K) values; out-of-map locations read the nearest border pixel and
        must be masked by the caller.
    """
    height, width = heatmaps.shape[-2:]
    point = np.broadcast_to(np.arange(heatmaps.shape[0]), x.shape)
    return heatmaps[point, np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]


def refine_keypoints(keypoints: np.ndarray, heatmaps: np.ndarray) -> np.ndarray:
    """Shift peaks by 0.25 pixel toward the larger neighbor along each axis.

    The x shift needs both horizontal neighbors inside the map and the point
    strictly right of column 1; the y shift likewise for rows (reference codec
    conditions, kept as they are). Modifies ``keypoints`` in place.

    Args:
        keypoints: (N, K, 2) x/y locations from ``get_heatmap_maximum``.
        heatmaps: (K, H, W) maps.

    Returns:
        The updated ``keypoints``.
    """
    height, width = heatmaps.shape[-2:]
    x = keypoints[..., 0].astype(int)
    y = keypoints[..., 1].astype(int)
    use_x = (x > 1) & (x < width - 1) & (y > 0) & (y < height)
    use_y = (y > 1) & (y < height - 1) & (x > 0) & (x < width)
    slope_x = _gather(heatmaps, x + 1, y) - _gather(heatmaps, x - 1, y)
    slope_y = _gather(heatmaps, x, y + 1) - _gather(heatmaps, x, y - 1)
    shift = np.stack([np.where(use_x, slope_x, 0.0), np.where(use_y, slope_y, 0.0)], axis=-1)
    keypoints += np.sign(shift).astype(np.float32) * 0.25
    return keypoints


def refine_keypoints_dark(
    keypoints: np.ndarray, heatmaps: np.ndarray, blur_kernel_size: int
) -> np.ndarray:
    """Refine peaks with one Newton step on the smoothed log heatmap (DARK).

    With gradient g and Hessian Hs of log(map) at the integer peak (central
    differences, step 1 for g and step 2 for the second derivatives), the peak
    moves by -Hs^-1 g. Points within 2 pixels of the border, or with a singular
    Hessian, are left unchanged. Modifies ``keypoints`` and ``heatmaps`` in place
    (the maps become the smoothed log maps).

    Args:
        keypoints: (N, K, 2) x/y locations from ``get_heatmap_maximum``.
        heatmaps: (K, H, W) maps.
        blur_kernel_size: Gaussian window size applied before the logarithm.

    Returns:
        The updated ``keypoints``.
    """
    gaussian_blur(heatmaps, blur_kernel_size)
    np.log(np.maximum(heatmaps, 1e-10), out=heatmaps)
    height, width = heatmaps.shape[-2:]
    x = keypoints[..., 0].astype(int)
    y = keypoints[..., 1].astype(int)

    def at(dx: int, dy: int) -> np.ndarray:
        return _gather(heatmaps, x + dx, y + dy)

    gx = 0.5 * (at(1, 0) - at(-1, 0))
    gy = 0.5 * (at(0, 1) - at(0, -1))
    hxx = 0.25 * (at(2, 0) - 2 * at(0, 0) + at(-2, 0))
    hyy = 0.25 * (at(0, 2) - 2 * at(0, 0) + at(0, -2))
    hxy = 0.25 * (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1))
    det = hxx * hyy - hxy**2
    usable = (x > 1) & (x < width - 2) & (y > 1) & (y < height - 2) & (det != 0)
    safe = np.where(usable, det, 1.0)
    # Closed-form inverse of the 2x2 Hessian: [[hyy, -hxy], [-hxy, hxx]] / det
    step_x = -(hyy * gx - hxy * gy) / safe
    step_y = -(hxx * gy - hxy * gx) / safe
    keypoints[..., 0] += np.where(usable, step_x, 0.0)
    keypoints[..., 1] += np.where(usable, step_y, 0.0)
    return keypoints
