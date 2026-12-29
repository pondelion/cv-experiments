"""Pinhole camera helpers for crops (x right, y down, z forward).

Pixel coordinates use the pixel-center convention of the 2D library: the
center of the top-left pixel is (0, 0).
"""

from __future__ import annotations

import numpy as np
import torch
from einops import rearrange


def crop_intrinsics(
    intrinsics: np.ndarray,
    left: float,
    top: float,
    width: float,
    height: float,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Intrinsics of the resized crop, so that projecting gives crop pixels.

    The crop maps u -> (u - left + 0.5) * sx - 0.5 (same as the 2D crop
    transform); applying that to u = fx * X / Z + cx gives the new matrix.

    Args:
        intrinsics: 3 x 3 matrix of the original image.
        left: Crop boundary in original pixels.
        top: Crop boundary in original pixels.
        width: Crop width before resizing.
        height: Crop height before resizing.
        output_size: Input height and width.

    Returns:
        3 x 3 matrix in input-pixel units.
    """
    out_h, out_w = output_size
    sx, sy = out_w / width, out_h / height
    k = np.asarray(intrinsics, dtype=np.float64).copy()
    k[0, 0] *= sx
    k[0, 1] *= sx
    k[1, 1] *= sy
    k[0, 2] = (k[0, 2] - left + 0.5) * sx - 0.5
    k[1, 2] = (k[1, 2] - top + 0.5) * sy - 0.5
    return k


def flip_intrinsics(intrinsics: np.ndarray, width: int) -> np.ndarray:
    """Intrinsics after mirroring the image, paired with negating X.

    With u' = width - 1 - u and X' = -X, u' = fx * X' / Z + (width - 1 - cx).

    Args:
        intrinsics: 3 x 3 crop matrix.
        width: Crop width in pixels.

    Returns:
        Mirrored 3 x 3 matrix.
    """
    k = np.asarray(intrinsics, dtype=np.float64).copy()
    k[0, 2] = width - 1 - k[0, 2]
    return k


def rotation_to_axis(intrinsics: np.ndarray, pixel: np.ndarray) -> np.ndarray:
    """Camera rotation that brings the ray through a pixel onto the optical axis.

    Used for PersPose's perspective rotation: after rotating the camera by R
    (points X' = R X), the object's box center is seen straight ahead, so the
    crop is free of the off-center perspective distortion.

    Args:
        intrinsics: 3 x 3 image matrix.
        pixel: (2,) image pixel (pixel-center convention).

    Returns:
        3 x 3 rotation R with R @ ray parallel to (0, 0, 1).
    """
    ray = np.linalg.solve(intrinsics, np.array([pixel[0], pixel[1], 1.0]))
    ray /= np.linalg.norm(ray)
    axis = np.cross(ray, [0.0, 0.0, 1.0])
    sin, cos = np.linalg.norm(axis), ray[2]
    if sin < 1e-12:
        return np.eye(3)
    axis /= sin
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    # Rodrigues: R = I + sin * [a]x + (1 - cos) * [a]x^2.
    return np.eye(3) + sin * skew + (1 - cos) * skew @ skew


def apply_homography(matrix: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Map (N, 2) pixels through a 3 x 3 homography.

    Args:
        matrix: 3 x 3 homography.
        pixels: (N, 2) pixels.

    Returns:
        (N, 2) mapped pixels.
    """
    homogeneous = np.concatenate((pixels, np.ones((len(pixels), 1))), 1) @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def project(points: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Project camera-frame points to pixels.

    Args:
        points: (B, K, 3) points in front of the camera.
        intrinsics: (B, 3, 3) matrices.

    Returns:
        (B, K, 2) pixel coordinates.
    """
    uvw = torch.einsum("bij,bkj->bki", intrinsics, points)
    return uvw[..., :2] / uvw[..., 2:].clamp_min(1e-6)


def solve_translation(
    relative: torch.Tensor,
    pixels: torch.Tensor,
    intrinsics: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Translation t that best projects relative + t onto the 2D points.

    For each point, (u - cx) / fx * (Z + tz) = X + tx is linear in t, so
    the weighted least squares over all points has a closed form.

    Args:
        relative: (B, K, 3) shape around some origin (m).
        pixels: (B, K, 2) observed pixel coordinates.
        intrinsics: (B, 3, 3) matrices.
        weights: Optional (B, K) non-negative point weights.

    Returns:
        (B, 3) translation in meters.
    """
    b, k, _ = relative.shape
    # Normalized image coordinates: ray direction (x/z, y/z) per point.
    homogeneous = torch.cat((pixels, pixels.new_ones(b, k, 1)), -1)
    rays = torch.linalg.solve(intrinsics, rearrange(homogeneous, "b k c -> b c k"))
    rays = rearrange(rays, "b c k -> b k c")[..., :2]
    if weights is None:
        weights = relative.new_ones(b, k)
    # Rows per point and axis: [1, 0, -u] t = u * Z - X (and same for y).
    zeros, ones = relative.new_zeros(b, k), relative.new_ones(b, k)
    rows_x = torch.stack((ones, zeros, -rays[..., 0]), -1)
    rows_y = torch.stack((zeros, ones, -rays[..., 1]), -1)
    design = torch.cat((rows_x, rows_y), 1)  # (B, 2K, 3)
    target = torch.cat(
        (
            rays[..., 0] * relative[..., 2] - relative[..., 0],
            rays[..., 1] * relative[..., 2] - relative[..., 1],
        ),
        1,
    )  # (B, 2K)
    w = torch.cat((weights, weights), 1)[..., None]
    normal = design.transpose(1, 2) @ (w * design)
    rhs = design.transpose(1, 2) @ (w[..., 0] * target)[..., None]
    return torch.linalg.solve(normal, rhs)[..., 0]


def pixel_rays(
    intrinsics: torch.Tensor,
    map_size: tuple[int, int],
    crop_size: tuple[int, int],
) -> torch.Tensor:
    """Unit-depth ray (x/z, y/z) through the center of every map cell.

    Args:
        intrinsics: (B, 3, 3) crop matrices (crop-pixel units).
        map_size: Map height and width; the map tiles the whole crop.
        crop_size: Crop height and width in pixels.

    Returns:
        (B, 2, H, W) rays.
    """
    h, w = map_size
    b = intrinsics.shape[0]
    kwargs = dict(device=intrinsics.device, dtype=intrinsics.dtype)
    # Cell center i of a map with n cells over a crop of s pixels sits at
    # crop pixel (i + 0.5) * s / n - 0.5 (pixel-center convention).
    xs = (torch.arange(w, **kwargs) + 0.5) * crop_size[1] / w - 0.5
    ys = (torch.arange(h, **kwargs) + 0.5) * crop_size[0] / h - 0.5
    ys, xs = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((xs, ys, torch.ones_like(xs)), 0).reshape(3, -1)
    rays = torch.linalg.solve(intrinsics, grid.expand(b, 3, h * w))
    return rearrange(rays[:, :2], "b c (h w) -> b c h w", h=h, w=w)
