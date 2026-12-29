"""Point warping, descriptor sampling and ground-truth matches from homographies.

Conventions: a keypoint (x, y) has its pixel centres at integers (the pixel
in column x, row y), which is what ``cv2.warpPerspective`` homographies relate.
Shapes: B = batch, N / M = points, D = descriptor size, H x W = map size.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange


def warp_points(points: torch.Tensor, homography: torch.Tensor) -> torch.Tensor:
    """Apply homographies to points.

    Args:
        points: (B, N, 2) pixels.
        homography: (B, 3, 3).

    Returns:
        (B, N, 2) warped pixels.
    """
    ones = torch.ones_like(points[..., :1])
    projected = torch.cat([points, ones], -1) @ homography.transpose(1, 2)  # (B, N, 3)
    return projected[..., :2] / projected[..., 2:].clamp_min(1e-8)


def inside(points: torch.Tensor, size: tuple[int, int], margin: float = 0.0) -> torch.Tensor:
    """Points inside a (W, H) image (pixel centres from 0 to W - 1).

    Args:
        points: (..., 2).

    Returns:
        (...) bool.
    """
    w, h = size
    return ((points[..., 0] >= margin) & (points[..., 0] <= w - 1 - margin)
            & (points[..., 1] >= margin) & (points[..., 1] <= h - 1 - margin))


def to_grid(points: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Pixels -> grid_sample coordinates in [-1, 1] (align_corners=False).

    Args:
        points: (B, N, 2).
        size: (W, H) of the image the pixels refer to.

    Returns:
        (B, N, 2).
    """
    w, h = size
    scale = points.new_tensor([2.0 / w, 2.0 / h])
    return (points + 0.5) * scale - 1.0


def sample_map(feature_map: torch.Tensor, points: torch.Tensor, image_size: tuple[int, int],
               mode: str = "bilinear") -> torch.Tensor:
    """Bilinearly read a (possibly lower-resolution) map at image pixels.

    Args:
        feature_map: (B, C, h, w) covering the whole (W, H) image.
        points: (B, N, 2) image pixels.
        image_size: (W, H).

    Returns:
        (B, N, C).
    """
    grid = rearrange(to_grid(points, image_size), "b n two -> b 1 n two")
    sampled = F.grid_sample(feature_map, grid, mode=mode, align_corners=False)  # (B, C, 1, N)
    return rearrange(sampled, "b c 1 n -> b n c")


def grid_points(size: tuple[int, int], stride: int, device: torch.device) -> torch.Tensor:
    """Centres of the stride x stride cells of a (W, H) image.

    Returns:
        (h * w, 2) pixels, row-major over cells.
    """
    w, h = size
    ys, xs = torch.meshgrid(torch.arange(h // stride, device=device), torch.arange(w // stride, device=device),
                            indexing="ij")
    centres = torch.stack([xs, ys], -1).float() * stride + (stride - 1) / 2
    return rearrange(centres, "h w two -> (h w) two")


def match_by_homography(points0: torch.Tensor, points1: torch.Tensor, homography: torch.Tensor,
                        size1: tuple[int, int], threshold: float) -> torch.Tensor:
    """Ground-truth matches of two point sets: mutual nearest within a pixel threshold.

    Args:
        points0: (N, 2) in view 0.
        points1: (M, 2) in view 1.
        homography: (3, 3) view 0 -> view 1.
        size1: (W, H) of view 1.
        threshold: Largest reprojection distance (px).

    Returns:
        (N,) index into points1, -1 where unmatched.
    """
    warped = warp_points(points0[None], homography[None])[0]
    distance = torch.cdist(warped, points1, compute_mode="donot_use_mm_for_euclid_dist")  # (N, M)
    nearest01 = distance.argmin(1)
    nearest10 = distance.argmin(0)
    mutual = nearest10[nearest01] == torch.arange(len(points0), device=points0.device)
    good = mutual & (distance.gather(1, nearest01[:, None])[:, 0] < threshold) & inside(warped, size1)
    return torch.where(good, nearest01, torch.full_like(nearest01, -1))
