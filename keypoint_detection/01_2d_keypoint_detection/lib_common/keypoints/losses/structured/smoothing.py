"""Edge-conditioned target densities using local weighted covariance."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF


def make_grid(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build inclusive normalized pixel coordinates for the two image axes.

    Args:
        height: Number of rows.
        width: Number of columns.

    Returns:
        Row and column coordinate grids on the CPU.
    """
    axes = []
    for length in (height, width):
        axis = torch.arange(length).float()
        axis = axis / (length - 1) * 2 - 1
        axes.append(axis)
    return torch.meshgrid(*axes, indexing="ij")


def one_hot_2d(labels: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Mark the nearest image pixel for each normalized target point.

    Args:
        labels: Batch-by-point x/y coordinates in the inclusive [-1,1] range.
        shape: Output image height and width.

    Returns:
        Batch-by-point maps containing a single marked pixel.
    """
    height, width = shape
    batch, points = labels.shape[:2]
    normalized = labels.reshape(-1, 2) / 2 + 0.5
    row = torch.round(normalized[:, 1] * (height - 1)).long()
    column = torch.round(normalized[:, 0] * (width - 1)).long()
    indices = row * width
    indices += column
    marks = torch.zeros(batch * points, height * width, device=labels.device)
    marks.scatter_(dim=-1, index=indices[:, None], value=1)
    return marks.reshape(batch, points, height, width)


def weighted_covariance(
    maps: torch.Tensor, means: torch.Tensor
) -> torch.Tensor:
    """Estimate weighted unbiased spatial covariance around target centers.

    Args:
        maps: Batch-by-point unnormalized spatial weights.
        means: Normalized target x/y coordinates.

    Returns:
        Batch-by-point two-by-two spatial covariance matrices.
    """
    batch, points, height, width = maps.shape
    rows, columns = (axis.to(maps) for axis in make_grid(height, width))
    horizontal = (
        columns.expand(batch, points, -1, -1) - means[..., 0, None, None]
    )
    vertical = rows.expand(batch, points, -1, -1) - means[..., 1, None, None]
    centered = torch.stack([horizontal, vertical], dim=2).reshape(
        batch * points, 2, -1
    )
    weights = maps.reshape(batch * points, 1, -1).expand(-1, 2, -1)
    moment = torch.bmm(weights * centered, centered.transpose(1, 2))
    mass = maps.sum(dim=(2, 3)) + 1e-5
    squared_mass = maps.square().sum(dim=(2, 3)) + 1e-5
    correction = mass - squared_mass / mass
    return moment.reshape(batch, points, 2, 2) / correction[..., None, None]


def label_smooth_mask(
    edges: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Fit local anisotropic densities using target contour evidence.

    Args:
        edges: Per-image target contour response, shaped batch/height/width.
        labels: Batch-by-point normalized x/y target coordinates.

    Returns:
        Unnormalized batch-by-point spatial density maps.
    """
    batch, height, width = edges.shape
    points = labels.shape[1]
    marks = one_hot_2d(labels, (height, width))
    edge_kernel = 2 * int(4 * height / 64) + 1
    contours = TF.gaussian_blur(edges[:, None], edge_kernel)
    contours = TF.adjust_sharpness(contours, int(5 * height / 64))
    contours = contours / contours.amax(dim=(-2, -1), keepdim=True).clamp_min(
        1e-12
    )
    windows = F.conv2d(
        marks.reshape(batch * points, 1, height, width),
        marks.new_ones(1, 1, 7, 7),
        padding="same",
    )
    contours = contours * windows.reshape_as(marks)
    point_kernel = 2 * int(height / 64) + 1
    isotropic = TF.gaussian_blur(marks, point_kernel)
    isotropic = isotropic / isotropic.amax(dim=(-2, -1), keepdim=True)
    weights = 0.01 * contours + isotropic
    weights = weights / weights.amax(dim=(-2, -1), keepdim=True)
    covariance = 0.01 * weighted_covariance(weights, labels)
    # Only singular target neighborhoods need a fallback covariance.
    degenerate = torch.linalg.eigvalsh(covariance)[..., 0] <= 0
    if degenerate.any():
        fallback = torch.eye(2, device=labels.device) * 1e-5
        covariance = torch.where(
            degenerate[..., None, None], fallback, covariance
        )
    rows, columns = (axis.to(labels) for axis in make_grid(height, width))
    positions = torch.stack([columns, rows], dim=-1)[None, None]
    delta = (positions - labels[..., None, None, :])[..., None]
    precision = torch.linalg.inv(covariance)[..., None, None, :, :]
    exponent = -0.5 * (delta.transpose(-2, -1) @ precision @ delta)
    return exponent.exp()[..., 0, 0]
