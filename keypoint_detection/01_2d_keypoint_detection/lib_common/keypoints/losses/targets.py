"""Generate normalized spatial and coordinate targets."""

from __future__ import annotations

import torch


def spatial_targets(
    coordinates: torch.Tensor,
    size: tuple[int, int],
    sigma_xy: tuple[float, float],
    kind: str = "gaussian",
) -> torch.Tensor:
    """Rasterize point targets at pixel centers.

    Args:
        coordinates: BxKx2 normalized x/y coordinates.
        size: Target height and width.
        sigma_xy: Positive normalized target widths in x/y.
        kind: gaussian for MSE or disk for binary-region supervision.

    Returns:
        BxKxHxW target values. Validity is applied separately in the loss.

    Raises:
        ValueError: Widths or target type are invalid.
    """
    if min(sigma_xy) <= 0 or kind not in ("gaussian", "disk"):
        raise ValueError(
            "Expected positive target widths and gaussian/disk kind"
        )
    h, w = size
    x = (
        torch.arange(w, device=coordinates.device, dtype=torch.float32) + 0.5
    ) / w
    y = (
        torch.arange(h, device=coordinates.device, dtype=torch.float32) + 0.5
    ) / h
    dx = (x[None, None, None, :] - coordinates[..., 0, None, None]) / sigma_xy[
        0
    ]
    dy = (y[None, None, :, None] - coordinates[..., 1, None, None]) / sigma_xy[
        1
    ]
    distance = dx.square() + dy.square()
    return (
        (-0.5 * distance).exp()
        if kind == "gaussian"
        else (distance <= 1).float()
    )


def axis_targets(
    coordinates: torch.Tensor, bins: int, sigma: float
) -> torch.Tensor:
    """Build normalized Gaussian class targets for one coordinate axis.

    Args:
        coordinates: BxK normalized coordinates for the selected axis.
        bins: Number of coordinate classes.
        sigma: Positive normalized target width.

    Returns:
        BxKxbins distributions summing to one.
    """
    grid = (
        torch.arange(bins, device=coordinates.device, dtype=torch.float32)
        + 0.5
    ) / bins
    return (-0.5 * ((grid - coordinates[..., None]) / sigma).square()).softmax(
        -1
    )
