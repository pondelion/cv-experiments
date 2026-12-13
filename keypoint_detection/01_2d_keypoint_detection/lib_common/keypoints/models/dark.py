"""DARK-style blur and log-heatmap Taylor coordinate refinement."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput
from .heatmap import HeatmapModel


def dark_coordinates(heatmaps: torch.Tensor) -> torch.Tensor:
    """Refine interior peaks with the local log-density Hessian.

    Args:
        heatmaps: BxKxHxW predicted nonnegative heatmap scores.

    Returns:
        Normalized subpixel coordinates; border/singular peaks stay unchanged.
    """
    b, k, h, w = heatmaps.shape
    values = heatmaps.float().clamp_min(1e-10)
    axis = torch.arange(-2, 3, device=values.device).float()
    kernel = (-axis.square() / 2).exp()
    kernel = kernel[:, None] * kernel[None, :]
    kernel = (kernel / kernel.sum()).expand(k, 1, 5, 5)
    smooth = F.conv2d(values, kernel, padding=2, groups=k).clamp_min(1e-10)
    logmap = smooth.log().reshape(b * k, h, w)
    index = values.flatten(2).argmax(-1).flatten()
    x, y = index % w, index // w
    row = torch.arange(b * k, device=values.device)
    xc, yc = x.clamp(1, w - 2), y.clamp(1, h - 2)
    center = logmap[row, yc, xc]
    dx = (logmap[row, yc, xc + 1] - logmap[row, yc, xc - 1]) / 2
    dy = (logmap[row, yc + 1, xc] - logmap[row, yc - 1, xc]) / 2
    dxx = logmap[row, yc, xc + 1] + logmap[row, yc, xc - 1] - 2 * center
    dyy = logmap[row, yc + 1, xc] + logmap[row, yc - 1, xc] - 2 * center
    dxy = (
        logmap[row, yc + 1, xc + 1]
        - logmap[row, yc + 1, xc - 1]
        - logmap[row, yc - 1, xc + 1]
        + logmap[row, yc - 1, xc - 1]
    ) / 4
    determinant = dxx * dyy - dxy.square()
    valid = (x == xc) & (y == yc) & (determinant > 1e-8) & (dxx < 0)
    safe = torch.where(valid, determinant, torch.ones_like(determinant))
    shift = torch.stack(
        (-(dyy * dx - dxy * dy) / safe, -(-dxy * dx + dxx * dy) / safe), -1
    )
    shift = torch.where(valid[:, None], shift.clamp(-1, 1), 0)
    centers = torch.stack((x + 0.5, y + 0.5), -1)
    return ((centers + shift) / values.new_tensor([w, h])).reshape(b, k, 2)


class DarkKeypointModel(HeatmapModel):
    """Apply distribution-aware subpixel decode to a Gaussian map head."""

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict maps and refine their peaks.

        Args:
            images: Normalized images.
            masks: Unused optional mask.

        Returns:
            Common predictions with Taylor-refined coordinates.
        """
        output = super().forward(images, masks)
        output["coordinates"] = dark_coordinates(output["heatmaps"])
        return output
