"""Gaussian map supervision with local offset targets."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets
from .heatmap import GaussianHeatmapLoss


class OffsetLoss(KeypointCriterion):
    """Supervise offsets only at the ground-truth point's grid cell."""

    def __init__(self, sigma_xy: tuple[float, float]) -> None:
        """Create the map objective.

        Args:
            sigma_xy: Normalized Gaussian widths.
        """
        super().__init__()
        self.spatial = GaussianHeatmapLoss(sigma_xy)

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Evaluate spatial maps and their point-cell displacements.

        Args:
            output: Common predictions and offset fields.
            batch: Point coordinates and eligibility masks.

        Returns:
            Named spatial, offset, and total losses.
        """
        coordinates, valid = point_targets(batch)
        b, k, _, h, w = output["offsets"].shape
        scaled = coordinates * coordinates.new_tensor([w, h])
        cells = scaled.floor().long()
        x, y = cells[..., 0].clamp(0, w - 1), cells[..., 1].clamp(0, h - 1)
        index = y * w + x
        prediction = (
            output["offsets"]
            .flatten(3)
            .gather(-1, index[..., None, None].expand(b, k, 2, 1))
            .squeeze(-1)
        )
        target = scaled - torch.stack((x, y), -1) - 0.5
        offset = masked_mean(
            F.smooth_l1_loss(prediction, target, reduction="none").mean(-1),
            valid,
        )
        spatial = self.spatial(output, batch)["total"]
        return {
            "heatmap": spatial,
            "offset": offset,
            "total": spatial + offset,
        }
