"""Gaussian-map and binary-region supervision for spatial keypoint heads."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets
from .targets import spatial_targets


class GaussianHeatmapLoss(KeypointCriterion):
    """Regress point-specific Gaussian maps with masked mean squared error."""

    def __init__(self, sigma_xy: tuple[float, float]) -> None:
        """Store target widths.

        Args:
            sigma_xy: Normalized Gaussian standard deviations in x/y.
        """
        super().__init__()
        self.sigma_xy = sigma_xy

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Compute eligible-point Gaussian MSE.

        Args:
            output: Predicted spatial heatmaps.
            batch: Normalized points and label masks.

        Returns:
            Heatmap and total loss.
        """
        coordinates, valid = point_targets(batch)
        logits = output["heatmaps"].float()
        target = spatial_targets(coordinates, logits.shape[-2:], self.sigma_xy)
        loss = masked_mean((logits - target).square().mean((-2, -1)), valid)
        return {"heatmap": loss, "total": loss}


class BinaryRegionLoss(KeypointCriterion):
    """Supervise disk-shaped point regions with BCE and Dice losses."""

    def __init__(self, radius_xy: tuple[float, float]) -> None:
        """Store normalized point-region radii.

        Args:
            radius_xy: Disk radii normalized by input width/height.
        """
        super().__init__()
        self.radius_xy = radius_xy

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Compute masked binary-region losses.

        Args:
            output: Per-point spatial logits.
            batch: Normalized coordinates and eligibility masks.

        Returns:
            BCE, Dice, and total loss.
        """
        coordinates, valid = point_targets(batch)
        logits = output["heatmaps"].float()
        target = spatial_targets(
            coordinates, logits.shape[-2:], self.radius_xy, "disk"
        )
        bce = masked_mean(
            F.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            ).mean((-2, -1)),
            valid,
        )
        probabilities = logits.sigmoid()
        intersection = (probabilities * target).sum((-2, -1))
        dice = masked_mean(
            1
            - (2 * intersection + 1e-6)
            / (probabilities.sum((-2, -1)) + target.sum((-2, -1)) + 1e-6),
            valid,
        )
        return {"bce": bce, "dice": dice, "total": bce + dice}
