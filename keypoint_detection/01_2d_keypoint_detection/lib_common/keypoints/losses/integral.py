"""Continuous-coordinate supervision composed with a spatial objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets


class IntegralCoordinateLoss(KeypointCriterion):
    """Add a normalized-coordinate loss to a reusable heatmap criterion."""

    def __init__(
        self, spatial_loss: nn.Module, coordinate_weight: float = 1.0
    ) -> None:
        """Store independent spatial and coordinate objectives.

        Args:
            spatial_loss: Gaussian-map or binary-region loss module.
            coordinate_weight: Coordinate auxiliary loss weight.
        """
        super().__init__()
        self.spatial_loss = spatial_loss
        self.coordinate_weight = coordinate_weight

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Compute spatial supervision and differentiable-coordinate error.

        Args:
            output: Heatmaps and expected normalized coordinates.
            batch: Target coordinates and label eligibility.

        Returns:
            Independent spatial/coordinate losses and their total.
        """
        losses = self.spatial_loss(output, batch)
        coordinates, valid = point_targets(batch)
        losses["coordinate"] = self.coordinate_weight * masked_mean(
            F.smooth_l1_loss(
                output["coordinates"], coordinates, reduction="none"
            ).mean(-1),
            valid,
        )
        losses["total"] = losses["total"] + losses["coordinate"]
        return losses
