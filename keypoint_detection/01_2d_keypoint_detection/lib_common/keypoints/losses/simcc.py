"""Coordinate-classification supervision for SimCC-style heads."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets
from .targets import axis_targets


class CoordinateClassificationLoss(KeypointCriterion):
    """Use separate x/y Gaussian-target KL divergences."""

    def __init__(self, sigma_xy: tuple[float, float]) -> None:
        """Store normalized widths for both coordinate axes.

        Args:
            sigma_xy: Target standard deviations in normalized x/y coordinates.
        """
        super().__init__()
        self.sigma_xy = sigma_xy

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Compute two masked coordinate-classification losses.

        Args:
            output: x_logits and y_logits from a coordinate classifier.
            batch: Point coordinates and known/inside masks.

        Returns:
            Per-axis KL and total loss.
        """
        coordinates, valid = point_targets(batch)
        losses = {}
        for i, axis in enumerate(("x", "y")):
            logits = output[f"{axis}_logits"].float()
            target = axis_targets(
                coordinates[..., i], logits.shape[-1], self.sigma_xy[i]
            )
            losses[axis] = masked_mean(
                F.kl_div(logits.log_softmax(-1), target, reduction="none").sum(
                    -1
                ),
                valid,
            )
        return {**losses, "total": losses["x"] + losses["y"]}
