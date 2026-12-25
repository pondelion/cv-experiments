"""Public integral regression Smooth L1 objective without auxiliary MSE."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import point_targets


class IntegralReferenceLoss(KeypointCriterion):
    """Mask coordinates before the public mean Smooth L1 loss."""

    def forward(
        self,
        output: KeypointOutput,
        batch: PointTargets,
    ) -> dict[str, torch.Tensor]:
        """Compute the public coordinate-only integral loss.

        Args:
            output: Differentiable normalized coordinate predictions.
            batch: Ground-truth coordinates and valid-point masks.

        Returns:
            Coordinate loss and identical total.
        """
        target, valid = point_targets(batch)
        weight = valid[..., None]
        loss = F.smooth_l1_loss(
            output["coordinates"] * weight,
            target * weight,
        )
        return {"coordinate": loss, "total": loss}
