"""Direct coordinate-regression objectives."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets


class LaplaceCoordinateLoss(KeypointCriterion):
    """Learn coordinate means and scales using a Laplace likelihood."""

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Compute a masked heteroscedastic coordinate likelihood.

        Args:
            output: Normalized coordinates and positive scales.
            batch: Target coordinates and label eligibility.

        Returns:
            Coordinate negative log-likelihood and total loss.
        """
        coordinates, valid = point_targets(batch)
        difference = (output["coordinates"] - coordinates).abs()
        scale = output["scales"]
        loss = masked_mean(
            (difference / scale + torch.log(2 * scale)).mean(-1), valid
        )
        return {"laplace": loss, "total": loss}
