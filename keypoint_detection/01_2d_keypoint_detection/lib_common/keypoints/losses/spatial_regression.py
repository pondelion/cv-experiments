"""Unified selector/regressor likelihood for spatial-aware regression."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets


class SpatialRegressionLoss(KeypointCriterion):
    """Maximize confidence-weighted Laplace coordinate quality."""

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Evaluate negative log of the weighted regression-quality sum.

        Args:
            output: Dense coordinate candidates and selector scores.
            batch: Normalized labels and eligibility masks.

        Returns:
            Unified spatial-regression objective and total.
        """
        coordinates, valid = point_targets(batch)
        error = (
            (output["dense_coordinates"] - coordinates[..., None, None])
            .abs()
            .sum(2)
        )
        log_weights = F.logsigmoid(output["selection_logits"].float()).flatten(
            2
        )
        log_weights = log_weights - log_weights.logsumexp(-1, keepdim=True)
        # Normalized coordinates use lambda=10 as an explicit experiment value.
        likelihood = (log_weights - 10 * error.flatten(2)).logsumexp(-1)
        loss = masked_mean(-likelihood, valid)
        return {"spatial_regression": loss, "total": loss}
