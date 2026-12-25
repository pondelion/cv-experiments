"""RLE (P10) objective: flow likelihood of normalized errors + Laplace prior."""

from __future__ import annotations

import math

import torch

from ..interfaces import KeypointOutput, PointTargets
from ..models.blocks.flow import ResidualFlow
from .base import KeypointCriterion
from .common import point_targets


class RLELoss(KeypointCriterion):
    """Combine public flow NLL and logQ with batch normalization."""

    def __init__(self) -> None:
        """Create the train-time residual flow without changing its width."""
        super().__init__()
        self.flow = ResidualFlow()

    def forward(
        self,
        output: KeypointOutput,
        batch: PointTargets,
    ) -> dict[str, torch.Tensor]:
        """Compute the author's per-coordinate RLE objective.

        Args:
            output: Point predictions and sigmoid uncertainty scales.
            batch: Common coordinate labels and masks.

        Returns:
            Flow likelihood, residual logQ, and total losses.
        """
        target, valid = point_targets(batch)
        sigma = output["scales"].float().clamp_min(1e-9)
        error = output["coordinates"].float() - target
        log_phi = self.flow.log_prob(error / sigma)[..., None]
        weight = valid[..., None]
        likelihood = ((sigma.log() - log_phi) * weight).sum() / len(target)
        logq = (sigma * math.sqrt(2 * math.pi)).log() + error.abs() / (
            math.sqrt(2) * sigma + 1e-9
        )
        prior = (logq * weight).sum() / len(target)
        return {
            "likelihood": likelihood,
            "prior": prior,
            "total": likelihood + prior,
        }
