"""Residual likelihood estimation with train-time affine coupling flows."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets


class ResidualFlow(nn.Module):
    """Learn a normalized two-dimensional residual density with RealNVP."""

    def __init__(self, width: int = 32, layers: int = 6) -> None:
        """Create alternating affine coupling transformations.

        Args:
            width: Hidden width of scale and translation networks.
            layers: Number of alternating coupling layers.
        """
        super().__init__()
        self.transforms = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(1, width),
                    nn.Tanh(),
                    nn.Linear(width, width),
                    nn.Tanh(),
                    nn.Linear(width, 2),
                )
                for _ in range(layers)
            ]
        )
        for transform in self.transforms:
            nn.init.zeros_(transform[-1].weight)
            nn.init.zeros_(transform[-1].bias)

    def log_prob(self, residual: torch.Tensor) -> torch.Tensor:
        """Map observed residuals to a standard normal base distribution.

        Args:
            residual: Arbitrary leading dimensions followed by x/y residuals.

        Returns:
            Log density including each affine log determinant.
        """
        value = residual
        determinant = torch.zeros_like(value[..., 0])
        for i, transform in enumerate(self.transforms):
            a, c = i % 2, 1 - i % 2
            scale, shift = transform(value.narrow(-1, a, 1)).unbind(-1)
            scale = scale.tanh()
            moved = (value[..., c] - shift) * (-scale).exp()
            value = torch.stack(
                (value[..., a], moved) if a == 0 else (moved, value[..., a]),
                -1,
            )
            determinant = determinant - scale
        return (
            -0.5 * (value.square() + math.log(2 * math.pi)).sum(-1)
            + determinant
        )


class RLELoss(KeypointCriterion):
    """Learn residual density alongside coordinates and uncertainty scales."""

    def __init__(self) -> None:
        """Create the train-time residual flow."""
        super().__init__()
        self.flow = ResidualFlow()

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Evaluate flow likelihood and the Laplace residual prior term.

        Args:
            output: Coordinates and positive uncertainty scales.
            batch: Normalized labels and eligibility masks.

        Returns:
            Residual likelihood, prior, and total losses.
        """
        coordinates, valid = point_targets(batch)
        scales = output["scales"].float().clamp_min(1e-4)
        residual = (output["coordinates"] - coordinates) / scales
        likelihood = masked_mean(
            scales.log().sum(-1) - self.flow.log_prob(residual), valid
        )
        prior = masked_mean(residual.abs().sum(-1), valid)
        return {
            "likelihood": likelihood,
            "prior": prior,
            "total": likelihood + prior,
        }
