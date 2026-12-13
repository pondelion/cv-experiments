"""Spatial probability and point-attribute supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets


class ProbabilityMapLoss(KeypointCriterion):
    """Supervise spatial distributions, risk, and point attributes."""

    def __init__(
        self, sigma_xy: tuple[float, float], expected_risk_weight: float = 1.0
    ) -> None:
        """Configure soft spatial targets and dataset-specific tolerance risk.

        Args:
            sigma_xy: Normalized Gaussian target widths.
            expected_risk_weight: Nonnegative expected-error weight.
        """
        super().__init__()
        self.sigma_xy = sigma_xy
        self.expected_risk_weight = expected_risk_weight

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Evaluate location distribution and existence/visibility/quality.

        Args:
            output: Heatmaps, coordinates, and point attribute logits.
            batch: Target points, masks, and BxKx2 error tolerances.

        Returns:
            Distribution, expected risk, attribute losses, and total.
        """
        coordinates, valid = point_targets(batch)
        logits = output["heatmaps"].float()
        h, w = logits.shape[-2:]
        probabilities = output["probabilities"].float()
        # Penalize spatial variation without imposing a Gaussian posterior.
        flat = probabilities.reshape(-1, 1, h, w)
        sobel = logits.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        gradient_x = F.conv2d(flat, sobel[None, None], padding=1)
        gradient_y = F.conv2d(flat, sobel.T[None, None], padding=1)
        variation = (gradient_x.square() + gradient_y.square()).mean((1, 2, 3))
        losses = {
            "smoothness": 0.01
            * masked_mean(variation.reshape_as(valid), valid)
        }
        tolerance = batch["tolerance"].clamp_min(1e-6)
        grid_x = (torch.arange(w, device=logits.device) + 0.5) / w
        grid_y = (torch.arange(h, device=logits.device) + 0.5) / h
        dx = (
            grid_x[None, None, None, :] - coordinates[..., 0, None, None]
        ) / tolerance[..., 0, None, None]
        dy = (
            grid_y[None, None, :, None] - coordinates[..., 1, None, None]
        ) / tolerance[..., 1, None, None]
        similarity = (-0.5 * (dx.square() + dy.square())).exp()
        risk = ((1 - similarity) * probabilities).sum((-2, -1))
        losses["expected_risk"] = self.expected_risk_weight * masked_mean(
            risk, valid
        )
        error = (
            ((output["coordinates"].detach() - coordinates) / tolerance)
            .square()
            .sum(-1)
        )
        quality = (-0.5 * error).exp()
        for name, target_value, eligible in (
            ("presence", batch["inside"].float(), batch["known"]),
            ("visibility", batch["visible"].float(), valid),
            ("quality", quality, valid),
        ):
            values = F.binary_cross_entropy_with_logits(
                output[f"{name}_logits"].float(),
                target_value,
                reduction="none",
            )
            losses[name] = masked_mean(values, eligible)
        return {**losses, "total": sum(losses.values())}
