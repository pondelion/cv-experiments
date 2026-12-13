"""DSNT loss port aligned with anibali/dsntnn's public basic example."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets


class DSNTLoss(KeypointCriterion):
    """Use [-1, 1] Euclidean error and JS Gaussian regularization."""

    def __init__(self, sigma_pixels: float = 1.0) -> None:
        """Configure Gaussian width in output-grid pixels, as in dsntnn.

        Args:
            sigma_pixels: Gaussian standard deviation in output-grid pixels.
        """
        super().__init__()
        self.sigma_pixels = sigma_pixels

    def forward(
        self,
        output: KeypointOutput,
        batch: PointTargets,
    ) -> dict[str, torch.Tensor]:
        """Match author's euclidean_losses + js_reg_losses + average_loss.

        Args:
            output: Common coordinates and unnormalized spatial logits.
            batch: Available normalized coordinates and eligibility masks.

        Returns:
            Euclidean, JS, and total losses in the author's units.
        """
        coordinates, valid = point_targets(batch)
        logits = output["heatmaps"]
        h, w = logits.shape[-2:]
        probability = logits.flatten(2).softmax(-1).reshape_as(logits)
        # The I/F uses [0, 1]; the author computes coordinate error in [-1, 1].
        target_coordinates = coordinates * 2 - 1
        x = (
            torch.arange(w, dtype=logits.dtype, device=logits.device) * (2 / w)
            - (w - 1) / w
        )
        y = (
            torch.arange(h, dtype=logits.dtype, device=logits.device) * (2 / h)
            - (h - 1) / h
        )
        gx = (
            -0.5
            * (
                (x - target_coordinates[..., 0, None])
                / (2 * self.sigma_pixels / w)
            ).square()
        ).exp()
        gy = (
            -0.5
            * (
                (y - target_coordinates[..., 1, None])
                / (2 * self.sigma_pixels / h)
            ).square()
        ).exp()
        target = gy[..., :, None] * gx[..., None, :]
        target = target / (target.sum((-2, -1), keepdim=True) + 1e-24)
        mixture = (probability + target) / 2
        js = 0.5 * (
            probability
            * ((probability + 1e-24).log() - (mixture + 1e-24).log())
            + target * ((target + 1e-24).log() - (mixture + 1e-24).log())
        ).sum((-2, -1))
        distance = torch.linalg.vector_norm(
            (output["coordinates"] - coordinates) * 2, dim=-1
        )
        location = masked_mean(distance, valid)
        regularization = masked_mean(js, valid)
        return {
            "coordinate": location,
            "js": regularization,
            "total": masked_mean(distance + js, valid),
        }
