"""Margin-augmented structured spatial prediction objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets
from .targets import spatial_targets


class StructuredHeatmapLoss(KeypointCriterion):
    """Train grid scores with smooth-max task loss and Gaussian smoothing."""

    def __init__(self, sigma_xy: tuple[float, float]) -> None:
        """Configure label smoothing.

        Args:
            sigma_xy: Gaussian target widths in normalized coordinates.
        """
        super().__init__()
        self.sigma_xy = sigma_xy

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Evaluate margin-augmented logsumexp minus the target score.

        Args:
            output: Spatial score maps.
            batch: Normalized points and eligibility masks.

        Returns:
            Structured objective and differentiable total.
        """
        coordinates, valid = point_targets(batch)
        logits = output["heatmaps"].float()
        h, w = logits.shape[-2:]
        x = (torch.arange(w, device=logits.device) + 0.5) / w
        y = (torch.arange(h, device=logits.device) + 0.5) / h
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx, yy), -1)
        margin = F.smooth_l1_loss(
            grid[None, None].expand(*coordinates.shape[:2], h, w, 2),
            coordinates[..., None, None, :].expand(-1, -1, h, w, -1),
            reduction="none",
            beta=0.01,
        ).sum(-1)
        target = spatial_targets(coordinates, (h, w), self.sigma_xy)
        target = target / target.sum((-2, -1), keepdim=True).clamp_min(1e-12)
        value = (logits + margin).flatten(2).logsumexp(-1)
        value = value - (target * logits).sum((-2, -1))
        loss = masked_mean(value, valid)
        return {"structured": loss, "total": loss}
