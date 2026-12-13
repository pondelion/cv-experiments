"""Continuous-coordinate model using spatial expectations."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput
from .blocks.coordinates import expectation
from .heatmap import HeatmapModel


class IntegralKeypointModel(HeatmapModel):
    """Read differentiable coordinates from spatial maps."""

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Return maps and differentiable normalized coordinates.

        Args:
            images: Normalized image batch.
            masks: Unused optional mask.

        Returns:
            Heatmaps and BxKx2 continuous x/y coordinates.
        """
        output = super().forward(images, masks)
        output["coordinates"] = expectation(output["heatmaps"])
        return output
