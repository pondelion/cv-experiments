"""SCN-inspired learned spatial context without a fixed object skeleton."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from .blocks.coordinates import spatial_peak
from .heatmap import HeatmapModel


class SpatialContextModel(HeatmapModel):
    """Combine local evidence with learned spatial relationships."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        heatmap_activation: str = "identity",
    ) -> None:
        """Add a spatial-context branch to the shared U-Net head.

        Args:
            backbone: Common feature extractor.
            channels: Backbone stage widths.
            num_keypoints: Arbitrary dataset point count.
            width: Decoder and context hidden width.
            heatmap_activation: identity for MSE or sigmoid for disk logits.
        """
        super().__init__(
            backbone,
            channels,
            num_keypoints,
            width,
            heatmap_activation=heatmap_activation,
        )
        self.context = nn.Sequential(
            nn.Conv2d(num_keypoints, width, 7, padding=3),
            nn.GELU(),
            nn.Conv2d(width, num_keypoints, 7, padding=3),
        )

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Use local maps to learn context that resolves ambiguous responses.

        Args:
            images: Normalized image batch.
            masks: Unused optional mask.

        Returns:
            Spatial logits after local/context probability fusion.
        """
        logits = super().forward(images, masks)["heatmaps"]
        context = self.context(F.avg_pool2d(logits, 2, ceil_mode=True))
        context = F.interpolate(
            context,
            size=logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        # Both branches must agree; this is learned context, not a hard-coded
        # skeleton.
        probabilities = logits.sigmoid() * context.sigmoid()
        heatmaps = (
            torch.logit(probabilities.clamp(1e-6, 1 - 1e-6))
            if self.heatmap_activation == "sigmoid"
            else probabilities
        )
        coordinates, confidence = spatial_peak(
            heatmaps, self.heatmap_activation
        )
        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "heatmaps": heatmaps,
        }
