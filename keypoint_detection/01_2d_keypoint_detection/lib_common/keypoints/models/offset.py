"""Spatial classification with local subpixel offset regression."""

from __future__ import annotations

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .heatmap import HeatmapModel


class OffsetKeypointModel(HeatmapModel):
    """Refine each spatial peak with a learned local displacement."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
    ) -> None:
        """Build a map head and a separate displacement head.

        Args:
            backbone: Common feature extractor.
            channels: Feature widths in ascending stride order.
            num_keypoints: Arbitrary number of point labels.
            width: Decoder feature width.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        self.offset_head = nn.Conv2d(width, num_keypoints * 2, 1)
        self.num_keypoints = num_keypoints

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Read a peak and add its local grid displacement.

        Args:
            images: Normalized input batch.
            masks: Unused optional mask.

        Returns:
            Common predictions plus maps and local offset fields.
        """
        features = self.decoder(self.backbone(images))
        heatmaps = self.head(features)
        b, k, h, w = heatmaps.shape
        # The offset loss is ~40x the heatmap MSE; detaching keeps its
        # gradient from overwhelming the shared decoder's map learning.
        offsets = self.offset_head(features.detach()).reshape(b, k, 2, h, w)
        score, index = heatmaps.flatten(2).max(-1)
        selected = (
            offsets.flatten(3)
            .gather(-1, index[..., None, None].expand(-1, -1, 2, 1))
            .squeeze(-1)
        )
        centers = torch.stack((index % w + 0.5, index // w + 0.5), -1)
        return {
            "coordinates": (centers + selected) / centers.new_tensor([w, h]),
            "confidence": score.clamp(0, 1),
            "heatmaps": heatmaps,
            "offsets": offsets,
        }
