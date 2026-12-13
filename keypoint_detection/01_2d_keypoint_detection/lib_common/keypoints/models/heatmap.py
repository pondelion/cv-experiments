"""Spatial keypoint heads over configurable image features."""

from __future__ import annotations

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .blocks.coordinates import spatial_peak
from .blocks.decoders import FineFeatureDecoder, UNetDecoder, UpsampleDecoder


class HeatmapModel(KeypointModel):
    """Predict arbitrary K spatial maps without object-specific assumptions."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        decoder: str = "unet",
        heatmap_activation: str = "identity",
    ) -> None:
        """Compose a feature extractor, spatial decoder, and point head.

        Args:
            backbone: Common image feature extractor.
            channels: Feature widths in ascending stride order.
            num_keypoints: Number of dataset point labels.
            width: Decoder feature width.
            heatmap_activation: identity for MSE or sigmoid for binary logits.
            decoder: unet for lateral skips or deconv for deepest-stage
                upsampling.
        """
        super().__init__()
        self.heatmap_activation = heatmap_activation
        self.backbone = backbone
        decoder_class = {
            "unet": UNetDecoder,
            "deconv": UpsampleDecoder,
            "plain": FineFeatureDecoder,
        }[decoder]
        self.decoder = decoder_class(channels, width)
        self.head = nn.Conv2d(width, num_keypoints, 1)

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Produce one spatial map per configured point label.

        Args:
            images: Bx3xHxW normalized inputs.
            masks: Unused, retained for the shared prediction interface.

        Returns:
            BxKxHxW heatmaps at the decoder's resolution.
        """
        heatmaps = self.head(self.decoder(self.backbone(images)))
        coordinates, confidence = spatial_peak(
            heatmaps, self.heatmap_activation
        )
        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "heatmaps": heatmaps,
        }
