"""Supervised semantic-point adapter using the ALIKED DKD extractor."""

from __future__ import annotations

import torch
from torch import nn

from ..interfaces import KeypointOutput
from ..postprocess.dkd import DifferentiableKeypointDetector
from .heatmap import HeatmapModel


class DKDKeypointModel(HeatmapModel):
    """Apply local differentiable extraction to each labeled point map."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        radius: int = 2,
    ) -> None:
        """Build a shared spatial head and one-point-per-label DKD adapter.

        Args:
            backbone: Configurable common feature extractor.
            channels: Feature widths ordered by increasing stride.
            num_keypoints: Dataset-defined point label count.
            width: Decoder channel width.
            radius: Local refinement radius in output-map pixels.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        self.detector = DifferentiableKeypointDetector(radius, top_k=1)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Refine each label's strongest selected peak with local soft-argmax.

        Args:
            images: Bx3xHxW normalized images.
            masks: Unused optional mask for the common interface.

        Returns:
            Raw heatmaps, BxKx2 coordinates, BxK confidence and dispersity.
        """
        logits = self.head(self.decoder(self.backbone(images)))
        batch, labels, height, width = logits.shape
        points, scores, dispersity = self.detector(
            logits.float().sigmoid().reshape(batch * labels, 1, height, width)
        )
        return {
            "heatmaps": logits,
            "coordinates": torch.stack(points).reshape(batch, labels, 2),
            "confidence": torch.stack(scores).reshape(batch, labels),
            "dispersity": torch.stack(dispersity).reshape(batch, labels),
        }
