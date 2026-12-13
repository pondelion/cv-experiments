"""DSNT head matching the author's public coordinate-network example."""

from __future__ import annotations

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel


class DSNTKeypointModel(KeypointModel):
    """Replace only the example FCN with the configured timm backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
    ) -> None:
        """Use the author's bias-free 1x1 projection without an extra decoder.

        Args:
            backbone: Replacement for the example's arbitrary FCN.
            channels: Backbone feature widths.
            num_keypoints: Number of locations to regress.
            width: Unused shared factory argument; no hidden layer is added.
        """
        super().__init__()
        self.backbone = backbone
        self.head = nn.Conv2d(channels[-1], num_keypoints, 1, bias=False)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Apply flat softmax and DSNT in the shared coordinate convention.

        Args:
            images: Normalized input images.
            masks: Unused shared interface argument.

        Returns:
            The author's normalized heatmaps and affinely mapped coordinates.
        """
        logits = self.head(self.backbone(images)[-1])
        probability = logits.flatten(2).softmax(-1).reshape_as(logits)
        h, w = logits.shape[-2:]
        x = (
            torch.arange(w, device=logits.device, dtype=logits.dtype) * (2 / w)
            - (w - 1) / w
        )
        y = (
            torch.arange(h, device=logits.device, dtype=logits.dtype) * (2 / h)
            - (h - 1) / h
        )
        coordinates = torch.stack(
            (
                (probability.sum(-2) * x).sum(-1),
                (probability.sum(-1) * y).sum(-1),
            ),
            -1,
        )
        return {
            "coordinates": (coordinates + 1) / 2,
            "confidence": probability.flatten(2).amax(-1),
            "heatmaps": logits,
            "probabilities": probability,
        }
