"""Public RLE pooled normalized-linear coordinate and sigmoid-scale heads."""

from __future__ import annotations

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel


class RLEKeypointModel(KeypointModel):
    """Keep RegressFlow's inference logic while replacing its backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
    ) -> None:
        """Create the two public linear heads without a replacement MLP.

        Args:
            backbone: Common feature extractor.
            channels: Extractor feature widths.
            num_keypoints: Configured label count.
            width: Unused common constructor argument.
        """
        super().__init__()
        self.backbone = backbone
        self.num_keypoints = num_keypoints
        self.coordinate_head = nn.Linear(channels[-1], num_keypoints * 2)
        self.scale_head = nn.Linear(channels[-1], num_keypoints * 2)
        nn.init.xavier_uniform_(self.coordinate_head.weight, gain=0.01)
        nn.init.xavier_uniform_(self.scale_head.weight, gain=0.01)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Predict centered coordinates and scale, then adapt their origin.

        Args:
            images: Normalized images.
            masks: Unused optional mask.

        Returns:
            Coordinates, positive scales and mean one-minus-scale score.
        """
        feature = self.backbone(images)[-1].mean((-2, -1))
        coordinate = feature @ self.coordinate_head.weight.T
        # A zero feature norm is guarded only to keep invalid numerical input
        # from turning an entire comparison run into NaNs.
        coordinate = coordinate / feature.norm(dim=1, keepdim=True).clamp_min(
            1e-9
        )
        coordinate = coordinate + self.coordinate_head.bias
        coordinate = coordinate.reshape(len(images), self.num_keypoints, 2)
        scale = self.scale_head(feature).reshape_as(coordinate).sigmoid()
        height, width = images.shape[-2:]
        coordinate = coordinate + coordinate.new_tensor(
            [
                0.5 + 0.5 / width,
                0.5 + 0.5 / height,
            ]
        )
        return {
            "coordinates": coordinate,
            "scales": scale,
            "confidence": (1 - scale).mean(-1),
        }
