"""CoordinateRegressionModel implementation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel


class CoordinateRegressionModel(KeypointModel):
    """Directly predict normalized coordinates and positive Laplace scales."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
    ) -> None:
        """Create a spatially aware, pooled regression head.

        Args:
            backbone: Shared feature extractor.
            channels: Backbone feature widths.
            num_keypoints: Dataset point count.
            width: Hidden feature width.
        """
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Conv2d(channels[-1], width, 1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 4 * 3, width),
            nn.GELU(),
            nn.Linear(width, num_keypoints * 4),
        )
        self.num_keypoints = num_keypoints

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict point means and scales.

        Args:
            images: Bx3xHxW normalized inputs.
            masks: Unused optional mask for the shared model interface.

        Returns:
            Normalized coordinates and positive coordinate uncertainty scales.
        """
        features = self.projection(self.backbone(images)[-1])
        values = self.head(F.adaptive_avg_pool2d(features, (4, 3)))
        values = values.reshape(images.shape[0], self.num_keypoints, 4)
        scales = F.softplus(values[..., 2:]) + 1e-4
        return {
            "coordinates": values[..., :2].sigmoid(),
            "confidence": torch.exp(-scales.mean(-1)),
            "scales": scales,
        }
