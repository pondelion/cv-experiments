"""Public SAR deconvolution, selector and location-minus-offset regression."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .simple_baseline import SimpleBaselineModel


class SpatialRegressionModel(SimpleBaselineModel):
    """Keep the public selector, offsets and auxiliary heatmap."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 256,
    ) -> None:
        """Create the public three-stage SAR head.

        Args:
            backbone: Common configurable encoder.
            channels: Encoder feature widths.
            num_keypoints: Point label count.
            width: Public deconvolution width, default 256.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        self.regressor = nn.Conv2d(width, num_keypoints * 2, 1)
        self.auxiliary = nn.Conv2d(width, num_keypoints, 1)
        for layer in (self.head, self.regressor, self.auxiliary):
            nn.init.normal_(layer.weight, std=0.001)
            nn.init.zeros_(layer.bias)
        prior = -math.log((1 - 0.01) / 0.01)
        nn.init.constant_(self.head.bias, prior)
        nn.init.constant_(self.auxiliary.bias, prior)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Select location-minus-offset coordinates using normalized selectors.

        Args:
            images: Common normalized images.
            masks: Unused optional mask.

        Returns:
            Common point predictions and all public training branches.
        """
        features = self.decoder(self.backbone(images)[-1])
        selection = self.head(features)
        batch, labels, height, width = selection.shape
        y, x = torch.meshgrid(
            torch.arange(height, device=images.device) / height,
            torch.arange(width, device=images.device) / width,
            indexing="ij",
        )
        locations = torch.stack((x, y), 0)
        offsets = self.regressor(features).reshape(
            batch, labels, 2, height, width
        )
        dense = locations - offsets
        probability = selection.sigmoid().flatten(2)
        probability = probability / probability.sum(-1, keepdim=True)
        confidence, index = probability.max(-1)
        coordinates = (
            dense.flatten(3)
            .gather(-1, index[..., None, None].expand(batch, labels, 2, 1))
            .squeeze(-1)
        )
        h, w = images.shape[-2:]
        shift = coordinates.new_tensor([0.5 / w, 0.5 / h])
        return {
            "coordinates": coordinates + shift,
            "confidence": confidence,
            "dense_coordinates": dense + shift[None, None, :, None, None],
            "selection_logits": selection,
            "heatmaps": self.auxiliary(features),
        }
