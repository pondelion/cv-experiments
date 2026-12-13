"""Spatial-aware regression with a learned selector at every grid cell."""

from __future__ import annotations

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .heatmap import HeatmapModel


class SpatialRegressionModel(HeatmapModel):
    """Regress grid-wise candidates and select by learned quality."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
    ) -> None:
        """Create coordinate and selector branches.

        Args:
            backbone: Common image feature extractor.
            channels: Feature widths.
            num_keypoints: Arbitrary point count.
            width: Decoder width.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        self.regressor = nn.Conv2d(width, num_keypoints * 2, 1)

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Regress a candidate at each grid cell and select its best score.

        Args:
            images: Normalized images.
            masks: Unused optional mask.

        Returns:
            Common predictions and dense regression/selection tensors.
        """
        features = self.decoder(self.backbone(images))
        selection = self.head(features)
        b, k, h, w = selection.shape
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=images.device) + 0.5) / h,
            (torch.arange(w, device=images.device) + 0.5) / w,
            indexing="ij",
        )
        prior = torch.stack((xx, yy), 0)
        dense = self.regressor(features).reshape(b, k, 2, h, w) + prior
        confidence, index = selection.sigmoid().flatten(2).max(-1)
        coordinates = (
            dense.flatten(3)
            .gather(-1, index[..., None, None].expand(b, k, 2, 1))
            .squeeze(-1)
        )
        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "dense_coordinates": dense,
            "selection_logits": selection,
        }
