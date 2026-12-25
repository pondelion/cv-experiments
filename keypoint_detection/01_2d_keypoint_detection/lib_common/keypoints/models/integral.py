"""Public integral head using a SimpleBaseline map decoder."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput
from .simple_baseline import SimpleBaselineModel


class IntegralKeypointModel(SimpleBaselineModel):
    """Integrate softmax maps on the upstream zero-origin grid."""

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Return maps and differentiable input-pixel-normalized coordinates.

        Args:
            images: Normalized input images.
            masks: Unused optional mask.

        Returns:
            Expected coordinates, normalized distributions and unit scores.
        """
        maps = self.head(self.decoder(self.backbone(images)[-1]))
        height, width = maps.shape[-2:]
        probability = maps.float().flatten(2).softmax(-1).reshape_as(maps)
        x = torch.arange(width, device=maps.device) / width
        y = torch.arange(height, device=maps.device) / height
        position = torch.stack(
            (
                (probability.sum(-2) * x).sum(-1),
                (probability.sum(-1) * y).sum(-1),
            ),
            -1,
        )
        h, w = images.shape[-2:]
        position = position + position.new_tensor([0.5 / w, 0.5 / h])
        return {
            "heatmaps": maps,
            "probabilities": probability,
            "coordinates": position,
            "confidence": torch.ones_like(position[..., 0]),
        }
