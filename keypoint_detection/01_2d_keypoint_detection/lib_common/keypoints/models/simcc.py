"""SimCCModel implementation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .blocks.gated_attention import GatedAttentionUnit


class SimCCModel(KeypointModel):
    """Classify x/y coordinates with gated point-token mixing."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        input_size: tuple[int, int],
        width: int = 128,
        split_ratio: float = 2.0,
        mix_tokens: bool = True,
    ) -> None:
        """Build a SimCC/RTMCC-inspired head on the common backbone.

        Args:
            backbone: Shared feature extractor.
            channels: Backbone widths.
            num_keypoints: Dataset point count.
            input_size: Model input height/width.
            width: Token width.
            mix_tokens: Enable RTMCC-inspired gated token mixing.
            split_ratio: Number of coordinate bins per input pixel.
        """
        super().__init__()
        self.backbone = backbone
        self.point_maps = nn.Conv2d(channels[-1], num_keypoints, 1)
        self.embedding = nn.Linear(8 * 6, width)
        self.mixer = GatedAttentionUnit(width) if mix_tokens else nn.Identity()
        self.x_head = nn.Linear(width, int(round(input_size[1] * split_ratio)))
        self.y_head = nn.Linear(width, int(round(input_size[0] * split_ratio)))

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict coordinate class logits.

        Args:
            images: Bx3xHxW normalized inputs.
            masks: Unused optional mask for the shared model interface.

        Returns:
            Per-point x/y class logits.
        """
        maps = self.point_maps(self.backbone(images)[-1])
        tokens = self.embedding(F.adaptive_avg_pool2d(maps, (8, 6)).flatten(2))
        tokens = self.mixer(tokens)
        x_logits, y_logits = self.x_head(tokens), self.y_head(tokens)
        x_prob = x_logits.float().softmax(-1)
        y_prob = y_logits.float().softmax(-1)
        coordinates = torch.stack(
            (
                (x_prob.argmax(-1) + 0.5) / x_prob.shape[-1],
                (y_prob.argmax(-1) + 0.5) / y_prob.shape[-1],
            ),
            dim=-1,
        )
        confidence = torch.sqrt(x_prob.amax(-1) * y_prob.amax(-1))
        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "x_logits": x_logits,
            "y_logits": y_logits,
        }
