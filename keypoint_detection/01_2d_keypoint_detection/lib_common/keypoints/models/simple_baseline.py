"""MMPose SimpleBaseline deconvolution head over injected timm features."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..interfaces import KeypointOutput
from ..postprocess.msra import (
    get_heatmap_maximum,
    refine_keypoints,
    refine_keypoints_dark,
)
from .base import KeypointModel


class SimpleBaselineModel(KeypointModel):
    """Use the public ConvTranspose-BN-ReLU head and MSRA decoder."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 256,
        unbiased: bool = False,
    ) -> None:
        """Build the three-stage public heatmap head.

        Args:
            backbone: Configurable feature extractor replacing the encoder.
            channels: Extractor feature widths, fine to coarse.
            num_keypoints: Dataset-specific label count.
            width: Width of each deconvolution stage; public default is 256.
            unbiased: Use DARK unbiased target and decode rather than MSRA.
        """
        super().__init__()
        self.backbone = backbone
        self.unbiased = unbiased
        stages = []
        source = channels[-1]
        for _ in range(3):
            stages.extend(
                (
                    nn.ConvTranspose2d(source, width, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                )
            )
            source = width
        self.decoder = nn.Sequential(*stages)
        self.head = nn.Conv2d(width, num_keypoints, 1)
        for layer in (self.decoder, self.head):
            for module in layer.modules():
                if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.normal_(module.weight, std=0.001)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.BatchNorm2d):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Predict maps and restore MSRA coordinates to the common convention.

        Args:
            images: Bx3xHxW inputs.
            masks: Unused optional mask.

        Returns:
            Heatmaps, normalized pixel-center coordinates and raw peak scores.
        """
        maps = self.head(self.decoder(self.backbone(images)[-1]))
        return self.decode_maps(maps, images.shape[-2:])

    def decode_maps(
        self,
        maps: torch.Tensor,
        input_size: tuple[int, int],
    ) -> KeypointOutput:
        """Decode MSRA/DARK maps in the public zero-origin convention.

        Args:
            maps: BxKxHxW predicted maps.
            input_size: Original network input height and width.

        Returns:
            Common output; discrete decoding does not carry coordinate grads.
        """
        height, width = maps.shape[-2:]
        positions, scores = [], []
        for heatmap in maps.detach().float().cpu().numpy():
            points, confidence = get_heatmap_maximum(heatmap)
            if self.unbiased:
                points = refine_keypoints_dark(
                    points[None], heatmap.copy(), 11
                )
            else:
                points = refine_keypoints(points[None], heatmap)
            positions.append(points[0] / np.array([width, height]))
            scores.append(confidence)
        normalized = maps.new_tensor(np.stack(positions)).float()
        # Public coordinates denote x/input_width, whereas the common I/F
        # represents input pixel centers as (x + 0.5)/input_width.
        h, w = input_size
        normalized = normalized + normalized.new_tensor([0.5 / w, 0.5 / h])
        return {
            "heatmaps": maps,
            "coordinates": normalized,
            "confidence": maps.new_tensor(np.stack(scores))
            .float()
            .clamp(0, 1),
        }
