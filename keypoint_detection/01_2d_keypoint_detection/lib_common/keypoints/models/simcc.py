"""Public SimCC and RTMCC heads over a configurable timm backbone."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .blocks.rtmcc import RTMCCBlock, ScaleNorm
from .simple_baseline import SimpleBaselineModel


class SimCCModel(KeypointModel):
    """Use public spatial flattening, axis classifiers and optional RTMCC."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        input_size: tuple[int, int],
        width: int = 256,
        split_ratio: float = 2.0,
        mix_tokens: bool = True,
    ) -> None:
        """Construct the public deconvolution SimCC or native-resolution RTMCC.

        Args:
            backbone: Common feature extractor.
            channels: Extractor channel counts.
            num_keypoints: Dataset label count.
            input_size: Input height and width.
            width: SimCC deconvolution width or RTMCC token width.
            split_ratio: Axis bins per input pixel; public default two.
            mix_tokens: Select RTMPose's RTMCC rather than plain SimCC.
        """
        super().__init__()
        self.backbone = backbone
        self.mix_tokens = mix_tokens
        self.split_ratio = split_ratio
        self.input_size = input_size
        height, width_px = input_size
        spatial = math.ceil(height / 32) * math.ceil(width_px / 32)
        if mix_tokens:
            self.final_layer = nn.Conv2d(
                channels[-1], num_keypoints, 7, padding=3
            )
            self.mlp = nn.Sequential(
                ScaleNorm(spatial), nn.Linear(spatial, width, bias=False)
            )
            self.gau = RTMCCBlock(width)
            self.cls_x = nn.Linear(
                width, int(width_px * split_ratio), bias=False
            )
            self.cls_y = nn.Linear(
                width, int(height * split_ratio), bias=False
            )
        else:
            source = SimpleBaselineModel(
                backbone, channels, num_keypoints, width
            )
            self.decoder = source.decoder
            self.final_layer = source.head
            self.cls_x = nn.Linear(spatial * 64, int(width_px * split_ratio))
            self.cls_y = nn.Linear(spatial * 64, int(height * split_ratio))

        # Initialize the head only, as the official heads do; the pretrained
        # backbone weights must stay untouched.
        for name, module in self.named_modules():
            if name.split(".")[0] == "backbone":
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(module.weight, std=0.001)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Classify both axes and adapt public zero-origin bin coordinates.

        Args:
            images: Normalized images of the configured input size.
            masks: Unused optional mask.

        Returns:
            x/y logits plus common coordinates and bounded peak scores.
        """
        feature = self.backbone(images)[-1]
        if self.mix_tokens:
            token = self.gau(self.mlp(self.final_layer(feature).flatten(2)))
        else:
            token = self.final_layer(self.decoder(feature)).flatten(2)
        x, y = self.cls_x(token), self.cls_y(token)
        height, width = self.input_size
        coordinates = torch.stack(
            (
                x.argmax(-1) / self.split_ratio,
                y.argmax(-1) / self.split_ratio,
            ),
            -1,
        )
        coordinates = (coordinates + 0.5) / x.new_tensor([width, height])
        peak = torch.minimum(x.amax(-1), y.amax(-1))
        return {
            "coordinates": coordinates,
            "confidence": peak.clamp(0, 1),
            "x_logits": x,
            "y_logits": y,
        }
