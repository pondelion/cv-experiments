"""U-Net decoder using timm encoder features and shared point outputs."""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .blocks.coordinates import spatial_peak


class DoubleConv(nn.Module):
    """Apply two spatial convolution, normalization and activation stages."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int | None = None,
    ) -> None:
        """Construct two spatial convolutions.

        Args:
            in_channels: Input width.
            out_channels: Output width.
            mid_channels: Intermediate width, defaulting to output width.
        """
        super().__init__()
        widths = (in_channels, mid_channels or out_channels, out_channels)
        layers: list[nn.Module] = []
        for source, destination in pairwise(widths):
            layers.extend(
                (
                    nn.Conv2d(source, destination, 3, padding=1, bias=False),
                    nn.BatchNorm2d(destination),
                    nn.ReLU(inplace=True),
                )
            )
        # Retain parameter names so existing experiment weights still load.
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply both convolutions.

        Args:
            x: Spatial features.

        Returns:
            Transformed spatial features.
        """
        return self.double_conv(x)


class Up(nn.Module):
    """Keep bilinear align-corners upsampling, symmetric padding and concat."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build a bilinear upsampling stage with an encoder skip.

        Args:
            in_channels: Width after concatenating the skip.
            out_channels: Output width.
        """
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Align the upsampled tensor and concatenate the encoder skip.

        Args:
            x: Coarser decoder features.
            skip: Next encoder feature.

        Returns:
            Features after skip fusion and two convolutions.
        """
        expanded = F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=True
        )
        padding = []
        for target, current in zip(
            reversed(skip.shape[-2:]), reversed(expanded.shape[-2:])
        ):
            difference = target - current
            padding.extend((difference // 2, difference - difference // 2))
        aligned = F.pad(expanded, padding)
        fused = torch.cat((skip, aligned), dim=1)
        return self.conv(fused)


class ReferenceUNetModel(KeypointModel):
    """Fuse the timm feature pyramid into dataset-defined point maps."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 64,
        target: str = "gaussian",
    ) -> None:
        """Project encoder widths and build successive skip-fusion stages.

        Args:
            backbone: Common timm extractor requesting five stages.
            channels: Encoder feature widths; smaller injected test pyramids
                use the corresponding number of decoder levels.
            num_keypoints: Dataset-defined map count.
            width: Decoder base width, default 64.
            target: Gaussian maps or binary region logits.
        """
        super().__init__()
        self.backbone = backbone
        self.target = target
        wanted = [
            width * 2 ** min(i, len(channels) - 2)
            for i in range(len(channels))
        ]
        self.projections = nn.ModuleList(
            nn.Identity() if source == dest else nn.Conv2d(source, dest, 1)
            for source, dest in zip(channels, wanted)
        )
        stages = []
        current = wanted[-1]
        for i in reversed(range(len(wanted) - 1)):
            out = wanted[i - 1] if i > 0 else width
            stages.append(Up(current + wanted[i], out))
            current = out
        self.up = nn.ModuleList(stages)
        self.head = nn.Conv2d(width, num_keypoints, 1)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Fuse encoder skips and extract point coordinates from output maps.

        Args:
            images: Common normalized images.
            masks: Unused optional mask.

        Returns:
            Heatmaps and common point coordinates/scores.
        """
        features = [
            layer(value)
            for layer, value in zip(self.projections, self.backbone(images))
        ]
        x = features[-1]
        for block, skip in zip(self.up, reversed(features[:-1])):
            x = block(x, skip)
        maps = self.head(x)
        coordinates, confidence = spatial_peak(
            maps, "sigmoid" if self.target == "disk" else "identity"
        )
        return {
            "heatmaps": maps,
            "coordinates": coordinates,
            "confidence": confidence,
        }
