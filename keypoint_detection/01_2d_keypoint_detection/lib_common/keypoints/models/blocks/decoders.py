"""Small reusable spatial decoder blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def conv_block(
    in_channels: int, out_channels: int, kernel: int = 3
) -> nn.Sequential:
    """Build a convolution with group normalization and GELU.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels, divisible by eight.
        kernel: Odd convolution kernel size.

    Returns:
        Spatial feature block independent of batch-size statistics.
    """
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel, padding=kernel // 2, bias=False
        ),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class UpsampleDecoder(nn.Module):
    """Decode stride-four features with transposed convolutions."""

    def __init__(self, channels: tuple[int, ...], width: int) -> None:
        """Build a SimpleBaseline-style spatial decoder.

        Args:
            channels: Backbone stage widths.
            width: Decoder width.
        """
        super().__init__()
        layers: list[nn.Module] = []
        source = channels[-1]
        for _ in range(3):
            layers += [
                nn.ConvTranspose2d(
                    source, width, 4, stride=2, padding=1, bias=False
                ),
                nn.GroupNorm(8, width),
                nn.GELU(),
            ]
            source = width
        self.layers = nn.Sequential(*layers)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Decode the deepest stage and align odd input dimensions.

        Args:
            features: Backbone features ordered from fine to coarse.

        Returns:
            Spatial features at the first stage's resolution.
        """
        return F.interpolate(
            self.layers(features[-1]),
            size=features[0].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )


class UNetDecoder(nn.Module):
    """Fuse pyramid stages with lateral skips and bilinear upsampling."""

    def __init__(self, channels: tuple[int, ...], width: int) -> None:
        """Build a constant-width U-Net-style decoder.

        Args:
            channels: Backbone stage widths.
            width: Decoder width.
        """
        super().__init__()
        self.lateral = nn.ModuleList(
            [conv_block(c, width, 1) for c in channels]
        )
        self.fusion = nn.ModuleList(
            [conv_block(width * 2, width) for _ in channels[:-1]]
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Fuse features from coarse to fine.

        Args:
            features: Four feature maps in ascending stride order.

        Returns:
            Stride-four spatial features.
        """
        maps = [layer(f) for layer, f in zip(self.lateral, features)]
        x = maps[-1]
        for block, skip in zip(self.fusion, reversed(maps[:-1])):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = block(torch.cat((x, skip), dim=1))
        return x


class FineFeatureDecoder(nn.Module):
    """Project the finest feature as a simple original baseline."""

    def __init__(self, channels: tuple[int, ...], width: int) -> None:
        """Build a local feature projection.

        Args:
            channels: Pyramid stage widths.
            width: Output feature width.
        """
        super().__init__()
        self.projection = conv_block(channels[0], width)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Project the first stage without multiscale fusion.

        Args:
            features: Fine-to-coarse feature pyramid.

        Returns:
            Projected finest-resolution feature map.
        """
        return self.projection(features[0])
