"""Original CSP/PAN building blocks for the YOLO26-derived pose model."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .decoders import conv_block


class CSPBlock(nn.Module):
    """Split features, accumulate residual transforms, and fuse channels."""

    def __init__(self, source: int, width: int, repeats: int = 2) -> None:
        """Build a compact constant-width CSP block.

        Args:
            source: Input channel count.
            width: Branch and output width, divisible by eight.
            repeats: Number of residual transforms.
        """
        super().__init__()
        self.split = conv_block(source, width * 2, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    conv_block(width, width), conv_block(width, width)
                )
                for _ in range(repeats)
            ]
        )
        self.fuse = conv_block(width * (repeats + 2), width, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Fuse direct and successively transformed features.

        Args:
            features: BxCxHxW spatial features.

        Returns:
            Constant-width fused features.
        """
        branches = list(self.split(features).chunk(2, 1))
        for block in self.blocks:
            branches.append(branches[-1] + block(branches[-1]))
        return self.fuse(torch.cat(branches, 1))


class YoloPyramid(nn.Module):
    """Fuse stride 8/16/32 features with pooling, attention, and PAN paths."""

    def __init__(self, channels: tuple[int, ...], width: int) -> None:
        """Create lateral, top-down, and bottom-up fusion layers.

        Args:
            channels: Fine-to-coarse backbone widths.
            width: Shared neck width.
        """
        super().__init__()
        self.projections = nn.ModuleList(
            [conv_block(c, width, 1) for c in channels[-3:]]
        )
        self.pool_fusion = conv_block(width * 4, width, 1)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.top = nn.ModuleList(
            [CSPBlock(width * 2, width) for _ in range(2)]
        )
        self.bottom = nn.ModuleList(
            [CSPBlock(width * 2, width) for _ in range(2)]
        )

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Fuse features along both pyramid directions.

        Args:
            features: Backbone maps with strides 4/8/16/32.

        Returns:
            Stride 8/16/32 neck features.
        """
        maps = [layer(f) for layer, f in zip(self.projections, features[-3:])]
        pooled = [maps[-1]]
        for _ in range(3):
            pooled.append(F.max_pool2d(pooled[-1], 5, 1, 2))
        coarse = self.pool_fusion(torch.cat(pooled, 1))
        tokens = coarse.flatten(2).transpose(1, 2)
        attended = self.attention(tokens, tokens, tokens, need_weights=False)[
            0
        ]
        coarse = coarse + attended.transpose(1, 2).reshape_as(coarse)
        middle = self.top[0](
            torch.cat(
                (
                    F.interpolate(
                        coarse, size=maps[1].shape[-2:], mode="nearest"
                    ),
                    maps[1],
                ),
                1,
            )
        )
        fine = self.top[1](
            torch.cat(
                (
                    F.interpolate(
                        middle, size=maps[0].shape[-2:], mode="nearest"
                    ),
                    maps[0],
                ),
                1,
            )
        )
        middle = self.bottom[0](
            torch.cat(
                (F.adaptive_avg_pool2d(fine, middle.shape[-2:]), middle), 1
            )
        )
        coarse = self.bottom[1](
            torch.cat(
                (F.adaptive_avg_pool2d(middle, coarse.shape[-2:]), coarse), 1
            )
        )
        return [fine, middle, coarse]
