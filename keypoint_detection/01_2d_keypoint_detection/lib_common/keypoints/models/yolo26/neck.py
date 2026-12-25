"""YOLO26 "l" neck on top of a three-level backbone (strides 8, 16, 32).

Path: the coarsest map goes through SPPF and C2PSA, then a top-down pass
(upsample + concatenate + C3k2) to strides 16 and 8, then a bottom-up pass
(stride-2 convolution + concatenate + C3k2) back to 16 and 32.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .layers import C2PSA, SPPF, C3k2, ConvBN


class Yolo26Neck(nn.Module):
    """Feature pyramid of the YOLO26 pose model."""

    def __init__(self, channels: tuple[int, ...], width: int = 256):
        """Create the neck.

        Args:
            channels: Backbone channels; the last three are strides 8, 16, 32.
            width: Output width of the stride-8 level (others get twice this).
        """
        super().__init__()
        fine, middle, coarse = channels[-3:]
        deep = 2 * width
        self.sppf = SPPF(coarse, deep)
        self.psa = C2PSA(deep, n=2)
        self.top_middle = C3k2(deep + middle, deep, n=2)
        self.top_fine = C3k2(deep + fine, width, n=2)
        self.down_fine = ConvBN(width, width, 3, stride=2)
        self.bottom_middle = C3k2(width + deep, deep, n=2)
        self.down_middle = ConvBN(deep, deep, 3, stride=2)
        self.bottom_coarse = C3k2(2 * deep, deep, n=1, stage="attention")
        self.channels = (width, deep, deep)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Fuse the three backbone levels.

        Args:
            features: Backbone maps; the last three are used.

        Returns:
            Maps at strides 8, 16, 32 with ``self.channels`` channels.
        """
        fine, middle, coarse = features[-3:]
        up = lambda x: F.interpolate(x, scale_factor=2, mode="nearest")
        top = self.psa(self.sppf(coarse))
        merged = self.top_middle(torch.cat([up(top), middle], dim=1))
        low = self.top_fine(torch.cat([up(merged), fine], dim=1))
        mid = self.bottom_middle(torch.cat([self.down_fine(low), merged], dim=1))
        high = self.bottom_coarse(torch.cat([self.down_middle(mid), top], dim=1))
        return [low, mid, high]
