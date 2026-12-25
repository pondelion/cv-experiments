"""Building blocks of the YOLO26 neck (CSP blocks, SPPF, position-sensitive attention).

All convolutions are Conv2d (no bias) + BatchNorm + SiLU with "same" padding.
The blocks follow the YOLO26 "l" configuration used by the official model:

- ``Bottleneck``: two convolutions with an optional residual.
- ``C3k``: two parallel 1x1 branches, one through ``n`` bottlenecks, merged by 1x1.
- ``C3k2``: 1x1 split into two halves; one half goes through ``n`` stages
  (each a ``C3k``, a bottleneck, or a bottleneck + attention); all
  intermediate outputs are concatenated and merged by 1x1.
- ``SPPF``: three chained 5x5 max-poolings, concatenated and merged.
- ``PSABlock`` / ``C2PSA``: multi-head self-attention over all positions (values
  get a 3x3 depthwise "position" term) followed by a 1x1 feed-forward block.

Shapes: B = batch, C = channels, H/W = feature height/width, N = H * W.
"""

from __future__ import annotations

import math

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


class ConvBN(nn.Module):
    """Conv2d without bias + BatchNorm + SiLU (or no activation)."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 1, stride: int = 1, groups: int = 1, act: bool = True):
        """Create the layers.

        Args:
            c_in: Input channels.
            c_out: Output channels.
            kernel: Square kernel size (padding kernel // 2).
            stride: Convolution stride.
            groups: Convolution groups.
            act: Apply SiLU after normalization.
        """
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution, normalization and activation.

        Args:
            x: (B, c_in, H, W).

        Returns:
            (B, c_out, H / stride, W / stride).
        """
        return self.act(self.bn(self.conv(x)))


def depthwise(c_in: int, c_out: int, kernel: int) -> ConvBN:
    """Grouped convolution with gcd(c_in, c_out) groups (depthwise when equal).

    Args:
        c_in: Input channels.
        c_out: Output channels.
        kernel: Kernel size.

    Returns:
        The layer.
    """
    return ConvBN(c_in, c_out, kernel, groups=math.gcd(c_in, c_out))


class Bottleneck(nn.Module):
    """k1 x k1 conv to e * c_out channels, k2 x k2 conv back, residual if shapes match."""

    def __init__(self, c_in: int, c_out: int, kernels: tuple[int, int] = (3, 3), expansion: float = 0.5):
        """Create the two convolutions.

        Args:
            c_in: Input channels.
            c_out: Output channels.
            kernels: Kernel sizes of the two convolutions.
            expansion: Hidden width as a fraction of c_out.
        """
        super().__init__()
        hidden = int(c_out * expansion)
        self.conv1 = ConvBN(c_in, hidden, kernels[0])
        self.conv2 = ConvBN(hidden, c_out, kernels[1])
        self.residual = c_in == c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the two convolutions (plus input).

        Args:
            x: (B, c_in, H, W).

        Returns:
            (B, c_out, H, W).
        """
        y = self.conv2(self.conv1(x))
        return x + y if self.residual else y


class C3k(nn.Module):
    """Two 1x1 branches of c_out / 2 channels; one passes ``n`` 3x3 bottlenecks."""

    def __init__(self, c_in: int, c_out: int, n: int = 2):
        """Create the branches.

        Args:
            c_in: Input channels.
            c_out: Output channels.
            n: Number of bottlenecks.
        """
        super().__init__()
        hidden = c_out // 2
        self.left = ConvBN(c_in, hidden)
        self.right = ConvBN(c_in, hidden)
        self.merge = ConvBN(2 * hidden, c_out)
        self.blocks = nn.Sequential(*(Bottleneck(hidden, hidden, expansion=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge the processed and the bypass branch.

        Args:
            x: (B, c_in, H, W).

        Returns:
            (B, c_out, H, W).
        """
        return self.merge(torch.cat([self.blocks(self.left(x)), self.right(x)], dim=1))


class C3k2(nn.Module):
    """Split into halves, chain ``n`` stages on one half, concatenate everything, merge."""

    def __init__(self, c_in: int, c_out: int, n: int = 1, stage: str = "c3k"):
        """Create the split/merge convolutions and the stages.

        Args:
            c_in: Input channels.
            c_out: Output channels.
            n: Number of stages.
            stage: "c3k" (C3k of 2 bottlenecks), "bottleneck", or "attention"
                (bottleneck followed by position-sensitive attention).
        """
        super().__init__()
        self.c = c_out // 2
        self.split = ConvBN(c_in, 2 * self.c)
        self.merge = ConvBN((2 + n) * self.c, c_out)

        def make() -> nn.Module:
            if stage == "c3k":
                return C3k(self.c, self.c)
            block = Bottleneck(self.c, self.c)
            return nn.Sequential(block, PSABlock(self.c, heads=max(self.c // 64, 1))) if stage == "attention" else block

        self.blocks = nn.ModuleList(make() for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Chain the stages and merge all intermediate maps.

        Args:
            x: (B, c_in, H, W).

        Returns:
            (B, c_out, H, W).
        """
        outputs = list(self.split(x).chunk(2, dim=1))  # 2 x (B, c, H, W)
        for block in self.blocks:
            outputs.append(block(outputs[-1]))
        return self.merge(torch.cat(outputs, dim=1))  # (B, (2 + n) c, H, W) -> (B, c_out, H, W)


class SPPF(nn.Module):
    """Spatial pyramid pooling: 1x1 reduce (no activation), 3 chained max-pools, merge, residual."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 5, pools: int = 3):
        """Create the reduce/merge convolutions.

        Args:
            c_in: Input channels.
            c_out: Output channels.
            kernel: Max-pool window.
            pools: Number of chained poolings.
        """
        super().__init__()
        hidden = c_in // 2
        self.reduce = ConvBN(c_in, hidden, act=False)
        self.merge = ConvBN(hidden * (pools + 1), c_out)
        self.kernel, self.pools = kernel, pools
        self.residual = c_in == c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool repeatedly and merge.

        Args:
            x: (B, c_in, H, W).

        Returns:
            (B, c_out, H, W).
        """
        maps = [self.reduce(x)]
        for _ in range(self.pools):
            maps.append(F.max_pool2d(maps[-1], self.kernel, 1, self.kernel // 2))
        y = self.merge(torch.cat(maps, dim=1))
        return x + y if self.residual else y


class Attention(nn.Module):
    """Multi-head self-attention with a reduced query/key width and a depthwise position term.

    Each head has ``head_dim = C / heads`` value channels and ``key_dim =
    head_dim / 2`` query/key channels; one 1x1 convolution produces all of them.
    """

    def __init__(self, dim: int, heads: int):
        """Create the projections.

        Args:
            dim: Channels C.
            heads: Number of heads.
        """
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.key_dim = self.head_dim // 2
        self.qkv = ConvBN(dim, dim + 2 * self.key_dim * heads, act=False)
        self.out = ConvBN(dim, dim, act=False)
        self.position = ConvBN(dim, dim, 3, groups=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend over all positions.

        Args:
            x: (B, C, H, W).

        Returns:
            (B, C, H, W).
        """
        height, width = x.shape[-2:]
        packed = rearrange(self.qkv(x), "b (n d) h w -> b n (h w) d", n=self.heads)  # (B, heads, N, 2 key + head)
        query, key, value = packed.split([self.key_dim, self.key_dim, self.head_dim], dim=-1)
        attended = F.scaled_dot_product_attention(query, key, value)  # (B, heads, N, head_dim)
        to_map = lambda t: rearrange(t, "b n (h w) d -> b (n d) h w", h=height, w=width)  # -> (B, C, H, W)
        return self.out(to_map(attended) + self.position(to_map(value)))


class PSABlock(nn.Module):
    """Residual attention followed by a residual 1x1 feed-forward block (2x width)."""

    def __init__(self, dim: int, heads: int):
        """Create attention and feed-forward layers.

        Args:
            dim: Channels C.
            heads: Number of attention heads.
        """
        super().__init__()
        self.attention = Attention(dim, heads)
        self.ffn = nn.Sequential(ConvBN(dim, 2 * dim), ConvBN(2 * dim, dim, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention and feed-forward with residuals.

        Args:
            x: (B, C, H, W).

        Returns:
            (B, C, H, W).
        """
        x = x + self.attention(x)
        return x + self.ffn(x)


class C2PSA(nn.Module):
    """Split into halves, pass one half through ``n`` attention blocks, merge."""

    def __init__(self, dim: int, n: int = 1):
        """Create the split/merge convolutions and attention blocks.

        Args:
            dim: Input and output channels.
            n: Number of attention blocks.
        """
        super().__init__()
        self.c = dim // 2
        self.split = ConvBN(dim, 2 * self.c)
        self.merge = ConvBN(2 * self.c, dim)
        self.blocks = nn.Sequential(*(PSABlock(self.c, heads=max(self.c // 64, 1)) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend on one half and merge with the other.

        Args:
            x: (B, C, H, W).

        Returns:
            (B, C, H, W).
        """
        kept, attended = self.split(x).chunk(2, dim=1)
        return self.merge(torch.cat([kept, self.blocks(attended)], dim=1))
