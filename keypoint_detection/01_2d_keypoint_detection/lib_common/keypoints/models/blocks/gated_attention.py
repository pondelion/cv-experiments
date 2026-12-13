"""GatedAttentionUnit implementation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class GatedAttentionUnit(nn.Module):
    """Mix point tokens with a small gated-attention block."""

    def __init__(self, dimension: int) -> None:
        """Create projections for token mixing.

        Args:
            dimension: Token width.
        """
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.projection = nn.Linear(dimension, dimension * 4)
        self.output = nn.Linear(dimension, dimension)
        self.dimension = dimension

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mix K point tokens without a fixed skeleton.

        Args:
            tokens: BxKxD point representations.

        Returns:
            Residual gated point representations.
        """
        u, v, q, k = F.silu(self.projection(self.norm(tokens))).chunk(
            4, dim=-1
        )
        attention = F.relu(
            q @ k.transpose(-2, -1) / math.sqrt(self.dimension)
        ).square()
        attention = attention / max(tokens.shape[1], 1)
        return tokens + self.output(u * (attention @ v))
