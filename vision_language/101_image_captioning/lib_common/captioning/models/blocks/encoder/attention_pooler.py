"""Learned-query attention pooling for generative and contrastive image features."""

import torch
from torch import nn

from ..attention.multi_head import Attention


class AttentionPooler(nn.Module):
    """Pool any number of visual tokens to a configured number of learned queries."""

    def __init__(self, dim: int, heads: int, queries: int, dropout: float = 0.1):
        """Construct query attention with independent query and memory normalization.

        Args:
            dim: Input and output token width.
            heads: Attention heads.
            queries: Output token count, one for a global image embedding.
            dropout: Attention dropout.

        Raises:
            ValueError: Dimensions or dropout are invalid.
        """
        super().__init__()
        if min(dim, heads, queries) < 1 or dim % heads or not 0 <= dropout < 1:
            raise ValueError("Invalid attention pooling configuration")
        self.queries = nn.Parameter(torch.empty(queries, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.query_norm, self.memory_norm, self.output_norm = [nn.LayerNorm(dim) for _ in range(3)]
        self.attention = Attention(dim, heads, dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Pool visual tokens without receiving caption text.

        Args:
            features: Image feature tokens B,N,D.

        Returns:
            Pooled image tokens B,Q,D.
        """
        queries = self.queries.unsqueeze(0).expand(len(features), -1, -1)
        return self.output_norm(self.attention(self.query_norm(queries), self.memory_norm(features)))
