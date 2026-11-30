"""Multi-head self- and cross-attention using PyTorch SDPA."""

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    """Explicit Q/K/V multi-head attention using PyTorch's SDPA kernel."""

    def __init__(self, dim: int, heads: int, dropout: float):
        """Create independent projections for self- or cross-attention.

        Args:
            dim: Hidden dimension divisible by heads.
            heads: Number of attention heads.
            dropout: Attention dropout during training.
        """
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, dim // heads, dropout
        self.q, self.k, self.v, self.out = [nn.Linear(dim, dim) for _ in range(4)]

    def forward(self, query: torch.Tensor, memory: torch.Tensor, causal: bool = False) -> torch.Tensor:
        """Attend to all image tokens or causally to the text prefix.

        Args:
            query: Query tensor with shape B,T,D.
            memory: Key/value tensor with shape B,S,D.
            causal: Apply a causal mask to self-attention. Text is right-padded.

        Returns:
            Attended features with shape B,T,D.
        """
        batch, length, dim = query.shape
        q = self.q(query).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(memory).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(memory).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        values = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                    dropout_p=self.dropout if self.training else 0.0)
        return self.out(values.transpose(1, 2).contiguous().view(batch, length, dim))
