"""Gated attention unit used by RTMPose's RTMCC head (self-attention form).

RTMPose mixes the K point tokens with one gated attention unit (GAU):

1. Normalize each token by its length (ScaleNorm: x / (|x| / sqrt(C)) * g).
2. One linear layer + SiLU gives a gate ``u`` (2C), a value ``v`` (2C) and a
   shared base ``z`` (S = 128).
3. Query and key are per-channel affine copies of ``z``:
   q = z * gamma_0 + beta_0, k = z * gamma_1 + beta_1.
4. Attention weights are relu(q k^T / sqrt(S))^2 (no softmax).
5. Output = x * res_scale + W_o(u * (weights @ v)).

Configuration of the RTMPose COCO head: no relative position bias, no dropout,
no bias in the linear layers. Parameter names are kept so that checkpoints of
earlier runs load unchanged.

Shapes: B = batch, K = point tokens, C = token width, E = 2C, S = query/key width.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class ScaleNorm(nn.Module):
    """Divide each token by its RMS-like length and multiply by a learned scalar."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        """Create the learned gain.

        Args:
            dim: Token width C.
            eps: Lower bound of the scaled length.
        """
        super().__init__()
        self.scale = dim**-0.5
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize tokens.

        Args:
            x: (..., C) tokens.

        Returns:
            (..., C) tokens with length sqrt(C) times the gain.
        """
        length = torch.linalg.vector_norm(x, dim=-1, keepdim=True) * self.scale
        return self.g * x / torch.clamp(length, min=self.eps)


class Scale(nn.Module):
    """Learned per-channel factor applied to the residual path."""

    def __init__(self, dim: int) -> None:
        """Create the factor, initialized to one.

        Args:
            dim: Token width C.
        """
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale the residual input.

        Args:
            x: (..., C) tokens.

        Returns:
            (..., C) scaled tokens.
        """
        return self.scale * x


class RTMCCBlock(nn.Module):
    """One gated attention unit over point tokens (residual included)."""

    def __init__(self, width: int, attention_width: int = 128) -> None:
        """Create the projections and the query/key affine parameters.

        Args:
            width: Token width C (input and output).
            attention_width: Query/key width S (RTMPose uses 128).
        """
        super().__init__()
        self.e = 2 * width
        self.s = attention_width
        # Creation order fixes how the random initial values are drawn; it is
        # kept identical to earlier runs so the same seed gives the same model.
        self.o = nn.Linear(self.e, width, bias=False)
        # One projection for gate (E), value (E) and the query/key base (S).
        self.uv = nn.Linear(width, 2 * self.e + self.s, bias=False)
        # Row 0 makes the query, row 1 the key: (2, S) each.
        self.gamma = nn.Parameter(torch.rand(2, self.s))
        self.beta = nn.Parameter(torch.rand(2, self.s))
        self.ln = ScaleNorm(width)
        nn.init.xavier_uniform_(self.uv.weight)
        self.res_scale = Scale(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix point tokens.

        Args:
            x: (B, K, C) tokens.

        Returns:
            (B, K, C) updated tokens.
        """
        gate, value, base = nn.functional.silu(self.uv(self.ln(x))).split(
            [self.e, self.e, self.s], dim=-1
        )  # (B, K, E), (B, K, E), (B, K, S)
        query = base * self.gamma[0] + self.beta[0]  # (B, K, S)
        key = base * self.gamma[1] + self.beta[1]  # (B, K, S)
        logits = torch.einsum("bis,bjs->bij", query, key) / math.sqrt(self.s)  # (B, K, K)
        weights = torch.relu(logits) ** 2
        mixed = torch.einsum("bij,bje->bie", weights, value)  # (B, K, E)
        return self.res_scale(x) + self.o(gate * mixed)
