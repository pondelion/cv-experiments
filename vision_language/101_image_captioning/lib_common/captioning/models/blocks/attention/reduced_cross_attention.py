"""Reduced-width visual cross-attention with the standard GPT-2 block interface."""

import torch
from torch import nn
from torch.nn import functional as F


class ReducedCrossAttention(nn.Module):
    """Project queries, keys and values to fewer channels per attention head."""

    def __init__(self, hidden_dim: int, visual_dim: int, heads: int,
                 reduction: int = 4, dropout: float = 0.1):
        """Build independent trainable projections around a frozen language model.

        Args:
            hidden_dim: GPT-2 hidden width.
            visual_dim: CLIP visual token width.
            heads: GPT-2 attention head count.
            reduction: Factor reducing each head's channels.
            dropout: Attention/output dropout probability.

        Raises:
            ValueError: Head dimensions or dropout are invalid.
        """
        super().__init__()
        if (min(hidden_dim, visual_dim, heads, reduction) < 1
                or hidden_dim % (heads * reduction) or not 0 <= dropout < 1):
            raise ValueError("Cross-attention width must divide heads and reduction")
        self.heads, self.head_dim = heads, hidden_dim // (heads * reduction)
        width = self.heads * self.head_dim
        self.query = nn.Linear(hidden_dim, width)
        self.key = nn.Linear(visual_dim, width)
        self.value = nn.Linear(visual_dim, width)
        self.output = nn.Linear(width, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, past_key_values=None, attention_mask=None,
                encoder_hidden_states=None, encoder_attention_mask=None, **kwargs):
        """Attend to the image without modifying the LM's self-attention cache.

        Args:
            hidden_states: Language queries B,T,H.
            past_key_values: Native LM cache, intentionally not written by this block.
            attention_mask: Native text mask, unused for image-only keys.
            encoder_hidden_states: CLIP image tokens B,N,C.
            encoder_attention_mask: Optional native image attention mask.
            kwargs: Additional standard GPT-2 attention arguments.

        Returns:
            Updated language features and an unused attention-weight placeholder.

        Raises:
            ValueError: Visual context is missing.
        """
        if encoder_hidden_states is None:
            raise ValueError("Visual cross-attention requires image features")
        batch, length = hidden_states.shape[:2]
        q = self.query(hidden_states).reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(encoder_hidden_states).reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(encoder_hidden_states).reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=encoder_attention_mask,
                         dropout_p=self.dropout.p if self.training else 0.0)
        result = result.transpose(1, 2).reshape(batch, length, self.heads * self.head_dim)
        return self.dropout(self.output(result)), None
