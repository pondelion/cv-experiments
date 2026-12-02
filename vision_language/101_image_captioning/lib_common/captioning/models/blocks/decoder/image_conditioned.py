"""Shared small bidirectional image/text backbone for continuous and masked denoising."""

import torch
from torch import nn

from .transformer import DecoderConfig


class ImageConditionedDenoiser(nn.Module):
    """Own shared token geometry, global image prefix and bidirectional Transformer blocks."""

    def __init__(self, config: DecoderConfig, pad_token_id: int = 0,
                 bos_token_id: int = 1, eos_token_id: int = 2):
        """Build image-conditioned blocks independently of the corruption process.

        Args:
            config: Vocabulary, hidden dimensions, depth and fixed caption limit.
            pad_token_id: Learned PAD ID, supervised as a fixed-length response token.
            bos_token_id: Known caption start ID.
            eos_token_id: Predicted caption termination ID.

        Raises:
            ValueError: Dimensions or special tokens are invalid.
        """
        super().__init__()
        if (config.dim < 1 or config.heads < 1 or config.dim % config.heads
                or config.layers < 1 or config.max_length < 3 or config.vocabulary_size < 5
                or config.visual_dim < 1 or config.ff_mult < 1 or not 0 <= config.dropout < 1):
            raise ValueError("Invalid image-conditioned denoiser configuration")
        ids = (pad_token_id, bos_token_id, eos_token_id)
        if len(set(ids)) != 3 or any(not 0 <= value < config.vocabulary_size for value in ids):
            raise ValueError("PAD/BOS/EOS must be distinct valid vocabulary IDs")
        self.config = config
        self.pad_token_id, self.bos_token_id, self.eos_token_id = ids
        self.embedding = nn.Embedding(config.vocabulary_size, config.dim)
        self.position = nn.Embedding(config.max_length + 1, config.dim)
        self.modality = nn.Embedding(2, config.dim)
        self.visual = nn.Sequential(nn.LayerNorm(config.visual_dim), nn.Linear(config.visual_dim, config.dim),
                                     nn.Tanh(), nn.Linear(config.dim, config.dim))
        self.input_norm = nn.LayerNorm(config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            config.dim, config.heads, config.dim * config.ff_mult, config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        ) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocabulary_size)
        self.head.weight = self.embedding.weight
        nn.init.normal_(self.embedding.weight, std=0.02)

    def image_condition(self, features: torch.Tensor) -> torch.Tensor:
        """Project mean patch features once for a fixed global image prefix.

        Args:
            features: Image encoder patch tokens B,N,V.

        Returns:
            Image prefix B,1,D, without any text corruption.
        """
        return self.visual(features.mean(dim=1, keepdim=True))

    def encode_latents(self, text: torch.Tensor, condition: torch.Tensor,
                       prefix_read_only: bool = False) -> torch.Tensor:
        """Fuse text embeddings with image context using no oracle text-length mask.

        Args:
            text: Noisy continuous embeddings or discrete-token embeddings B,L,D.
            condition: Uncorrupted global image prefix B,1,D.
            prefix_read_only: Prevent image queries from attending to answer keys.

        Returns:
            Normalized text hidden states B,L,D after bidirectional attention.
        """
        image = condition + self.modality.weight[0]
        text = text + self.modality.weight[1]
        positions = torch.arange(text.shape[1] + 1, device=text.device)
        hidden = self.dropout(self.input_norm(torch.cat((image, text), dim=1)
                                              + self.position(positions)[None]))
        mask = None
        if prefix_read_only:
            mask = torch.zeros(hidden.shape[1], hidden.shape[1], device=text.device, dtype=torch.bool)
            mask[0, 1:] = True
        for block in self.blocks:
            hidden = block(hidden, src_mask=mask)
        return self.norm(hidden[:, 1:])

    def finish_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Preserve the first predicted EOS and replace subsequent positions with PAD.

        Args:
            tokens: Completed native token IDs B,L with the known BOS at position zero.

        Returns:
            Caption IDs without a forced reference length or forced EOS.
        """
        eos = tokens.eq(self.eos_token_id)
        after_eos = (eos.cumsum(dim=1) - eos.long()) > 0
        return tokens.masked_fill(after_eos, self.pad_token_id)
