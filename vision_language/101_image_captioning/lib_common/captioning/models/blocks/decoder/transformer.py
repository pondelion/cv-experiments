"""Custom autoregressive caption decoder with cross-attention over image patch tokens."""

from dataclasses import dataclass

import torch
from torch import nn
from ..attention.multi_head import Attention

from ..encoder.visual_projection import VisualProjection


@dataclass
class DecoderConfig:
    """Serializable caption decoder dimensions and initialization settings.

    Attributes:
        vocabulary_size: Number of tokens including PAD/BOS/EOS/UNK.
        visual_dim: Encoder patch feature dimension.
        dim: Decoder hidden dimension.
        layers: Number of pre-norm decoder blocks.
        heads: Number of attention heads.
        ff_mult: Feed-forward expansion factor.
        max_length: Maximum generated sequence length including BOS/EOS.
        dropout: Residual and attention dropout probability.
    """

    vocabulary_size: int
    visual_dim: int = 768
    dim: int = 256
    layers: int = 4
    heads: int = 4
    ff_mult: int = 4
    max_length: int = 40
    dropout: float = 0.1


class DecoderBlock(nn.Module):
    """Pre-norm causal self-attention, image cross-attention and feed-forward block."""

    def __init__(self, config: DecoderConfig):
        """Initialize the custom decoder block.

        Args:
            config: Decoder dimensions and dropout settings.
        """
        super().__init__()
        d = config.dim
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(d) for _ in range(3)]
        self.self_attention = Attention(d, config.heads, config.dropout)
        self.cross_attention = Attention(d, config.heads, config.dropout)
        self.ffn = nn.Sequential(nn.Linear(d, d * config.ff_mult), nn.GELU(),
                                 nn.Dropout(config.dropout), nn.Linear(d * config.ff_mult, d))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, text: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Decode a causal text prefix conditioned on image patch features.

        Args:
            text: Text hidden states B,T,D.
            memory: Projected patch features B,N,D.

        Returns:
            Updated hidden states B,T,D.
        """
        normalized = self.norm1(text)
        text = text + self.dropout(self.self_attention(normalized, normalized, causal=True))
        text = text + self.dropout(self.cross_attention(self.norm2(text), memory))
        return text + self.dropout(self.ffn(self.norm3(text)))


class TransformerCaptionDecoder(nn.Module):
    """Randomly initialized autoregressive caption decoder, without a pretrained LM."""

    def __init__(self, config: DecoderConfig, pad_token_id: int = 0,
                 bos_token_id: int = 1, eos_token_id: int = 2):
        """Initialize token/position embeddings, visual projection and decoder.

        Args:
            config: Complete serializable architecture configuration.
            pad_token_id: Padding token, excluded from generation.
            bos_token_id: Initial token for autoregressive generation.
            eos_token_id: Token that ends generation.

        Raises:
            ValueError: Dimensions or generation limits are invalid.
        """
        super().__init__()
        if (config.dim < 1 or config.heads < 1 or config.dim % config.heads
                or config.layers < 1 or config.max_length < 3 or config.vocabulary_size < 5
                or config.visual_dim < 1 or config.ff_mult < 1 or not 0 <= config.dropout < 1):
            raise ValueError("Invalid decoder configuration")
        self.config = config
        ids = (pad_token_id, bos_token_id, eos_token_id)
        if len(set(ids)) != 3 or any(not 0 <= value < config.vocabulary_size for value in ids):
            raise ValueError("PAD/BOS/EOS must be distinct valid vocabulary IDs")
        self.pad_token_id, self.bos_token_id, self.eos_token_id = ids
        self.embedding = nn.Embedding(config.vocabulary_size, config.dim, padding_idx=pad_token_id)
        self.position = nn.Embedding(config.max_length, config.dim)
        self.visual = VisualProjection(config.visual_dim, config.dim)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocabulary_size)
        self.dropout = nn.Dropout(config.dropout)
        self.apply(self._initialize)
        with torch.no_grad():
            self.embedding.weight[pad_token_id].zero_()

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        """Use the same normal initialization for every newly introduced projection.

        Args:
            module: A decoder submodule.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Return next-token logits for a right-padded teacher-forcing prefix.

        Args:
            features: Ordered image patch features B,N,V, excluding the CLS token.
            tokens: Prefix token IDs B,T, beginning with the configured BOS.

        Returns:
            Next-token logits B,T,vocabulary_size.

        Raises:
            ValueError: Input shapes or prefix lengths are invalid.
        """
        if (features.ndim != 3 or tokens.ndim != 2 or features.shape[0] != tokens.shape[0]
                or tokens.shape[1] < 1 or tokens.shape[1] >= self.config.max_length):
            raise ValueError("Invalid image features or caption prefix shape")
        return self.decode_memory(self.encode_image(features), tokens)

    def encode_image(self, features: torch.Tensor) -> torch.Tensor:
        """Project visual tokens once for image-conditioned decoding.

        Args:
            features: Backbone patch features B,N,V.

        Returns:
            Decoder memory B,N,D.
        """
        return self.visual(features)

    def decode_memory(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Decode caption prefixes using previously computed image memory.

        Args:
            memory: Projected image tokens B,N,D.
            tokens: Right-padded causal caption prefixes B,T.

        Returns:
            Caption logits B,T,V.
        """
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        text = self.dropout(self.embedding(tokens) + self.position(positions)[None])
        for block in self.blocks:
            text = block(text, memory)
        return self.head(self.norm(text))

    @torch.no_grad()
    def generate(self, features: torch.Tensor) -> torch.Tensor:
        """Greedily generate until EOS, padding examples that finish earlier.

        Args:
            features: Image patch features B,N,V.

        Returns:
            Token IDs B,T including BOS; T never exceeds max_length.
        """
        if self.training:
            raise RuntimeError("Call eval() before deterministic greedy generation")
        tokens = torch.full((features.shape[0], 1), self.bos_token_id,
                            device=features.device, dtype=torch.long)
        memory = self.encode_image(features)
        finished = torch.zeros(features.shape[0], device=features.device, dtype=torch.bool)
        for _ in range(self.config.max_length - 1):
            logits = self.decode_memory(memory, tokens)[:, -1].clone()
            logits[:, [self.pad_token_id, self.bos_token_id]] = float("-inf")
            next_token = logits.argmax(-1).masked_fill(finished, self.pad_token_id)
            tokens = torch.cat((tokens, next_token[:, None]), dim=1)
            finished |= next_token.eq(self.eos_token_id)
            if finished.all():
                break
        return tokens
