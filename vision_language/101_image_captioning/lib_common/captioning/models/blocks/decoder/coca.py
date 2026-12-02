"""CoCa-style text-only and multimodal decoder with shared causal text computation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .transformer import DecoderConfig, TransformerCaptionDecoder
from ..encoder.attention_pooler import AttentionPooler


class CoCaDecoder(TransformerCaptionDecoder):
    """Use text-only hidden states for alignment and image-conditioned states for NTP."""

    def __init__(self, config: DecoderConfig, unimodal_layers: int = 2,
                 caption_queries: int = 32, contrastive_dim: int = 256,
                 initial_temperature: float = 0.07, **token_ids):
        """Add a unimodal stack and cascaded visual attention poolers to the caption decoder.

        Args:
            config: Multimodal decoder dimensions; layers counts multimodal blocks only.
            unimodal_layers: Number of causal text-only blocks preceding image conditioning.
            caption_queries: Generative pooler query count.
            contrastive_dim: Shared image/text contrastive embedding width.
            initial_temperature: Initial trainable contrastive softmax temperature.
            token_ids: Native PAD/BOS/EOS identifiers, or the common word vocabulary IDs.

        Raises:
            ValueError: Layer counts, feature dimensions or temperature are invalid.
        """
        if (unimodal_layers < 1 or caption_queries < 1 or contrastive_dim < 1
                or not math.isfinite(initial_temperature) or initial_temperature <= 0):
            raise ValueError("Invalid CoCa decoder or temperature settings")
        super().__init__(config, **token_ids)
        self.text_blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            config.dim, config.heads, config.dim * config.ff_mult, config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        ) for _ in range(unimodal_layers))
        self.text_norm = nn.LayerNorm(config.dim)
        self.text_cls = nn.Parameter(torch.empty(1, 1, config.dim))
        nn.init.normal_(self.text_cls, std=0.02)
        self.caption_pool = AttentionPooler(config.dim, config.heads, caption_queries, config.dropout)
        self.image_pool = AttentionPooler(config.dim, config.heads, 1, config.dropout)
        self.image_head = nn.Linear(config.dim, contrastive_dim, bias=False)
        self.text_head = nn.Linear(config.dim, contrastive_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / initial_temperature)))

    def encode_image(self, features: torch.Tensor) -> torch.Tensor:
        """Construct generative image tokens reused by both objectives and generation.

        Args:
            features: Original backbone tokens B,N,V.

        Returns:
            Generative pooler output B,Q,D.
        """
        return self.caption_pool(self.visual(features))

    def encode_text(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode causal text and a trailing learned CLS that can see all real tokens.

        Args:
            tokens: Right-padded full captions or generation prefixes B,T.

        Returns:
            Text-only states B,T,D and global text features B,D.

        Raises:
            ValueError: Caption lengths or token shapes are invalid.
        """
        if tokens.ndim != 2 or not 0 < tokens.shape[1] <= self.config.max_length:
            raise ValueError("Invalid text-only decoder token shape or length")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        text = self.dropout(self.embedding(tokens) + self.position(positions)[None])
        text = torch.cat((text, self.text_cls.expand(len(tokens), -1, -1)), dim=1)
        padding = torch.cat((tokens.eq(self.pad_token_id),
                             torch.zeros(len(tokens), 1, device=tokens.device, dtype=torch.bool)), dim=1)
        causal = torch.ones(text.shape[1], text.shape[1], device=tokens.device, dtype=torch.bool).triu(1)
        for block in self.text_blocks:
            text = block(text, src_mask=causal, src_key_padding_mask=padding)
        text = self.text_norm(text)
        return text[:, :-1], text[:, -1]

    def _multimodal_logits(self, memory: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Condition causal text on pooled images using the shared multimodal blocks.

        Args:
            memory: Generative image tokens B,Q,D.
            text: Text-only hidden states B,T,D.

        Returns:
            Caption logits B,T,V.
        """
        for block in self.blocks:
            text = block(text, memory)
        return self.head(self.norm(text))

    def decode_memory(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Generate next-token logits without requiring reference text or contrastive heads.

        Args:
            memory: Generative image tokens computed once per image batch.
            tokens: Generated text prefixes B,T.

        Returns:
            Next-token logits B,T,V.
        """
        text, _ = self.encode_text(tokens)
        return self._multimodal_logits(memory, text)

    def training_outputs(self, features: torch.Tensor, tokens: torch.Tensor) -> dict:
        """Share image encoding and a single causal text pass across both objectives.

        Args:
            features: Image backbone tokens B,N,V.
            tokens: Full reference captions including BOS/EOS and right padding.

        Returns:
            Caption logits/targets/mask, normalized image/text embeddings and logit scale.
        """
        memory = self.encode_image(features)
        text, pooled_text = self.encode_text(tokens)
        # Future tokens and the trailing CLS are causally invisible to caption predictors.
        logits = self._multimodal_logits(memory, text[:, :-1])
        image = self.image_head(self.image_pool(memory)[:, 0])
        text_embedding = self.text_head(pooled_text)
        return {"logits": logits, "targets": tokens[:, 1:],
                "target_mask": tokens[:, 1:].ne(self.pad_token_id),
                "image_embeddings": F.normalize(image.float(), dim=-1),
                "text_embeddings": F.normalize(text_embedding.float(), dim=-1),
                "logit_scale": self.logit_scale.clamp(max=math.log(100)).exp()}
