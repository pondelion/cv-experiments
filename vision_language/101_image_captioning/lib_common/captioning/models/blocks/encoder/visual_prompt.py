"""ViPCap-style Gaussian semantic sampling, patch matching and feature fusion."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..attention.reduced_cross_attention import ReducedCrossAttention
from .mlp_projector import MLPProjector


class RetrievedTextProjection(nn.Module):
    """Project pooled retrieved-token embeddings without an external text encoder."""

    def __init__(self, embedding_dim: int, output_dim: int):
        """Create a trainable projection from the scratch language embedding space.

        Args:
            embedding_dim: Native language token embedding width.
            output_dim: Text feature width expected by the visual prompt module.
        """
        super().__init__()
        self.projection = nn.Linear(embedding_dim, output_dim)

    def forward(self, embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean-pool valid retrieval tokens and project their shared text feature.

        Args:
            embeddings: Retrieved language token embeddings B,T,D.
            mask: Boolean B,T mask excluding padding.

        Returns:
            Projected retrieval features B,output_dim.
        """
        weights = mask.unsqueeze(-1).to(embeddings.dtype)
        pooled = (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.projection(pooled)


class VisualPrompt(nn.Module):
    """Refine image patches with semantic candidates sampled from retrieved text."""

    def __init__(self, text_dim: int, visual_dim: int, samples: int = 200,
                 alpha: float = 5.0, hidden_dim: int | None = None, heads: int = 12,
                 reduction: int = 4, dropout: float = 0.1, evaluation_seed: int = 42):
        """Build two Gaussian parameter MLPs and one transformer fusion block.

        Args:
            text_dim: Projected retrieval-text feature width.
            visual_dim: Image patch width, also the semantic candidate width.
            samples: Number M of Gaussian semantic candidates per image.
            alpha: Scale of the additional trainable mean vector.
            hidden_dim: MLP hidden width, defaulting to visual_dim.
            heads: Fusion self/cross-attention head count.
            reduction: Internal cross-attention width reduction per head.
            dropout: Fusion attention and feed-forward dropout.
            evaluation_seed: Fixed normal draws for repeatable, batch-invariant evaluation.

        Raises:
            ValueError: Dimensions, sampling count or numeric settings are invalid.
        """
        super().__init__()
        hidden_dim = visual_dim if hidden_dim is None else hidden_dim
        if (min(text_dim, visual_dim, samples, hidden_dim, heads, reduction) < 1
                or visual_dim % (heads * reduction) or not math.isfinite(alpha)
                or alpha < 0 or not 0 <= dropout < 1):
            raise ValueError("Invalid visual prompt dimensions or sampling configuration")
        self.samples, self.alpha = samples, alpha
        self.mean = MLPProjector(text_dim, visual_dim, hidden_dim, depth=2)
        self.scale = MLPProjector(text_dim, visual_dim, hidden_dim, depth=2)
        self.mean_offset = nn.Parameter(torch.zeros(visual_dim))
        self.self_attention = nn.MultiheadAttention(visual_dim, heads, dropout=dropout, batch_first=True)
        self.cross_attention = ReducedCrossAttention(visual_dim, visual_dim, heads, reduction, dropout)
        self.feed_forward = nn.Sequential(nn.Linear(visual_dim, hidden_dim * 4), nn.GELU(),
                                           nn.Dropout(dropout), nn.Linear(hidden_dim * 4, visual_dim))
        self.norm_self = nn.LayerNorm(visual_dim)
        self.norm_cross = nn.LayerNorm(visual_dim)
        self.norm_output = nn.LayerNorm(visual_dim)
        self.dropout = nn.Dropout(dropout)
        # Private CPU RNG leaves global training RNG untouched; regenerate from config on restore.
        normal = torch.randn(samples, visual_dim,
                             generator=torch.Generator().manual_seed(evaluation_seed))
        self.register_buffer("evaluation_noise", normal, persistent=False)

    def sample_semantics(self, text: torch.Tensor) -> torch.Tensor:
        """Use reparameterization so caption loss trains both distribution MLPs.

        Args:
            text: Retrieved-caption features B,D.

        Returns:
            Semantic candidates B,M,K sampled independently during training.
        """
        mean = self.mean(text) + self.alpha * self.mean_offset
        std = F.softplus(self.scale(text)) + 1e-6
        noise = (torch.randn(text.shape[0], self.samples, mean.shape[-1],
                             dtype=mean.dtype, device=mean.device) if self.training
                 else self.evaluation_noise.to(dtype=mean.dtype).unsqueeze(0))
        return mean[:, None, :] + std[:, None, :] * noise

    @staticmethod
    def match_patches(visual: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        """Select the maximum-cosine semantic candidate for each spatial image patch.

        Args:
            visual: Image patch features B,N,K.
            semantic: Reparameterized semantic candidates B,M,K.

        Returns:
            Matched semantic vectors B,N,K; gather retains gradients to selected candidates.
        """
        similarities = F.normalize(visual.float(), dim=-1) @ F.normalize(semantic.float(), dim=-1).transpose(1, 2)
        indices = similarities.argmax(dim=-1)
        return semantic.gather(1, indices[..., None].expand(-1, -1, semantic.shape[-1]))

    def forward(self, visual: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Fuse matched semantics and add the resulting visual prompt to image patches.

        Args:
            visual: Spatial image patch features B,N,K, excluding CLS.
            text: Concatenated-retrieval CLIP text embedding B,D.

        Returns:
            Refined image patch features V + Z with the same shape as V.

        Raises:
            ValueError: Image and text dimensions are not aligned.
        """
        if (visual.ndim != 3 or text.ndim != 2 or len(visual) != len(text)
                or visual.shape[1] == 0 or visual.shape[-1] != self.mean_offset.numel()):
            raise ValueError("Visual prompt requires aligned image patches and text embeddings")
        semantic = self.sample_semantics(text)
        matched = self.match_patches(visual, semantic)
        attended = self.self_attention(visual, visual, visual, need_weights=False)[0]
        fused = self.norm_self(visual + self.dropout(attended))
        cross, _ = self.cross_attention(fused, encoder_hidden_states=matched)
        fused = self.norm_cross(fused + cross)
        prompt = self.norm_output(fused + self.dropout(self.feed_forward(fused)))
        return visual + prompt
