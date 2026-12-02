"""Sequence-normalized continuous embedding denoising and discrete reconstruction loss."""

import math

import torch
from torch.nn import functional as F

from .base import CaptionLoss


class ContinuousDiffusionLoss(CaptionLoss):
    """Train fixed-length caption denoising, including PAD tails and predicted EOS."""

    def __init__(self, denoising_weight: float = 1.0, token_weight: float = 1.0,
                 embedding_weight: float = 1.0, unk_token_id: int | None = 3):
        """Configure denoising and token-geometry reconstruction terms.

        Args:
            denoising_weight: Positive x0 embedding MSE weight.
            token_weight: Positive denoised-token cross-entropy weight.
            embedding_weight: Nonnegative clean-embedding reconstruction CE weight.
            unk_token_id: Optional UNK target excluded from all terms; word vocabulary uses 3.

        Raises:
            ValueError: Weights or the optional UNK ID are invalid.
        """
        super().__init__()
        if (any(not math.isfinite(w) for w in (denoising_weight, token_weight, embedding_weight))
                or min(denoising_weight, token_weight) <= 0 or embedding_weight < 0
                or (unk_token_id is not None and unk_token_id < 0)):
            raise ValueError("Invalid continuous diffusion loss settings")
        self.denoising_weight, self.token_weight = denoising_weight, token_weight
        self.embedding_weight, self.unk_token_id = embedding_weight, unk_token_id

    def normalizer(self, batch: dict) -> int:
        """Count sequences so microbatch accumulation preserves per-caption averaging.

        Args:
            batch: Caption metadata containing image_ids.

        Returns:
            Number of caption examples.
        """
        return len(batch["image_ids"])

    def forward(self, outputs: dict, batch: dict) -> torch.Tensor:
        """Average each term over non-BOS/non-UNK positions, then average over images.

        Args:
            outputs: Predicted/target embeddings, noisy/clean reconstruction logits and targets.
            batch: Common caption batch metadata, unused in the tensor computation.

        Returns:
            Weighted scalar loss; PAD after EOS is intentionally supervised.
        """
        targets = outputs["targets"]
        mask = torch.ones_like(targets, dtype=torch.bool)
        mask[:, 0] = False
        if self.unk_token_id is not None:
            mask &= targets.ne(self.unk_token_id)
        count = mask.sum(dim=1).clamp_min(1)
        mse = (outputs["predicted_embeddings"].float() - outputs["target_embeddings"].float()).square().mean(-1)
        logits = outputs["logits"]
        ce = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none").view_as(targets)
        geometry = outputs["embedding_logits"]
        reconstruction = F.cross_entropy(geometry.float().flatten(0, 1), targets.flatten(),
                                           reduction="none").view_as(targets)
        combined = self.denoising_weight * mse + self.token_weight * ce + self.embedding_weight * reconstruction
        return ((combined * mask).sum(dim=1) / count).mean()
