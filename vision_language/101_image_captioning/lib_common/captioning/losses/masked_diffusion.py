"""Inverse-corruption-probability-weighted complementary masked-token reconstruction."""

import torch
from torch.nn import functional as F

from .base import CaptionLoss


class MaskedDiffusionLoss(CaptionLoss):
    """Use only corrupted answer positions, including EOS and fixed-length PAD tails."""

    def __init__(self):
        """Initialize the parameter-free masked-token objective."""
        super().__init__()

    def normalizer(self, batch: dict) -> int:
        """Count original captions rather than doubled complementary views.

        Args:
            batch: Common image-caption batch metadata.

        Returns:
            Original caption example count for gradient accumulation.
        """
        return len(batch["image_ids"])

    def forward(self, outputs: dict, batch: dict) -> torch.Tensor:
        """Average masked CE divided by the view's marginal corruption probability.

        Args:
            outputs: Logits B,2,L,V, targets B,L, masks B,2,L and probabilities B,2.
            batch: Original caption metadata, unused in the tensor expression.

        Returns:
            Mean over original captions and views of weighted CE summed over answer
            positions and divided by the fixed answer length L-1.
        """
        logits, targets = outputs["logits"], outputs["targets"]
        expanded = targets[:, None, :].expand(-1, logits.shape[1], -1)
        ce = F.cross_entropy(logits.float().flatten(0, 2), expanded.reshape(-1),
                             reduction="none").reshape_as(expanded)
        weights = outputs["masked_positions"] / outputs["mask_probabilities"][:, :, None]
        return ((ce * weights).sum(-1) / (targets.shape[1] - 1)).mean()
