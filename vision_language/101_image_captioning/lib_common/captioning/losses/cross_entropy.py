"""Token-normalized caption cross-entropy; target shifting belongs to the model."""

from collections.abc import Mapping
from typing import Any

from torch import Tensor
from torch.nn import functional as F

from .base import CaptionLoss


class CaptionCrossEntropy(CaptionLoss):
    """Cross-entropy over aligned logits and targets, excluding ignored token IDs."""

    padding_option = "ignore_index"

    def __init__(self, ignore_index: int = 0, label_smoothing: float = 0.0):
        """Configure masking and optional label smoothing.

        Args:
            ignore_index: Target token ID excluded from the objective.
            label_smoothing: Probability mass redistributed across the vocabulary.

        Raises:
            ValueError: Label smoothing is outside the valid probability range.
        """
        super().__init__()
        if not 0 <= label_smoothing <= 1:
            raise ValueError("label_smoothing must be between zero and one")
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def normalizer(self, batch: Mapping[str, Any]) -> int:
        """Count non-ignored targets after BOS in unpadded CPU token sequences.

        Args:
            batch: CPU token_ids including BOS/EOS, before right padding.

        Returns:
            Number of valid target tokens, including EOS and excluding BOS.
        """
        return sum(
            (token != self.ignore_index for tokens in batch['token_ids'] for token in tokens[1:]),
        )

    def forward(self, outputs: Mapping[str, Tensor], batch: Mapping[str, Any]) -> Tensor:
        """Compute token-mean cross-entropy from the model's aligned output tensors.

        Args:
            outputs: logits with shape B,T,V and targets with shape B,T.
            batch: Batch metadata, unused by this objective's tensor computation.

        Returns:
            Scalar mean cross-entropy over targets other than ignore_index.
        """
        logits, targets = outputs["logits"], outputs["targets"]
        # Respect the model's PAD mask even when the loss uses another ignore ID.
        if self.ignore_index != 0 and "target_mask" in outputs:
            targets = targets.masked_fill(~outputs["target_mask"], self.ignore_index)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                               ignore_index=self.ignore_index, label_smoothing=self.label_smoothing)
