"""Caption cross-entropy plus symmetric multi-positive image/text contrastive loss."""

import math

import torch
from torch.nn import functional as F

from .base import CaptionLoss
from .cross_entropy import CaptionCrossEntropy


class CoCaLoss(CaptionLoss):
    """Keep same-image captions positive rather than turning them into false negatives."""

    padding_option = "ignore_index"

    def __init__(self, ignore_index: int = 0, label_smoothing: float = 0.0,
                 caption_weight: float = 2.0, contrastive_weight: float = 1.0):
        """Configure the weighted caption/alignment objective.

        Args:
            ignore_index: Native PAD ID excluded from caption loss.
            label_smoothing: Caption cross-entropy label smoothing.
            caption_weight: Positive caption objective weight.
            contrastive_weight: Nonnegative alignment weight; zero gives the matched control.

        Raises:
            ValueError: Weights are nonfinite, negative, or omit caption supervision.
        """
        super().__init__()
        if (not math.isfinite(caption_weight) or caption_weight <= 0
                or not math.isfinite(contrastive_weight) or contrastive_weight < 0):
            raise ValueError("Invalid caption or contrastive loss weights")
        self.caption = CaptionCrossEntropy(ignore_index, label_smoothing)
        self.caption_weight, self.contrastive_weight = caption_weight, contrastive_weight
        self.requires_full_batch = contrastive_weight > 0

    def normalizer(self, batch: dict) -> int:
        """Select averaging units compatible with the objective's batch interactions.

        Args:
            batch: CPU caption metadata with image IDs and unpadded token IDs.

        Returns:
            Pair count for joint loss; target token count for caption-only accumulation.
        """
        return len(batch["image_ids"]) if self.requires_full_batch else self.caption.normalizer(batch)

    def forward(self, outputs: dict, batch: dict) -> torch.Tensor:
        """Average both retrieval directions with uniform targets over same-image positives.

        Args:
            outputs: Caption logits/targets and normalized image/text embeddings/logit_scale.
            batch: Image IDs identifying all positive pairs in the current full batch.

        Returns:
            Weighted scalar token-mean caption loss plus pair-mean alignment loss.

        Raises:
            ValueError: A contrastive batch has fewer than two distinct images or mismatched rows.
        """
        caption = self.caption_weight * self.caption(outputs, batch)
        if not self.requires_full_batch:
            return caption
        image, text = outputs["image_embeddings"], outputs["text_embeddings"]
        ids = batch["image_ids"]
        if (len(set(ids)) < 2 or image.ndim != 2 or image.shape != text.shape
                or len(image) != len(ids)):
            raise ValueError("Contrastive loss requires at least two distinct aligned images")
        with torch.autocast(device_type=image.device.type, enabled=False):
            scores = outputs["logit_scale"].float() * (image.float() @ text.float().T)
            identities = torch.as_tensor(ids, device=scores.device)
            positives = identities[:, None].eq(identities[None, :]).float()
            targets = positives / positives.sum(dim=-1, keepdim=True)
            forward = -(targets * F.log_softmax(scores, dim=-1)).sum(dim=-1).mean()
            backward = -(targets * F.log_softmax(scores.T, dim=-1)).sum(dim=-1).mean()
        return caption + self.contrastive_weight * (forward + backward) / 2
