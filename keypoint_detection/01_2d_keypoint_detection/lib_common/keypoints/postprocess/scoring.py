"""Keypoint prediction instance scores."""

from __future__ import annotations

import torch


def instance_scores(
    point_confidence: torch.Tensor, box_scores: torch.Tensor
) -> torch.Tensor:
    """Compute an instance score using all point scores.

    Args:
        point_confidence: BxK point confidence.
        box_scores: B detection confidence; one for ground-truth crop
            evaluation.

    Returns:
        Mean point confidence multiplied by box confidence.
    """
    return point_confidence.mean(-1) * box_scores
