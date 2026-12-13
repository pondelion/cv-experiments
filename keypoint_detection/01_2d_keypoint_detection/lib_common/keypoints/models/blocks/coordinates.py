"""Differentiable conversion of spatial maps to continuous coordinates."""

from __future__ import annotations

import torch


def expectation(logits: torch.Tensor) -> torch.Tensor:
    """Read normalized pixel-center coordinates from spatial logits.

    Args:
        logits: BxKxHxW spatial logits.

    Returns:
        BxKx2 normalized x/y coordinates using the half-pixel convention.
    """
    h, w = logits.shape[-2:]
    probabilities = logits.float().flatten(2).softmax(-1).reshape_as(logits)
    x = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) / w
    y = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) / h
    return torch.stack(
        (
            (probabilities.sum(-2) * x).sum(-1),
            (probabilities.sum(-1) * y).sum(-1),
        ),
        dim=-1,
    )


def spatial_peak(
    heatmaps: torch.Tensor, activation: str = "identity"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read normalized peak coordinates and scores from a spatial map.

    Args:
        heatmaps: BxKxHxW scores or binary-region logits.
        activation: identity for MSE targets or sigmoid for binary logits.

    Returns:
        BxKx2 normalized coordinates and BxK scores in [0, 1].
    """
    h, w = heatmaps.shape[-2:]
    peak, index = heatmaps.float().flatten(2).max(-1)
    coordinates = torch.stack(
        ((index % w + 0.5) / w, (index // w + 0.5) / h), dim=-1
    )
    confidence = (
        peak.sigmoid() if activation == "sigmoid" else peak.clamp(0, 1)
    )
    return coordinates, confidence
