"""Sparse spatial distributions and Bayes point estimates."""

from __future__ import annotations

import torch


def sparsemax(logits: torch.Tensor) -> torch.Tensor:
    """Project the last axis onto the probability simplex.

    Args:
        logits: Unnormalized scores with any leading dimensions.

    Returns:
        Sparse probabilities with a differentiable active support.
    """
    values = logits.float() - logits.float().amax(-1, keepdim=True)
    ordered = values.sort(-1, descending=True).values
    ranks = torch.arange(1, values.shape[-1] + 1, device=values.device)
    cumulative = ordered.cumsum(-1)
    support = 1 + ranks * ordered > cumulative
    count = support.sum(-1, keepdim=True).clamp_min(1)
    threshold = (cumulative.gather(-1, count - 1) - 1) / count
    return (values - threshold).clamp_min(0)


def minimum_risk(
    probabilities: torch.Tensor, radius: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    """Maximize expected Gaussian location similarity on the output grid.

    Args:
        probabilities: BxKxHxW spatial distributions.
        radius: Normalized error tolerance shared across axes at inference.

    Returns:
        Normalized Bayes coordinates and their expected location quality.
    """
    h, w = probabilities.shape[-2:]
    x = (torch.arange(w, device=probabilities.device) + 0.5) / w
    y = (torch.arange(h, device=probabilities.device) + 0.5) / h
    # A separable kernel avoids allocating a quadratic H*W by H*W matrix.
    kx = (-0.5 * ((x[:, None] - x[None, :]) / radius).square()).exp()
    ky = (-0.5 * ((y[:, None] - y[None, :]) / radius).square()).exp()
    similarity = ky @ probabilities.float() @ kx.T
    quality, index = similarity.flatten(2).max(-1)
    coordinates = torch.stack(
        ((index % w + 0.5) / w, (index // w + 0.5) / h), -1
    )
    return coordinates, quality
