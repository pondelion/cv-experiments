"""Shared point eligibility masks and loss reductions."""

from __future__ import annotations

import torch

from ..interfaces import PointTargets


def masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Average eligible points and preserve a differentiable empty case.

    Args:
        values: BxK point losses.
        valid: BxK eligibility mask.

    Returns:
        Scalar loss normalized by eligible point count.
    """
    return torch.where(
        valid, values, torch.zeros_like(values)
    ).sum() / valid.sum().clamp_min(1)


def point_targets(
    batch: PointTargets,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read eligible point coordinates safely.

    Args:
        batch: Normalized coordinates and known/inside masks.

    Returns:
        Safe BxKx2 coordinates and BxK eligibility mask.
    """
    coordinates = torch.where(
        batch["known"][..., None],
        batch["coordinates"],
        torch.zeros_like(batch["coordinates"]),
    )
    return coordinates, batch["known"] & batch["inside"]
