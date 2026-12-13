"""Convert common model coordinates to input pixel coordinates."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput


def decode_points(
    output: KeypointOutput, input_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert normalized predictions without architecture-specific branches.

    Args:
        output: Shared coordinates and confidence returned by any model.
        input_size: Model input height and width.

    Returns:
        Input-space BxKx2 pixel coordinates and BxK point confidence.
    """
    h, w = input_size
    normalized = output["coordinates"].float()
    # Pixel centers, not image boundaries, are represented by x/y positions.
    points = normalized * normalized.new_tensor([w, h]) - 0.5
    return points, output["confidence"].float().clamp(0, 1)
