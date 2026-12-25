"""DARK-style blur and log-heatmap Taylor coordinate refinement."""

from __future__ import annotations

import torch
from torch import nn

from .simple_baseline import SimpleBaselineModel


def dark_coordinates(heatmaps: torch.Tensor) -> torch.Tensor:
    """Apply the public DARK refinement in heatmap pixel-center coordinates.

    Args:
        heatmaps: BxKxHxW heatmap scores.

    Returns:
        Normalized subpixel coordinates with the public blur/Taylor logic.
    """
    import numpy as np

    from ..postprocess.msra import get_heatmap_maximum, refine_keypoints_dark

    height, width = heatmaps.shape[-2:]
    outputs = []
    for maps in heatmaps.detach().float().cpu().numpy():
        points, _ = get_heatmap_maximum(maps)
        refined = refine_keypoints_dark(points[None], maps.copy(), 11)[0]
        outputs.append((refined + 0.5) / np.array([width, height]))
    return heatmaps.new_tensor(np.stack(outputs)).float()


class DarkKeypointModel(SimpleBaselineModel):
    """Use the public SimpleBaseline head with unbiased DARK encode/decode."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 256,
    ) -> None:
        """Select the public unbiased MSRA codec.

        Args:
            backbone: Configurable feature extractor.
            channels: Extractor feature widths.
            num_keypoints: Dataset point count.
            width: Deconvolution stage width.
        """
        super().__init__(
            backbone, channels, num_keypoints, width, unbiased=True
        )
