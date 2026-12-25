"""Public MSRA Gaussian encoding and MMPose masked MSE reduction."""

from __future__ import annotations

import numpy as np
import torch

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import point_targets
from .msra_targets import (
    generate_gaussian_heatmaps,
    generate_unbiased_gaussian_heatmaps,
)


class MSRAHeatmapLoss(KeypointCriterion):
    """Use rounded/truncated or unbiased MSRA targets with full-tensor mean."""

    def __init__(
        self,
        input_size: tuple[int, int],
        sigma_pixels: float = 8.0,
        unbiased: bool = False,
    ) -> None:
        """Store the common input and public codec parameters.

        Args:
            input_size: Input height and width.
            sigma_pixels: Sigma in input pixels, scaled to map resolution.
            unbiased: Preserve fractional centers for DARK targets.
        """
        super().__init__()
        self.input_size = input_size
        self.sigma_pixels = sigma_pixels
        self.unbiased = unbiased

    def forward(
        self,
        output: KeypointOutput,
        batch: PointTargets,
    ) -> dict[str, torch.Tensor]:
        """Encode each crop and apply the public weight-before-mean reduction.

        Args:
            output: Predicted heatmaps.
            batch: Normalized labels and known/inside masks.

        Returns:
            Heatmap loss and identical total.
        """
        maps = output["heatmaps"].float()
        coordinates, valid = point_targets(batch)
        height, width = maps.shape[-2:]
        input_height, input_width = self.input_size
        scale = coordinates.new_tensor([width, height])
        centers = coordinates * scale - coordinates.new_tensor(
            [
                0.5 * width / input_width,
                0.5 * height / input_height,
            ]
        )
        encode = (
            generate_unbiased_gaussian_heatmaps
            if self.unbiased
            else generate_gaussian_heatmaps
        )
        targets, weights = [], []
        for points, known in zip(
            centers.detach().cpu().numpy(), valid.float().cpu().numpy()
        ):
            target, weight = encode(
                (width, height),
                points[None],
                known[None],
                self.sigma_pixels * width / input_width,
            )
            targets.append(target)
            weights.append(weight[0])
        target = maps.new_tensor(np.stack(targets))
        weight = maps.new_tensor(np.stack(weights))[..., None, None]
        loss = ((maps - target).square() * weight).mean()
        return {"heatmap": loss, "total": loss}
