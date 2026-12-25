"""Public SAR quality-mixture and auxiliary quality focal losses."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean, point_targets
from .msra_targets import generate_gaussian_heatmaps


class SpatialRegressionLoss(KeypointCriterion):
    """Use the public SAR coefficients and auxiliary heatmap loss."""

    def __init__(self, input_size: tuple[int, int] = (256, 192)) -> None:
        """Store dimensions for the public MSRA coordinate codec.

        Args:
            input_size: Network input height and width.
        """
        super().__init__()
        self.input_size = input_size

    def forward(
        self,
        output: KeypointOutput,
        batch: PointTargets,
    ) -> dict[str, torch.Tensor]:
        """Compute public SAR losses, handling an all-unknown batch explicitly.

        Args:
            output: Dense coordinate candidates, selector logits and heatmaps.
            batch: Normalized point labels and validity masks.

        Returns:
            Mixture loss, optional auxiliary GFL and total.
        """
        coordinates, valid = point_targets(batch)
        error = (
            (output["dense_coordinates"] - coordinates[..., None, None])
            .abs()
            .sum(2)
        )
        quality = (-16 * error.flatten(2)).exp()
        selector = output["selection_logits"].float().sigmoid().flatten(2)
        selector = selector / selector.sum(-1, keepdim=True)
        mixture = masked_mean(
            -((selector * quality).sum(-1) + 1e-6).log(), valid
        )
        losses = {"spatial_regression": mixture, "total": mixture}
        if "heatmaps" not in output:
            return losses
        maps = output["heatmaps"].float()
        height, width = maps.shape[-2:]
        ih, iw = self.input_size
        centers = coordinates * coordinates.new_tensor([width, height])
        centers = centers - centers.new_tensor(
            [0.5 * width / iw, 0.5 * height / ih]
        )
        targets = []
        for points, mask in zip(
            centers.detach().cpu().numpy(), valid.cpu().numpy()
        ):
            hm, _ = generate_gaussian_heatmaps(
                (width, height), points[None], mask[None].astype(np.float32), 2
            )
            targets.append(hm)
        target = maps.new_tensor(np.stack(targets))
        selected_maps, selected_target = maps[valid], target[valid]
        positive = selected_target > 0
        prediction = selected_maps.sigmoid()
        focal = (
            F.binary_cross_entropy_with_logits(
                selected_maps,
                torch.zeros_like(selected_target),
                reduction="none",
            )
            * prediction.square()
        )
        focal[positive] = (
            F.binary_cross_entropy_with_logits(
                selected_maps[positive],
                selected_target[positive],
                reduction="none",
            )
            * (selected_target[positive] - prediction[positive]).abs().square()
        )
        # The public division is undefined for no labeled points. A zero
        # auxiliary loss preserves masking without poisoning the optimizer.
        count = (selected_target > 0.7).sum().clamp_min(1)
        auxiliary = focal.sum() / count
        losses.update(auxiliary=auxiliary, total=mixture + auxiliary)
        return losses
