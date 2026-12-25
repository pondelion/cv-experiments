"""Author SCN half-squared-error sum divided by batch size."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import point_targets


class SpatialContextLoss(KeypointCriterion):
    """Preserve the public tf.nn.l2_loss/batch reduction."""

    def __init__(
        self,
        sigma_xy: tuple[float, float],
        input_size: tuple[int, int],
    ) -> None:
        """Store Gaussian widths for the common dataset adapter.

        Args:
            sigma_xy: Gaussian sigma in normalized x/y coordinates.
            input_size: Network input height and width.
        """
        super().__init__()
        self.sigma_xy = sigma_xy
        self.input_size = input_size

    def forward(
        self,
        output: KeypointOutput,
        batch: PointTargets,
    ) -> dict[str, torch.Tensor]:
        """Apply known-point weights and public spatial sum reduction.

        Args:
            output: Predicted final SCN heatmaps.
            batch: Common coordinate targets and eligibility masks.

        Returns:
            Heatmap loss and identical total.
        """
        coordinates, valid = point_targets(batch)
        maps = output["heatmaps"].float()
        height, width = maps.shape[-2:]
        ih, iw = self.input_size
        centers = coordinates - coordinates.new_tensor([0.5 / iw, 0.5 / ih])
        centers = centers * centers.new_tensor([width, height])
        sigma = centers.new_tensor(self.sigma_xy) * centers.new_tensor(
            [width, height]
        )
        start = (centers - sigma * 2.5).trunc()
        end = (centers + sigma * 2.5).trunc()
        y, x = torch.meshgrid(
            torch.arange(height, device=maps.device),
            torch.arange(width, device=maps.device),
            indexing="ij",
        )
        grid = torch.stack((x, y), -1)
        displacement = (grid - centers[..., None, None, :]) / sigma
        region = (
            (grid >= start[..., None, None, :])
            & (grid < end[..., None, None, :])
        ).all(-1)
        target = (-0.5 * displacement.square().sum(-1)).exp() * region
        loss = ((maps - target).square() * valid[..., None, None]).sum()
        loss = loss * 0.5 / len(maps)
        return {"heatmap": loss, "total": loss}
