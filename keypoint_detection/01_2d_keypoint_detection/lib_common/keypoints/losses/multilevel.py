"""Supervised control for multi-level label-limited comparisons."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput, PointTargets
from .heatmap import GaussianHeatmapLoss


class MultiLevelLoss(GaussianHeatmapLoss):
    """Supervise main and auxiliary maps with identical available labels."""

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Average the supervised objectives of both output levels.

        Args:
            output: Main and auxiliary spatial maps.
            batch: Available point labels and eligibility masks.

        Returns:
            Main, auxiliary, and total losses.
        """
        main = super().forward(output, batch)["total"]
        auxiliary = super().forward(
            {"heatmaps": output["auxiliary_heatmaps"]}, batch
        )["total"]
        return {
            "main": main,
            "auxiliary": auxiliary,
            "total": (main + auxiliary) / 2,
        }
