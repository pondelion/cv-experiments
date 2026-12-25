"""Supervised two-level control for the paper-based TRS comparison."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput, PointTargets
from .msra import MSRAHeatmapLoss


class MultiLevelLoss(MSRAHeatmapLoss):
    """Apply the same SimpleBaseline targets at both backbone levels."""

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Sum both level losses, as in the one-network form of Eq9.

        Args:
            output: Main and penultimate-stage heatmap predictions.
            batch: Available coordinate labels.

        Returns:
            Per-level losses and their sum.
        """
        main = super().forward(output, batch)["total"]
        auxiliary = super().forward(
            {"heatmaps": output["auxiliary_heatmaps"]}, batch
        )["total"]
        return {
            "main": main,
            "auxiliary": auxiliary,
            "total": main + auxiliary,
        }
