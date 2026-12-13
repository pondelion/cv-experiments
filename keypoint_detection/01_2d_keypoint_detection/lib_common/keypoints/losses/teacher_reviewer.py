"""Mutual teacher/reviewer supervision for hidden train labels."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean
from .heatmap import GaussianHeatmapLoss


class TeacherReviewerLoss(KeypointCriterion):
    """Combine multi-level labels and mutual historical pseudo-labels."""

    def __init__(self, sigma_xy: tuple[float, float]) -> None:
        """Configure labeled spatial supervision.

        Args:
            sigma_xy: Normalized Gaussian target widths.
        """
        super().__init__()
        self.supervised = GaussianHeatmapLoss(sigma_xy)

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Supervise labeled points and apply consistency to hidden labels.

        Args:
            output: Student, teacher, and reviewer spatial predictions.
            batch: Labels hidden by the train-only labeled-fraction adapter.

        Returns:
            Supervised, consistency, and total losses.
        """
        maps = (
            output["heatmaps"],
            output["auxiliary_heatmaps"],
            output["peer_heatmaps"],
            output["peer_auxiliary"],
        )
        supervised = (
            sum(self.supervised({"heatmaps": m}, batch)["total"] for m in maps)
            / 4
        )
        # Whole hidden instances are unlabeled; original missing point labels
        # on a labeled instance are not silently converted to negatives.
        unlabeled = ~batch["labeled"][:, None].expand_as(batch["known"])
        consistency = supervised * 0
        for i, prediction in enumerate((maps[0], maps[2])):
            for target in (
                output["teacher_heatmaps"][1 - i],
                output["reviewer_heatmaps"][1 - i],
            ):
                error = (prediction - target.detach()).square().mean((-2, -1))
                consistency = consistency + masked_mean(error, unlabeled) / 4
        return {
            "supervised": supervised,
            "consistency": consistency,
            "total": supervised + consistency,
        }
