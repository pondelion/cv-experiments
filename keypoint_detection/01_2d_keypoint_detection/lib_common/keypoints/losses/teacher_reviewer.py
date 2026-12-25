"""Teacher-Reviewer-Student paper Eq9--12 and Algorithm1."""

from __future__ import annotations

import torch

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import masked_mean
from .msra import MSRAHeatmapLoss


class TeacherReviewerLoss(KeypointCriterion):
    """Apply .5 times four-network/two-level supervision plus consistency."""

    def __init__(
        self,
        sigma_xy: tuple[float, float],
        input_size: tuple[int, int] = (256, 192),
    ) -> None:
        """Configure SimpleBaseline labels shared with the supervised control.

        Args:
            sigma_xy: Normalized Gaussian target widths.
            input_size: Input image height and width.
        """
        super().__init__()
        self.supervised = MSRAHeatmapLoss(
            input_size, sigma_xy[0] * input_size[1]
        )

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Use labeled data for all networks and unlabeled data for both roles.

        Args:
            output: Weak supervised and strong unlabeled network predictions.
            batch: Labels with train-only hidden coordinates removed.

        Returns:
            Supervised, mutual/reviewer consistency and weighted total losses.
        """
        branches = output["reference_outputs"]
        supervised = sum(
            self.supervised({"heatmaps": item[key]}, batch)["total"]
            for item in branches["supervised"]
            for key in ("heatmaps", "auxiliary_heatmaps")
        )
        unlabeled = ~batch["labeled"][:, None].expand_as(batch["known"])
        consistency = supervised * 0
        for i, item in enumerate(branches["strong"]):
            for target in (
                output["teacher_heatmaps"][1 - i],
                output["reviewer_heatmaps"][1 - i],
            ):
                for key in ("heatmaps", "auxiliary_heatmaps"):
                    error = (
                        (item[key].float() - target.detach().float())
                        .square()
                        .mean((-2, -1))
                    )
                    consistency = consistency + masked_mean(error, unlabeled)
        return {
            "supervised": supervised,
            "consistency": consistency,
            "total": 0.5 * supervised + consistency,
        }
