"""Minimal common interface for representation-specific keypoint losses."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from ..interfaces import KeypointOutput, PointTargets


class KeypointCriterion(nn.Module, ABC):
    """Consume shared targets and return named scalars including total."""

    def set_progress(self, progress: float) -> None:
        """Receive training progress for optional loss schedules.

        Args:
            progress: Fraction of the configured schedule completed.
        """

    @abstractmethod
    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Compute one representation's objective.

        Args:
            output: Common predictions and representation-specific values.
            batch: Normalized point labels and eligibility masks.

        Returns:
            Named scalar components and differentiable total loss.
        """
        raise NotImplementedError
