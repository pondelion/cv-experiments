"""Minimal common interface for complete image-only keypoint models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from ..interfaces import KeypointOutput


class KeypointModel(nn.Module, ABC):
    """Return the same prediction fields for every architecture."""

    def update_state(self) -> None:
        """Update optional non-gradient state after an optimizer step."""

    def set_training_targets(self, batch: dict) -> None:
        """Accept optional labels for training-only architectural branches.

        Args:
            batch: Common targets; unused by ordinary prediction heads.
        """

    @abstractmethod
    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict points and optional representation-specific training values.

        Args:
            images: Normalized BxCxHxW image tensor.
            masks: Optional Bx1xHxW foreground masks, when explicitly required.

        Returns:
            Coordinates, confidence, and optional loss-specific tensors.
        """
        raise NotImplementedError
