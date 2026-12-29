"""Common interface of all 3D point models.

A model takes the batch of ``PointCropDataset`` and returns at least
``relative``: (B, K, 3) points around the schema origin, in meters, camera
axes. ``compute_loss`` turns its own outputs into named losses with a
``total`` entry, so the training loop never needs method-specific code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn

from ..schema import PointSchema
from ..shared2d import TimmBackbone


def to_relative(points: torch.Tensor, schema: PointSchema) -> torch.Tensor:
    """Move the schema origin (mean of the root points) to zero.

    Args:
        points: (B, K, 3) points.
        schema: Point definition with root_indices.

    Returns:
        (B, K, 3) relative points.
    """
    root = points[:, list(schema.root_indices)].mean(1, keepdim=True)
    return points - root


def relative_l1(prediction: torch.Tensor, batch: dict) -> torch.Tensor:
    """Mean absolute error of relative points (m), the default 3D loss.

    Args:
        prediction: (B, K, 3) relative points.
        batch: Batch with ``relative``.

    Returns:
        Scalar loss.
    """
    return F.l1_loss(prediction, batch["relative"])


def build_backbone(config: dict, strides: tuple[int, ...]) -> TimmBackbone:
    """The common timm feature extractor.

    Args:
        config: Run configuration (backbone name, pretrained flag).
        strides: Feature reductions the method needs.

    Returns:
        Backbone wrapper.
    """
    return TimmBackbone(config["backbone"], pretrained=config["pretrained"], strides=strides)


class PointModel(nn.Module, ABC):
    """Base class: forward(batch) -> outputs, compute_loss -> losses."""

    #: Set by lifting models that read 2D points instead of images.
    needs_images = True
    #: "3d" models are scored by MPJPE; the 2D stage S0 sets "2d".
    task = "3d"

    def __init__(self, schema: PointSchema) -> None:
        """Remember the point definition.

        Args:
            schema: Point definition.
        """
        super().__init__()
        self.schema = schema
        self.num_points = schema.num_points

    @abstractmethod
    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Predict points for one batch.

        Args:
            batch: Dataset batch on the model's device.

        Returns:
            Outputs including ``relative`` (B, K, 3).
        """

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Default objective: L1 on relative points.

        Args:
            output: Forward outputs.
            batch: Dataset batch.

        Returns:
            Named losses with ``total``.
        """
        loss = relative_l1(output["relative"], batch)
        return {"relative_l1": loss, "total": loss}

    # Hooks the training loop calls for every model; most models keep the
    # defaults, the methods that need them override.

    def fit_statistics(self, data: dict) -> None:
        """Set statistics from the whole training set before training.

        Args:
            data: Stacked training arrays keyed like the dataset items
                (coordinates, relative, inside, smpl_pose, smpl_betas, ...).
        """

    def optim_parameters(self) -> list[nn.Parameter]:
        """Parameters for the main optimizer (all trainable by default).

        Returns:
            Parameter list.
        """
        return [p for p in self.parameters() if p.requires_grad]

    def update_state(self) -> None:
        """Called once per optimizer step (step-based schedules)."""

    def after_optimizer_step(self, output: dict) -> dict[str, float]:
        """Extra update after the main step (e.g. a discriminator).

        Args:
            output: Forward outputs of this step.

        Returns:
            Values to log.
        """
        return {}
