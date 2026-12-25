"""Expected localization quality and point-attribute supervision."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from ..interfaces import KeypointOutput, PointTargets
from ..postprocess.probability import calibration_coordinates
from .base import KeypointCriterion
from .common import point_targets


def oks_targets(
    coordinates: torch.Tensor,
    known: torch.Tensor,
    shape: tuple[int, int],
    input_size: tuple[int, int],
    sigmas: tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate point-similarity targets in response-map coordinates.

    Args:
        coordinates: Normalized pixel-center target positions.
        known: Mask of points with registered target coordinates.
        shape: Target response-map height and width.
        input_size: Input image height and width.
        sigmas: Dataset-specific localization tolerance per point.

    Returns:
        Similarity maps and masks identifying nonempty known-point channels.
    """
    height, width = shape
    pixels = (
        coordinates * coordinates.new_tensor([input_size[1], input_size[0]])
        - 0.5
    )
    scales = [
        (width - 1) / (input_size[1] - 1),
        (height - 1) / (input_size[0] - 1),
    ]
    centers = pixels * pixels.new_tensor(scales)
    tolerance = coordinates.new_tensor(sigmas) * 2
    variance = (
        tolerance.square() * math.sqrt(height / 1.25 * width / 1.25) * 2
    ).clamp(0.55, 3)
    vertical = torch.arange(height, device=centers.device)
    horizontal = torch.arange(width, device=centers.device)
    rows, columns = torch.meshgrid(vertical, horizontal, indexing="ij")
    dx = columns - centers[..., 0, None, None]
    dy = rows - centers[..., 1, None, None]
    squared = dx.square() + dy.square()
    similarity = (-squared / (2 * variance[None, :, None, None])).exp()
    similarity = similarity * known[..., None, None]
    return similarity, (similarity.amax(dim=(-2, -1)) > 0) & known


def expected_oks_loss(
    probabilities: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Average expected point error together with a spatial smoothness term.

    Args:
        probabilities: Batch-by-point spatial probability distributions.
        target: Matching per-pixel point-similarity targets.
        weight: Nonempty known-point channel mask.

    Returns:
        Per-pixel mean expected-error and squared-Sobel-gradient objective.
    """
    height, width = probabilities.shape[-2:]
    spatial = probabilities.reshape(-1, 1, height, width)
    horizontal = probabilities.new_tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
    dx = F.conv2d(spatial, horizontal[None, None], padding=1)
    dy = F.conv2d(spatial, horizontal.T[None, None], padding=1)
    smoothness = (dx.square() + dy.square()).reshape_as(probabilities)
    objective = 0.05 * smoothness + 0.95 * probabilities * (1 - target)
    return (objective * weight[..., None, None]).mean()


def _visibility_weights(
    batch: PointTargets, valid: torch.Tensor
) -> torch.Tensor:
    """Balance labeled visible/occluded points across the batch.

    Args:
        batch: Target visibility and coordinate-availability masks.
        valid: Coordinate-loss eligibility mask.

    Returns:
        Balanced weights with their smallest positive value set to one.
    """
    hidden = ~batch["visible"] & batch["known"]
    visible = batch["visible"] & batch["known"]
    weights = valid.float()
    weights[hidden] = 1 / (hidden.sum() + 1e-10)
    weights[visible] = 1 / (visible.sum() + 1e-10)
    positive = weights > 0
    return weights / weights[positive].min() if positive.any() else weights


class ProbabilityMapLoss(KeypointCriterion):
    """Supervise point distributions and detached attributes."""

    def __init__(
        self,
        input_size: tuple[int, int],
        schema_sigmas: tuple[float, ...] | None = None,
    ) -> None:
        """Configure image coordinates and dataset localization tolerances.

        Args:
            input_size: Model input height and width.
            schema_sigmas: Optional dataset-defined point tolerances.
        """
        super().__init__()
        self.input_size = input_size
        self.sigmas = schema_sigmas

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Evaluate attribute objectives in the configured reduction order.

        Args:
            output: Point distributions and detached attribute predictions.
            batch: Common point coordinates, availability and visibility masks.

        Returns:
            Five named scalar objectives and their ordered sum.
        """
        coordinates, eligible = point_targets(batch)
        probabilities = output["probabilities"].float()
        tolerances = tuple(self.sigmas or (0.05,) * probabilities.shape[1])
        target, weight = oks_targets(
            coordinates.float(),
            batch["known"],
            probabilities.shape[-2:],
            self.input_size,
            tolerances,
        )
        attributes = output["reference_outputs"]
        presence = attributes["presence"].float()
        visibility = attributes["visibility"].float()
        quality = attributes["quality"].float()
        error = attributes["error"].float()
        visibility_weights = _visibility_weights(batch, eligible)
        with torch.no_grad():
            expected_positions = calibration_coordinates(
                target, self.input_size
            )
            predicted_positions = calibration_coordinates(
                probabilities, self.input_size
            )
            distance = (
                (predicted_positions - expected_positions).square().sum(dim=-1)
            )
            variance = (quality.new_tensor(tolerances) * 2).square()
            height, width = probabilities.shape[-2:]
            calibrated = (
                -distance / variance / (height * width * 0.53) / 2
            ).exp()
            calibrated = calibrated * eligible
        point = expected_oks_loss(probabilities, target, weight)
        existence = F.binary_cross_entropy(
            presence, batch["inside"].float(), reduction="none"
        )
        visible = F.binary_cross_entropy(
            visibility, batch["visible"].float(), reduction="none"
        )
        components = {
            "point": point,
            "presence": (existence * batch["known"]).mean(),
            "visibility": (visible * visibility_weights).mean(),
            "quality": F.mse_loss(quality * eligible, calibrated * eligible),
            "error": F.smooth_l1_loss(
                error.log1p() * eligible, torch.zeros_like(error)
            ),
        }
        return {**components, "total": sum(components.values())}
