"""Build representation-specific training objectives."""

from __future__ import annotations

from .base import KeypointCriterion
from .coordinate import LaplaceCoordinateLoss
from .dsnt import DSNTLoss
from .edpose import EDPoseLoss
from .heatmap import BinaryRegionLoss, GaussianHeatmapLoss
from .integral import IntegralCoordinateLoss
from .integral_reference import IntegralReferenceLoss
from .msra import MSRAHeatmapLoss
from .multilevel import MultiLevelLoss
from .offset import OffsetLoss
from .probability import ProbabilityMapLoss
from .rle import RLELoss
from .simcc import CoordinateClassificationLoss
from .spatial_context import SpatialContextLoss
from .spatial_regression import SpatialRegressionLoss
from .structured import StructuredHeatmapLoss
from .teacher_reviewer import TeacherReviewerLoss
from .yolo import YoloPoseLoss


def build_loss(
    model: str,
    input_size: tuple[int, int],
    target: str = "gaussian",
    sigma_pixels: float = 4.0,
    coordinate_weight: float = 1.0,
    expected_risk_weight: float = 1.0,
    schema_sigmas: tuple[float, ...] | None = None,
    schema_edges: tuple[tuple[int, int], ...] = (),
    schema_rle_weights: tuple[float, ...] | None = None,
) -> KeypointCriterion:
    """Select the objective once from the architecture configuration.

    Args:
        model: Registered architecture name.
        schema_edges: Dataset-specific annotation graph for contour losses.
        schema_rle_weights: Dataset-specific YOLO residual weights.
        schema_sigmas: Dataset-specific tolerances for detection-aware losses.
        input_size: Model input height/width.
        target: gaussian for MSE or disk for binary spatial supervision.
        sigma_pixels: Standard deviation or disk radius in input pixels.
        coordinate_weight: Weight of integral-coordinate supervision.
        expected_risk_weight: Weight of probability-map expected risk.

    Returns:
        Representation-specific loss module.

    Raises:
        ValueError: Architecture, target, or scalar settings are unsupported.
    """
    if (
        sigma_pixels <= 0
        or min(input_size) <= 0
        or min(coordinate_weight, expected_risk_weight) < 0
    ):
        raise ValueError("Invalid loss dimensions or weights")
    if target not in ("gaussian", "disk"):
        raise ValueError("Unsupported spatial target")
    sigma_xy = (sigma_pixels / input_size[1], sigma_pixels / input_size[0])
    if model in ("deconv_heatmap", "dark"):
        return MSRAHeatmapLoss(input_size, sigma_pixels, model == "dark")
    if model == "integral":
        return IntegralReferenceLoss()

    constructors = {
        "spatial_context": lambda: SpatialContextLoss(sigma_xy, input_size),
        "offset": lambda: OffsetLoss(sigma_xy),
        "dsnt": DSNTLoss,
        "rle": RLELoss,
        "yolo26": lambda: YoloPoseLoss(
            input_size, schema_sigmas, schema_rle_weights
        ),
        "spatial_regression": lambda: SpatialRegressionLoss(input_size),
        "structured": lambda: StructuredHeatmapLoss(
            sigma_xy, input_size, schema_edges
        ),
        "instances": lambda: EDPoseLoss(input_size, schema_sigmas),
        "teacher_reviewer": lambda: TeacherReviewerLoss(sigma_xy, input_size),
        "multilevel": lambda: MultiLevelLoss(input_size, sigma_pixels),
    }
    if model in constructors:
        return constructors[model]()
    if model in ("simcc", "simcc_plain"):
        return CoordinateClassificationLoss(input_size, model == "simcc")
    if model in ("probability", "mask_probability"):
        return ProbabilityMapLoss(input_size, schema_sigmas)
    if model == "coordinate_regression":
        return LaplaceCoordinateLoss()
    spatial_loss = (
        GaussianHeatmapLoss(sigma_xy)
        if target == "gaussian"
        else BinaryRegionLoss(sigma_xy)
    )
    if model in ("graph", "dkd"):
        return IntegralCoordinateLoss(spatial_loss, coordinate_weight)
    if model in (
        "deconv_heatmap",
        "unet_heatmap",
        "spatial_context",
        "plain_heatmap",
        "dark",
    ):
        return spatial_loss
    raise ValueError(f"Unknown architecture: {model}")
