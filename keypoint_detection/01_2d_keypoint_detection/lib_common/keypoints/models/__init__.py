"""Complete-model construction over configurable timm features."""

from __future__ import annotations

from torch import nn

from ..interfaces import MODEL_NAMES
from .backbones import TimmBackbone
from .base import KeypointModel
from .dark import DarkKeypointModel
from .dsnt import DSNTKeypointModel
from .graph import GraphKeypointModel
from .heatmap import HeatmapModel
from .instances import InstanceQueryModel
from .integral import IntegralKeypointModel
from .offset import OffsetKeypointModel
from .probability import ProbabilityMapModel
from .regression import CoordinateRegressionModel
from .simcc import SimCCModel
from .spatial_context import SpatialContextModel
from .spatial_regression import SpatialRegressionModel
from .teacher_reviewer import MultiLevelModel, TeacherReviewerModel
from .yolo import YoloKeypointModel


def build_model(
    name: str,
    num_keypoints: int,
    input_size: tuple[int, int] = (256, 192),
    width: int = 128,
    pretrained: bool = False,
    frozen_backbone: bool = False,
    backbone: nn.Module | None = None,
    channels: tuple[int, ...] | None = None,
    backbone_name: str | None = None,
    target: str = "gaussian",
    edges: tuple[tuple[int, int], ...] = (),
    num_queries: int = 100,
    decode_radius: float = 0.05,
) -> KeypointModel:
    """Build an architecture from configured or injected image features.

    Args:
        name: Registered architecture name.
        num_keypoints: Number of dataset-specific point labels.
        input_size: Input height and width.
        width: Head width, divisible by eight.
        pretrained: Explicitly allow ImageNet weight loading.
        frozen_backbone: Freeze backbone parameters and batch statistics.
        backbone: Optional injected extractor for tiny CPU component tests.
        channels: Feature widths required for an injected test extractor.
        backbone_name: timm identifier when no feature extractor is injected.
        target: Spatial target type, used to interpret map confidence.
        edges: Dataset-defined graph edges.
        num_queries: Maximum objects predicted by the full-image set model.
        decode_radius: Normalized probabilistic decode radius.

    Returns:
        Complete keypoint model.

    Raises:
        ValueError: Model name or structural dimensions are invalid.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown architecture: {name}")
    if num_keypoints < 1 or width < 8 or width % 8 or min(input_size) < 16:
        raise ValueError("Invalid point count, width, or input dimensions")
    if target not in ("gaussian", "disk"):
        raise ValueError("Unsupported spatial target")
    if backbone is None:
        if not backbone_name:
            raise ValueError("Provide backbone_name or an injected backbone")
        backbone = TimmBackbone(
            backbone_name, pretrained=pretrained, frozen=frozen_backbone
        )
        channels = backbone.channels
    elif channels is None:
        raise ValueError(
            "Injected backbones must declare their feature channels"
        )
    if name in ("simcc", "simcc_plain"):
        return SimCCModel(
            backbone,
            channels,
            num_keypoints,
            input_size,
            width,
            mix_tokens=name == "simcc",
        )
    if name == "yolo26":
        return YoloKeypointModel(
            backbone,
            channels,
            num_keypoints,
            width,
            max_detections=num_queries,
        )
    if name == "instances":
        return InstanceQueryModel(
            backbone, channels, num_keypoints, width, queries=num_queries
        )
    if name == "graph":
        return GraphKeypointModel(
            backbone, channels, num_keypoints, width, edges
        )
    constructors = {
        "offset": OffsetKeypointModel,
        "spatial_regression": SpatialRegressionModel,
        "dark": DarkKeypointModel,
        "structured": HeatmapModel,
        "dsnt": DSNTKeypointModel,
        "teacher_reviewer": TeacherReviewerModel,
        "multilevel": MultiLevelModel,
    }
    if name in constructors:
        return constructors[name](backbone, channels, num_keypoints, width)
    if name in ("coordinate_regression", "rle"):
        return CoordinateRegressionModel(
            backbone, channels, num_keypoints, width
        )
    if name in ("probability", "mask_probability"):
        return ProbabilityMapModel(
            backbone,
            channels,
            num_keypoints,
            width,
            mask_condition=name == "mask_probability",
            decode_radius=decode_radius,
        )
    if name == "spatial_context":
        return SpatialContextModel(
            backbone,
            channels,
            num_keypoints,
            width,
            heatmap_activation="sigmoid" if target == "disk" else "identity",
        )
    if name == "integral":
        return IntegralKeypointModel(
            backbone,
            channels,
            num_keypoints,
            width,
            heatmap_activation="sigmoid" if target == "disk" else "identity",
        )
    return HeatmapModel(
        backbone,
        channels,
        num_keypoints,
        width,
        decoder={"deconv_heatmap": "deconv", "plain_heatmap": "plain"}.get(
            name, "unet"
        ),
        heatmap_activation="sigmoid" if target == "disk" else "identity",
    )


__all__ = ["MODEL_NAMES", "KeypointModel", "build_model"]
