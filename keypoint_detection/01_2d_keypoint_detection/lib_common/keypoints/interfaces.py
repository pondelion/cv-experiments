"""Shared tensor contracts; importing definitions never loads torch."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

if TYPE_CHECKING:
    from torch import Tensor

MODEL_NAMES = (
    "dkd",
    "deconv_heatmap",
    "unet_heatmap",
    "simcc",
    "spatial_context",
    "probability",
    "mask_probability",
    "integral",
    "coordinate_regression",
    "plain_heatmap",
    "offset",
    "graph",
    "simcc_plain",
    "dsnt",
    "rle",
    "structured",
    "dark",
    "instances",
    "teacher_reviewer",
    "multilevel",
    "spatial_regression",
    "yolo26",
)


OFFICIAL_MODELS = ("yolo26_official",)
FULL_IMAGE_MODELS = ("instances", "yolo26")


class KeypointOutput(TypedDict):
    """Common predictions plus representation-specific training tensors.

    Attributes:
        coordinates: BxKx2, or BxQxKx2 for full-image sets, normalized x/y.
        confidence: BxK point scores in [0, 1], not calibrated probabilities.
        one_to_many: Optional dense training branch with the same contract.
        anchors: Ax2 normalized dense grid centers.
        one_to_many: NotRequired[KeypointOutput]
    anchors: NotRequired[Tensor]
    anchor_strides: NotRequired[Tensor]
    instance_scores: NotRequired[Tensor]
    dense_coordinates: BxKx2xHxW grid-wise coordinate candidates.
        selection_logits: BxKxHxW grid-selection scores.
        offsets: Local BxKx2xHxW displacement fields.
        probabilities: Sparse BxKxHxW location distributions.
        boxes: BxQx4 normalized object center/size boxes.
        object_logits: BxQ object-presence logits.
        point_boxes: BxQxKx4 normalized point center/size boxes.
        auxiliary_heatmaps: Penultimate-stage BxKxHxW maps.
        peer_heatmaps: Second student spatial maps.
        peer_auxiliary: Second student auxiliary maps.
        teacher_heatmaps: Two detached weak-view student maps.
        reviewer_heatmaps: Two detached historical reviewer maps.
        dispersity: Optional BxK local score spatial dispersity.
        heatmaps: Optional BxKxHxW maps or spatial logits.
        x_logits: Optional x-coordinate class logits.
        y_logits: Optional y-coordinate class logits.
        scales: Optional positive BxKx2 coordinate scales.
        presence_logits: Optional existence-within-crop logits.
        visibility_logits: Optional visible-versus-occluded logits.
        quality_logits: Optional expected localization-quality logits.
    """

    reference_outputs: NotRequired[dict[str, Any]]
    reference_hidden_dim: NotRequired[int]
    reference_num_queries: NotRequired[int]
    dispersity: NotRequired[Tensor]
    coordinates: Tensor
    confidence: Tensor
    dense_coordinates: NotRequired[Tensor]
    selection_logits: NotRequired[Tensor]
    offsets: NotRequired[Tensor]
    probabilities: NotRequired[Tensor]
    boxes: NotRequired[Tensor]
    object_logits: NotRequired[Tensor]
    point_boxes: NotRequired[Tensor]
    auxiliary_heatmaps: NotRequired[Tensor]
    peer_heatmaps: NotRequired[Tensor]
    peer_auxiliary: NotRequired[Tensor]
    teacher_heatmaps: NotRequired[Tensor]
    reviewer_heatmaps: NotRequired[Tensor]
    heatmaps: NotRequired[Tensor]
    x_logits: NotRequired[Tensor]
    y_logits: NotRequired[Tensor]
    scales: NotRequired[Tensor]
    presence_logits: NotRequired[Tensor]
    visibility_logits: NotRequired[Tensor]
    quality_logits: NotRequired[Tensor]


class PointTargets(TypedDict):
    """Representation-independent targets supplied by a dataset adapter.

    Attributes:
        coordinates: BxKx2 normalized x/y coordinates; ignored if unknown.
        known: BxK mask indicating a coordinate label is available.
        inside: BxK mask indicating a coordinate lies inside the crop.
        visible: BxK mask distinguishing visible from occluded labeled points.
        tolerance: BxKx2 normalized location-error scales.
        labeled: Optional B mask for label-limited training.
        boxes: Optional BxMx4 normalized target object boxes.
        instance_valid: Optional BxM padding-validity mask.
    """

    coordinates: Tensor
    known: Tensor
    inside: Tensor
    visible: Tensor
    tolerance: Tensor
    labeled: NotRequired[Tensor]
    boxes: NotRequired[Tensor]
    instance_valid: NotRequired[Tensor]
