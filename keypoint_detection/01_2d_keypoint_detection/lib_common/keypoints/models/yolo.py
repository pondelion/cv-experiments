"""YOLO26-style one-stage multi-person pose model on a common backbone.

backbone -> :class:`Yolo26Neck` -> :class:`Pose26Head`. Training returns the
decoded outputs of both head branches plus the raw head outputs for the loss;
inference keeps the ``max_detections`` highest-scoring anchors of the
one-to-one branch (no NMS).

Shapes: B = batch, A = anchors, Q = kept detections, K = points.
Coordinates are normalized to [0, 1] with the pixel-center convention
(pixel i covers [i, i + 1), so a pixel index p maps to (p + 0.5) / size).
"""

from __future__ import annotations

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .yolo26.geometry import corners_to_center, distances_to_boxes
from .yolo26.head import Pose26Head, rename_reference_keys
from .yolo26.neck import Yolo26Neck


class YoloKeypointModel(KeypointModel):
    """Backbone + YOLO26 neck + YOLO26 pose head."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 256,
        max_detections: int = 300,
    ):
        """Create the model.

        Args:
            backbone: Module returning a list of feature maps (last three at strides 8, 16, 32).
            channels: Channels of the backbone maps.
            num_keypoints: Points per person K.
            width: Neck width of the stride-8 level.
            max_detections: Detections kept at inference.
        """
        super().__init__()
        self.backbone = backbone
        self.neck = Yolo26Neck(channels, width)
        self.head = Pose26Head(self.neck.channels, num_keypoints)
        self.max_detections = max_detections
        # YOLO normalization settings, applied to every BatchNorm including the backbone's.
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps, module.momentum = 1e-3, 0.03
            elif isinstance(module, (nn.ReLU, nn.ReLU6, nn.SiLU, nn.Hardswish)):
                module.inplace = True
        self._register_load_state_dict_pre_hook(self._rename_legacy_keys)

    def _rename_legacy_keys(self, state: dict, prefix: str, *args) -> None:
        """Rename checkpoint keys of the earlier module layout (runs before 2026-12-25) in place.

        Neck parameters were registered in the same order with other names, so
        they are matched by position (checking shapes); head names are mapped.
        """
        if prefix + "head.cv2.0.0.conv.weight" not in state:
            return
        old_neck = [key for key in state if key.startswith(prefix + "neck.")]
        new_neck = self.neck.state_dict()
        if len(old_neck) != len(new_neck):
            raise ValueError("Unexpected neck layout in checkpoint")
        for old, (new, value) in zip(old_neck, new_neck.items()):
            if state[old].shape != value.shape:
                raise ValueError(f"Cannot map {old} to neck.{new}")
            state[prefix + "neck." + new] = state.pop(old)
        rename_reference_keys(state, prefix + "head.")

    @staticmethod
    def decode(raw: dict[str, torch.Tensor], head_output: dict) -> KeypointOutput:
        """Turn raw branch outputs into normalized boxes, points, and scores.

        Args:
            raw: One branch's raw outputs (see :class:`PoseBranch`).
            head_output: Head output with anchor ``points``, ``anchor_strides``, ``image_size``.

        Returns:
            coordinates (B, A, K, 2), confidence (B, A, K), boxes (B, A, 4)
            normalized centers/sizes, object_logits and instance_scores (B, A).
        """
        height, width = head_output["image_size"]
        points, strides = head_output["points"], head_output["anchor_strides"]  # (A, 2), (A, 1)
        size = raw["boxes"].new_tensor([width, height])
        boxes = corners_to_center(distances_to_boxes(raw["boxes"], points)) * strides  # (B, A, 4) pixels
        xy = (raw["points"][..., :2] + points[:, None]) * strides[:, None]  # (B, A, K, 2) pixels
        return {
            "coordinates": (xy + 0.5) / size,
            "confidence": raw["points"][..., 2].sigmoid(),
            "boxes": boxes / size.repeat(2),
            "object_logits": raw["scores"],
            "instance_scores": raw["scores"].sigmoid(),
        }

    def forward(self, images: torch.Tensor, masks: torch.Tensor | None = None) -> KeypointOutput:
        """Predict people.

        Args:
            images: (B, 3, H, W) normalized images.
            masks: Unused (kept for the common model interface).

        Returns:
            Training: decoded one-to-one outputs over all anchors, with
            ``one_to_many`` (decoded dense branch) and ``reference_outputs``
            (raw head output and the flow, for the loss).
            Inference: the Q highest-scoring one-to-one detections.
        """
        output = self.head(self.neck(self.backbone(images)))
        result = self.decode(output["one_to_one"], output)
        if self.training:
            result["one_to_many"] = self.decode(output["one_to_many"], output)
            result["reference_outputs"] = {**output, "flow": self.head.flow}
            return result
        scores = result["instance_scores"]
        top = scores.topk(min(self.max_detections, scores.shape[1]), dim=1).indices  # (B, Q)
        pick = lambda x: x.gather(1, top.reshape(*top.shape, *[1] * (x.ndim - 2)).expand(-1, -1, *x.shape[2:]))
        result = {key: pick(value) for key, value in result.items()}
        # Saturated scores are clamped as in the reference postprocessing.
        result["object_logits"] = torch.logit(result["instance_scores"].clamp(1e-7, 1 - 1e-7))
        return result
