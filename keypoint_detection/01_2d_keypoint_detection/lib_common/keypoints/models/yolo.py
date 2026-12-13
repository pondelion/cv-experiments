"""YOLO26-derived dense pose model implemented from the paper design."""

from __future__ import annotations

import copy

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .blocks.decoders import conv_block
from .blocks.yolo import YoloPyramid


class DensePoseHead(nn.Module):
    """Predict dense boxes, points, visibility, and uncertainty."""

    def __init__(self, width: int, num_keypoints: int) -> None:
        """Create decoupled prediction branches without distribution bins.

        Args:
            width: Neck feature width.
            num_keypoints: Dataset-defined point count.
        """
        super().__init__()
        self.num_keypoints = num_keypoints
        self.box = nn.ModuleList(
            [
                nn.Sequential(conv_block(width, width), nn.Conv2d(width, 4, 1))
                for _ in range(3)
            ]
        )
        self.objectness = nn.ModuleList(
            [
                nn.Sequential(conv_block(width, width), nn.Conv2d(width, 1, 1))
                for _ in range(3)
            ]
        )
        self.points = nn.ModuleList(
            [
                nn.Sequential(
                    conv_block(width, width),
                    nn.Conv2d(width, num_keypoints * 5, 1),
                )
                for _ in range(3)
            ]
        )
        for branch in self.box:
            nn.init.constant_(branch[-1].bias, 1)
        for branch in self.objectness:
            nn.init.constant_(branch[-1].bias, -4)

    def forward(self, features: list[torch.Tensor]) -> KeypointOutput:
        """Decode dense predictions in normalized image coordinates.

        Args:
            features: Maps at stride 8/16/32.

        Returns:
            All spatial candidates and normalized anchor metadata.
        """
        boxes, coordinates, objects, visibility, scales, anchors, strides = (
            [] for _ in range(7)
        )
        for i, feature in enumerate(features):
            b, _, h, w = feature.shape
            yy, xx = torch.meshgrid(
                torch.arange(h, device=feature.device),
                torch.arange(w, device=feature.device),
                indexing="ij",
            )
            center = torch.stack((xx + 0.5, yy + 0.5), -1).reshape(-1, 2)
            normalizer = feature.new_tensor([w, h])
            distance = self.box[i](feature).flatten(2).transpose(1, 2)
            # Linear distances permit a tiny GT box whose center lies outside
            # its selected anchor. Width/height alone must remain positive.
            box_center = (
                center + (distance[..., 2:] - distance[..., :2]) / 2
            ) / normalizer
            box_size = (distance[..., :2] + distance[..., 2:]).clamp_min(
                1e-4
            ) / normalizer
            boxes.append(torch.cat((box_center, box_size), -1))
            values = (
                self.points[i](feature)
                .reshape(b, self.num_keypoints, 5, h * w)
                .permute(0, 3, 1, 2)
            )
            coordinates.append(
                (values[..., :2] + center[None, :, None]) / normalizer
            )
            visibility.append(values[..., 2])
            scales.append(values[..., 3:].sigmoid().clamp_min(1e-4))
            objects.append(self.objectness[i](feature).flatten(1))
            anchors.append(center / normalizer)
            strides.append(normalizer.reciprocal().expand(h * w, 2))
        visibility_logits = torch.cat(visibility, 1)
        return {
            "coordinates": torch.cat(coordinates, 1),
            "confidence": visibility_logits.sigmoid(),
            "boxes": torch.cat(boxes, 1),
            "object_logits": torch.cat(objects, 1),
            "visibility_logits": visibility_logits,
            "scales": torch.cat(scales, 1),
            "anchors": torch.cat(anchors),
            "anchor_strides": torch.cat(strides),
        }


class YoloKeypointModel(KeypointModel):
    """Use dual one-to-many/one-to-one heads and NMS-free inference."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        max_detections: int = 100,
    ) -> None:
        """Build a shared neck and two independently trained dense heads.

        Args:
            backbone: Configurable timm feature extractor.
            channels: Backbone feature metadata.
            num_keypoints: Arbitrary point count.
            width: Shared neck/head width.
            max_detections: Maximum one-to-one outputs retained at inference.
        """
        super().__init__()
        self.backbone = backbone
        self.neck = YoloPyramid(channels, width)
        self.one_to_many = DensePoseHead(width, num_keypoints)
        self.one_to_one = copy.deepcopy(self.one_to_many)
        self.max_detections = max_detections

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict whole-image objects and their keypoints.

        Args:
            images: Normalized whole-image tensors.
            masks: Unused optional mask.

        Returns:
            Dense training branches or score-ranked NMS-free detections.
        """
        features = self.neck(self.backbone(images))
        output = self.one_to_one([f.detach() for f in features])
        if self.training:
            output["one_to_many"] = self.one_to_many(features)
            return output
        score, index = (
            output["object_logits"]
            .sigmoid()
            .topk(
                min(self.max_detections, output["object_logits"].shape[1]),
                dim=1,
            )
        )
        result = {}
        for name in (
            "coordinates",
            "confidence",
            "boxes",
            "object_logits",
            "visibility_logits",
            "scales",
        ):
            value = output[name]
            selector = index.reshape(
                *index.shape, *([1] * (value.ndim - 2))
            ).expand(-1, -1, *value.shape[2:])
            result[name] = value.gather(1, selector)
        result["instance_scores"] = score
        return result
