"""Object-query to point-query expansion for full-image keypoint sets."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel


class InstanceQueryModel(KeypointModel):
    """Detect object boxes, then expand each object into point-box queries."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        queries: int = 100,
    ) -> None:
        """Build two explicit query decoding stages.

        Args:
            backbone: Common image feature extractor.
            channels: Backbone channel metadata.
            num_keypoints: Number of point labels per object.
            width: Attention and query width.
            queries: Maximum predicted objects per image.
        """
        super().__init__()
        self.backbone = backbone
        self.projections = nn.ModuleList(
            [nn.Conv2d(c, width, 1) for c in channels]
        )
        self.position = nn.Linear(2, width)
        self.levels = nn.Parameter(torch.randn(len(channels), width) * 0.02)
        self.queries = nn.Embedding(queries, width)
        self.points = nn.Embedding(num_keypoints, width)
        self.object_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width, 4, width * 4, dropout=0, batch_first=True
            ),
            2,
        )
        self.point_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width, 4, width * 4, dropout=0, batch_first=True
            ),
            2,
        )
        self.box_head = nn.Linear(width, 4)
        self.box_embedding = nn.Linear(4, width)
        self.object_head = nn.Linear(width, 1)
        self.point_box_head = nn.Linear(width, 4)
        self.visibility_head = nn.Linear(width, 1)

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict object boxes and their point boxes from the whole image.

        Args:
            images: Bx3xHxW full-image tensors.
            masks: Unused optional mask.

        Returns:
            BxQxK coordinates and confidence, object and point boxes/logits.
        """
        memory = []
        for i, (projection, feature) in enumerate(
            zip(self.projections, self.backbone(images))
        ):
            feature = projection(feature)
            # Bound global-attention tokens without changing image coverage.
            h, w = min(feature.shape[-2], 16), min(feature.shape[-1], 12)
            feature = F.adaptive_avg_pool2d(feature, (h, w))
            yy, xx = torch.meshgrid(
                (torch.arange(h, device=images.device) + 0.5) / h,
                (torch.arange(w, device=images.device) + 0.5) / w,
                indexing="ij",
            )
            position = self.position(torch.stack((xx, yy), -1).flatten(0, 1))
            memory.append(
                feature.flatten(2).transpose(1, 2) + position + self.levels[i]
            )
        memory = torch.cat(memory, 1)
        objects = self.object_decoder(
            self.queries.weight[None].expand(images.shape[0], -1, -1), memory
        )
        boxes = self.box_head(objects).sigmoid()
        logits = self.object_head(objects).squeeze(-1)
        point_tokens = objects[:, :, None] + self.points.weight[None, None]
        point_tokens = point_tokens + self.box_embedding(boxes)[:, :, None]
        # Include each object token during the point stage for global/local
        # interaction, while keeping object ownership explicit in the shape.
        groups = torch.cat((objects[:, :, None], point_tokens), 2)
        decoded = self.point_decoder(groups.flatten(1, 2), memory)
        decoded = decoded.reshape_as(groups)[:, :, 1:]
        point_boxes = self.point_box_head(decoded).sigmoid()
        coordinates = (
            boxes[:, :, None, :2]
            + (point_boxes[..., :2] - 0.5) * boxes[:, :, None, 2:]
        )
        point_boxes = torch.cat(
            (coordinates, point_boxes[..., 2:] * boxes[:, :, None, 2:]), -1
        )
        visibility = self.visibility_head(decoded).squeeze(-1)
        return {
            "coordinates": coordinates,
            "confidence": visibility.sigmoid(),
            "boxes": boxes,
            "object_logits": logits,
            "point_boxes": point_boxes,
            "visibility_logits": visibility,
        }
