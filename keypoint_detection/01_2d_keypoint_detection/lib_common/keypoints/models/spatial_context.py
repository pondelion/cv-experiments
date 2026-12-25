"""Torch translation of the author's hand-X-ray SpatialConfiguration-Net."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..interfaces import KeypointOutput
from .base import KeypointModel


def linear_upsample_cropped(
    values: torch.Tensor, factor: int = 8
) -> torch.Tensor:
    """Match the author's fixed linear transposed convolution and center crop.

    Args:
        values: Coarse BxKxHxW configuration maps.
        factor: Upsampling factor, public default eight.

    Returns:
        Maps with each spatial dimension multiplied by factor. The border uses
        zero extension, which differs from interpolate's edge replication.
    """
    size = factor * 2 - factor % 2
    center = (factor * 2 - 1 - factor % 2) / 2
    axis = (
        1
        - ((torch.arange(size, device=values.device) - center) / factor).abs()
    ).clamp_min(0)
    kernel = (axis[:, None] * axis[None]).to(values)
    kernel = kernel.expand(values.shape[1], 1, size, size)
    return F.conv_transpose2d(
        values,
        kernel,
        stride=factor,
        padding=(size - factor) // 2,
        groups=values.shape[1],
    )


class SpatialContextModel(KeypointModel):
    """Use local 5x5 layers and each point's other-point 15x15 context."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        heatmap_activation: str = "identity",
    ) -> None:
        """Connect the public local/context network to timm fine features.

        Args:
            backbone: Common feature extractor replacing the image encoder.
            channels: Extractor channel widths.
            num_keypoints: Dataset point count, at least two.
            width: Public local feature width, default 128.
            heatmap_activation: Common score adapter, normally identity.

        Raises:
            ValueError: A single point cannot use an other-point context.
        """
        super().__init__()
        if num_keypoints < 2:
            raise ValueError("SCN other-point context requires two labels")
        self.backbone = backbone
        self.activation = heatmap_activation
        blocks = []
        source = channels[0]
        for _ in range(3):
            layer = nn.Conv2d(source, width, 5, padding=2)
            std = math.sqrt(2 / (source * 25)) / 0.8796256610342398
            nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(layer.bias)
            blocks.extend((layer, nn.ReLU()))
            source = width
        self.local = nn.Sequential(*blocks)
        self.head = nn.Conv2d(width, num_keypoints, 5, padding=2)
        self.context = nn.ModuleList(
            nn.Conv2d(num_keypoints - 1, 1, 15, padding=7)
            for _ in range(num_keypoints)
        )
        for layer in [self.head, *self.context]:
            nn.init.trunc_normal_(
                layer.weight, std=0.0001, a=-0.0002, b=0.0002
            )
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        images: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> KeypointOutput:
        """Multiply public local appearance and spatial-configuration maps.

        Args:
            images: Common normalized input images.
            masks: Unused optional mask.

        Returns:
            Heatmaps, local/context branches, and common point predictions.
        """
        local = self.head(self.local(self.backbone(images)[0]))
        coarse = F.avg_pool2d(local, 8, stride=8)
        maps = []
        for i, layer in enumerate(self.context):
            others = torch.cat((coarse[:, :i], coarse[:, i + 1 :]), 1)
            maps.append(layer(others))
        context = linear_upsample_cropped(torch.cat(maps, 1))
        maps = local * context
        height, width = maps.shape[-2:]
        confidence, index = maps.float().flatten(2).max(-1)
        x, y = index % width, index // width
        flat = maps.float().flatten(2)
        center = confidence
        shifts = []
        for coordinate, stride, limit in ((x, 1, width), (y, width, height)):
            before = flat.gather(
                -1, (index - stride).clamp(0, height * width - 1)[..., None]
            ).squeeze(-1)
            after = flat.gather(
                -1, (index + stride).clamp(0, height * width - 1)[..., None]
            ).squeeze(-1)
            denominator = before - 2 * center + after
            eligible = (
                (coordinate > 0)
                & (coordinate < limit - 1)
                & (denominator != 0)
            )
            safe = torch.where(
                eligible, denominator, torch.ones_like(denominator)
            )
            shifts.append(
                torch.where(eligible, 0.5 * (before - after) / safe, 0)
            )
        positions = torch.stack((x + shifts[0], y + shifts[1]), -1)
        ih, iw = images.shape[-2:]
        coordinates = positions / positions.new_tensor([width, height])
        coordinates = coordinates + coordinates.new_tensor(
            [0.5 / iw, 0.5 / ih]
        )
        confidence = confidence.clamp(0, 1)
        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "heatmaps": maps,
            "auxiliary_heatmaps": local,
        }
