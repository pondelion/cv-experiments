"""P2: MeTRo metric-scale volumetric heatmaps (official: isarandi/metrabs).

The deepest backbone map (stride 32) gets one 1x1 convolution with
depth x K channels. Each point's (H, W, depth) volume is a single softmax;
its expected position, scaled by a fixed metric box (2.2 m for people),
is the point's relative 3D position. Because x, y and z are all metric,
points outside the image are still representable. The box size is a
schema-level setting: a different object category needs its own size.
Shapes: B batch, K points, D depth bins, H x W map.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..schema import PointSchema
from .base import PointModel, build_backbone, to_relative


def decode_volume(logits: torch.Tensor) -> torch.Tensor:
    """Soft-argmax over a joint (H, W, D) volume, coordinates in [0, 1].

    Matches the official ``soft_argmax``: one softmax over all cells, then
    the expectation of ``linspace(0, 1, n)`` along each axis.

    Args:
        logits: (B, K, D, H, W) scores.

    Returns:
        (B, K, 3) expected (x, y, z) in [0, 1].
    """
    b, k, d, h, w = logits.shape
    prob = rearrange(logits.float(), "b k d h w -> b k (d h w)").softmax(-1)
    prob = rearrange(prob, "b k (d h w) -> b k d h w", d=d, h=h, w=w)
    axes = [torch.linspace(0, 1, n, device=logits.device) for n in (w, h, d)]
    x = torch.einsum("bkw,w->bk", prob.sum((2, 3)), axes[0])
    y = torch.einsum("bkh,h->bk", prob.sum((2, 4)), axes[1])
    z = torch.einsum("bkd,d->bk", prob.sum((3, 4)), axes[2])
    return torch.stack((x, y, z), -1)


def heatmap_to_metric(
    coords: torch.Tensor, proc_side: int, stride: int, box_size: float, centered: bool = True
) -> torch.Tensor:
    """Official ``heatmap_to_metric``: [0, 1] volume coordinates -> meters.

    x and y first become input pixels of the receptive-field centers
    (0 .. last center, shifted by half a stride), then are scaled by
    box / proc_side; z is scaled by the box directly.

    Args:
        coords: (B, K, 3) in [0, 1].
        proc_side: Input side in pixels.
        stride: Backbone stride of the map.
        box_size: Metric side of the volume (m).
        centered: Add half a stride (official ``centered_stride``).

    Returns:
        (B, K, 3) meters (up to translation).
    """
    last_pixel = proc_side - 1
    last_center = last_pixel - (last_pixel % stride)
    xy = coords[..., :2] * last_center + (stride // 2 if centered else 0)
    return torch.cat((xy * box_size / proc_side, coords[..., 2:] * box_size), -1)


class MetricVolume(PointModel):
    """MeTRo head on the common backbone, trained with the official L1."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone and the single 1x1 output convolution.

        Args:
            schema: Point definition.
            config: Run configuration (depth, box_size_m, input_size).
        """
        super().__init__(schema)
        self.backbone = build_backbone(config, (32,))
        self.depth = config.get("depth", 8)
        self.box_size = config.get("box_size_m", 2.2)
        self.proc_side = config["input_size"][0]
        if config["input_size"][0] != config["input_size"][1]:
            raise ValueError("MeTRo uses square crops")
        self.conv_final = nn.Conv2d(self.backbone.channels[0], self.depth * self.num_points, 1)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Decode every point's volume.

        Args:
            batch: Batch with images.

        Returns:
            relative (B, K, 3) and the official mean-centered ``mean_relative``.
        """
        logits = self.conv_final(self.backbone(batch["images"])[0])
        logits = rearrange(logits, "b (d k) h w -> b k d h w", k=self.num_points)
        points = heatmap_to_metric(decode_volume(logits), self.proc_side, 32, self.box_size)
        return {
            "relative": to_relative(points, self.schema),
            "mean_relative": points - points.mean(1, keepdim=True),
        }

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Official ``loss3d``: L1 of mean-centered poses (m).

        Args:
            output: Forward outputs.
            batch: Dataset batch.

        Returns:
            Named losses.
        """
        true = batch["relative"] - batch["relative"].mean(1, keepdim=True)
        loss = F.l1_loss(output["mean_relative"], true)
        return {"loss3d": loss, "total": loss}
