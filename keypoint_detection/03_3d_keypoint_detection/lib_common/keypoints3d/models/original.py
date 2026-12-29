"""Original baselines O1, O2, O4, O5 (image -> 3D points).

None of them reproduces a specific paper; they are the simple references
the paper-based methods are compared against. Shapes use B batch, K points,
C channels, H x W map size, N image tokens, D token width.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..schema import PointSchema
from ..shared2d import UNetDecoder
from .base import PointModel, build_backbone, relative_l1, to_relative


def mlp(sizes: list[int]) -> nn.Sequential:
    """Linear layers with GELU between them.

    Args:
        sizes: Input, hidden..., output widths.

    Returns:
        The network.
    """
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class DirectRegression(PointModel):
    """O1: global average of the deepest features -> MLP -> K x 3."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone and head.

        Args:
            schema: Point definition.
            config: Run configuration (backbone, hidden width).
        """
        super().__init__(schema)
        self.backbone = build_backbone(config, (32,))
        width = config.get("hidden", 1024)
        self.head = mlp([self.backbone.channels[0], width, width, self.num_points * 3])

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Regress all points at once.

        Args:
            batch: Batch with images (B, 3, H, W).

        Returns:
            relative (B, K, 3).
        """
        feature = self.backbone(batch["images"])[0].mean((2, 3))  # (B, C)
        points = rearrange(self.head(feature), "b (k c) -> b k c", c=3)
        return {"relative": to_relative(points, self.schema)}


class HeatmapLocationMaps(PointModel):
    """O2: per-point 2D map (softmax weights) reads per-point 3D maps.

    Each cell predicts the point's relative 3D position; the point's own
    2D heatmap decides which cells to trust. The 2D maps are also trained
    to sit on the 2D point (soft-argmax L1), so the read-out is localized.
    """

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone, U-Net decoder and the two 1x1 heads.

        Args:
            schema: Point definition.
            config: Run configuration (width, weight_2d).
        """
        super().__init__(schema)
        self.backbone = build_backbone(config, (4, 8, 16, 32))
        width = config.get("width", 128)
        self.decoder = UNetDecoder(self.backbone.channels, width)
        self.heatmap = nn.Conv2d(width, self.num_points, 1)
        self.location = nn.Conv2d(width, self.num_points * 3, 1)
        self.weight_2d = config.get("weight_2d", 1.0)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Weighted average of the location maps.

        Args:
            batch: Batch with images.

        Returns:
            relative (B, K, 3) and coordinates (B, K, 2) in [0, 1].
        """
        features = self.decoder(self.backbone(batch["images"]))  # (B, C, H, W)
        b, _, h, w = features.shape
        weights = self.heatmap(features).flatten(2).softmax(-1)  # (B, K, HW)
        locations = rearrange(self.location(features), "b (k c) h w -> b k c (h w)", c=3)
        points = torch.einsum("bkn,bkcn->bkc", weights, locations)
        # Expected cell center in [0, 1] crop coordinates.
        ys, xs = torch.meshgrid(
            (torch.arange(h, device=features.device) + 0.5) / h,
            (torch.arange(w, device=features.device) + 0.5) / w,
            indexing="ij",
        )
        grid = torch.stack((xs.flatten(), ys.flatten()), -1)  # (HW, 2)
        coordinates = weights @ grid
        return {"relative": to_relative(points, self.schema), "coordinates": coordinates}

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """3D L1 plus 2D L1 on points inside the crop.

        Args:
            output: Forward outputs.
            batch: Dataset batch.

        Returns:
            Named losses.
        """
        loss_3d = relative_l1(output["relative"], batch)
        inside = batch["inside"].float()[..., None]
        error = (output["coordinates"] - batch["coordinates"]).abs() * inside
        loss_2d = error.sum() / (inside.sum() * 2).clamp_min(1)
        return {
            "relative_l1": loss_3d,
            "coordinate_l1": loss_2d,
            "total": loss_3d + self.weight_2d * loss_2d,
        }


def sine_positions(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    """Fixed 2D sine/cosine position code of a token grid.

    Args:
        h: Grid height.
        w: Grid width.
        dim: Code width, divisible by four.
        device: Output device.

    Returns:
        (H * W, dim) codes; first half encodes y, second half x.
    """
    quarter = dim // 4
    frequency = torch.exp(
        torch.arange(quarter, device=device) * (-math.log(10000.0) / quarter)
    )
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    parts = []
    for axis in (ys.flatten(), xs.flatten()):
        angle = axis[:, None] * frequency[None]
        parts += [angle.sin(), angle.cos()]
    return torch.cat(parts, -1)


class PointQueryDecoder(PointModel):
    """O4: one learned query per point attends to the image tokens."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone, token projection, queries and decoder.

        Args:
            schema: Point definition.
            config: Run configuration (dim, layers, heads).
        """
        super().__init__(schema)
        self.backbone = build_backbone(config, (16, 32))
        dim = config.get("dim", 256)
        self.project = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in self.backbone.channels)
        self.level = nn.Parameter(torch.zeros(len(self.backbone.channels), dim))
        self.queries = nn.Parameter(torch.randn(self.num_points, dim) * 0.02)
        layer = nn.TransformerDecoderLayer(
            dim, config.get("heads", 8), dim * 4, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, config.get("layers", 4), nn.LayerNorm(dim))
        self.output = nn.Linear(dim, 3)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Decode every point from stride-16 and stride-32 tokens.

        Args:
            batch: Batch with images.

        Returns:
            relative (B, K, 3).
        """
        tokens = []
        for i, (feature, project) in enumerate(zip(self.backbone(batch["images"]), self.project)):
            x = project(feature)  # (B, D, H, W)
            h, w = x.shape[-2:]
            code = sine_positions(h, w, x.shape[1], x.device) + self.level[i]
            tokens.append(rearrange(x, "b d h w -> b (h w) d") + code)
        memory = torch.cat(tokens, 1)  # (B, N, D)
        queries = self.queries.expand(memory.shape[0], -1, -1)  # (B, K, D)
        points = self.output(self.decoder(queries, memory))
        return {"relative": to_relative(points, self.schema)}


class BoneKinematics(PointModel):
    """O5: per-bone direction and length, accumulated from the tree root.

    The tree comes from the schema, so a quadruped or a tool with joints
    gets its own structure from data. Lengths are positive (softplus) and
    directions unit vectors, so the output is always a connected skeleton.
    """

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone and the bone head.

        Args:
            schema: Point definition (parents in topological order).
            config: Run configuration (hidden width).
        """
        super().__init__(schema)
        self.backbone = build_backbone(config, (32,))
        width = config.get("hidden", 1024)
        # Four numbers per point: direction (3) and length (1). The root's
        # values are unused (it sits at zero before re-centering).
        self.head = mlp([self.backbone.channels[0], width, width, self.num_points * 4])

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Sum bone vectors along the tree.

        Args:
            batch: Batch with images.

        Returns:
            relative (B, K, 3).
        """
        feature = self.backbone(batch["images"])[0].mean((2, 3))
        bones = rearrange(self.head(feature), "b (k c) -> b k c", c=4)
        vectors = F.normalize(bones[..., :3], dim=-1) * F.softplus(bones[..., 3:])
        positions = [None] * self.num_points
        for i, parent in enumerate(self.schema.parents):
            positions[i] = (
                torch.zeros_like(vectors[:, i]) if parent < 0 else positions[parent] + vectors[:, i]
            )
        return {"relative": to_relative(torch.stack(positions, 1), self.schema)}
