"""Building blocks of ED-Pose: box helpers, sine embeddings, deformable attention, transformer layers.

Images in this pipeline are never padded, so no padding masks are used.

Shapes: B = batch, Q = queries, N = image tokens over all levels, L = levels,
P = sampling points per level and head, H = heads, C = channels, D = C / H.
Boxes are normalized (cx, cy, w, h) unless a name says corners.
"""

from __future__ import annotations

import math

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """log(x / (1 - x)) with both terms clamped to at least ``eps``."""
    x = x.clamp(0, 1)
    return (x.clamp(min=eps) / (1 - x).clamp(min=eps)).log()


def center_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) -> (x1, y1, x2, y2)."""
    half = boxes[..., 2:] / 2
    return torch.cat([boxes[..., :2] - half, boxes[..., :2] + half], dim=-1)


def generalized_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Generalized IoU of every pair of corner boxes (1e-6 added to union and enclosing area).

    Args:
        a: (N, 4) corner boxes.
        b: (M, 4) corner boxes.

    Returns:
        (N, M) generalized IoU.
    """
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    sides = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0)
    intersection = sides[..., 0] * sides[..., 1]
    union = area(a)[:, None] + area(b)[None] - intersection
    outer = (torch.maximum(a[:, None, 2:], b[None, :, 2:]) - torch.minimum(a[:, None, :2], b[None, :, :2])).clamp(min=0)
    enclosing = outer[..., 0] * outer[..., 1]
    return intersection / (union + 1e-6) - (enclosing - union) / (enclosing + 1e-6)


class MLP(nn.Module):
    """Linear layers with ReLU between them (none after the last)."""

    def __init__(self, c_in: int, hidden: int, c_out: int, depth: int):
        """Create the layers.

        Args:
            c_in: Input width.
            hidden: Hidden width.
            c_out: Output width.
            depth: Number of linear layers.
        """
        super().__init__()
        widths = [c_in, *[hidden] * (depth - 1), c_out]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(widths[:-1], widths[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layers."""
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


def sine_features(values: torch.Tensor, width: int, temperature: float) -> torch.Tensor:
    """Interleaved sin/cos features of scalars at ``width / 2`` frequencies.

    Feature 2i is sin(v / T^(2i / width)), feature 2i + 1 is cos(v / T^(2i / width)).

    Args:
        values: (...) scalars (already multiplied by 2 pi where needed).
        width: Number of output features (even).
        temperature: T.

    Returns:
        (..., width).
    """
    index = torch.arange(width, dtype=torch.float32, device=values.device)
    phase = values[..., None] / temperature ** (2 * (index // 2) / width)
    return torch.stack([phase[..., 0::2].sin(), phase[..., 1::2].cos()], dim=-1).flatten(-2)


def box_position_embedding(boxes: torch.Tensor, width: int) -> torch.Tensor:
    """Sine embedding of normalized boxes in the order y, x, w, h (``width / 2`` features each).

    Args:
        boxes: (..., 4) normalized (cx, cy, w, h).
        width: Model width C.

    Returns:
        (..., 2 C).
    """
    order = [1, 0, 2, 3]
    return torch.cat([sine_features(boxes[..., i] * 2 * math.pi, width // 2, 10000) for i in order], dim=-1)


def image_position_embedding(height: int, width: int, channels: int, like: torch.Tensor) -> torch.Tensor:
    """Sine embedding of normalized pixel positions (rows first, then columns), temperature 20.

    Positions are 1..H and 1..W divided by (H + 1e-6) and (W + 1e-6), times 2 pi.

    Args:
        height: Map height.
        width: Map width.
        channels: Output channels (half for rows, half for columns).
        like: Tensor giving device, batch size, and dtype.

    Returns:
        (B, channels, height, width).
    """
    rows = torch.arange(1, height + 1, dtype=torch.float32, device=like.device) / (height + 1e-6) * 2 * math.pi
    columns = torch.arange(1, width + 1, dtype=torch.float32, device=like.device) / (width + 1e-6) * 2 * math.pi
    half = channels // 2
    grid = torch.cat(
        [
            sine_features(rows, half, 20)[:, None].expand(-1, width, -1),
            sine_features(columns, half, 20)[None].expand(height, -1, -1),
        ],
        dim=-1,
    )  # (H, W, channels)
    return rearrange(grid, "h w c -> c h w").expand(len(like), -1, -1, -1).to(like.dtype)


def sample_levels(
    values: torch.Tensor, shapes: list[tuple[int, int]], locations: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Bilinearly sample every level at the given locations and take the weighted sum.

    Locations are normalized to [0, 1] per level (pixel centers at (i + 0.5) / size);
    samples outside the map read zeros.

    Args:
        values: (B, N, H, D) per-head image tokens, levels concatenated.
        shapes: (height, width) of each level.
        locations: (B, Q, H, L, P, 2) sampling positions (x, y).
        weights: (B, Q, H, L, P) attention weights.

    Returns:
        (B, Q, H D).
    """
    batch = values.shape[0]
    sampled = []
    for level, (tokens, (height, width)) in enumerate(zip(values.split([h * w for h, w in shapes], dim=1), shapes)):
        image = rearrange(tokens, "b (y x) h d -> (b h) d y x", y=height, x=width)
        grid = rearrange(locations[:, :, :, level] * 2 - 1, "b q h p c -> (b h) q p c")
        sampled.append(F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False))
    sampled = torch.stack(sampled, dim=-2)  # (B H, D, Q, L, P)
    weighted = (sampled * rearrange(weights, "b q h l p -> (b h) 1 q l p")).flatten(-2).sum(-1)  # (B H, D, Q)
    return rearrange(weighted, "(b h) d q -> b q (h d)", b=batch)


class DeformableAttention(nn.Module):
    """Multi-scale deformable attention: each query reads P learned points per level and head.

    Points are offsets around the query's reference box: offset / P * box size / 2
    (for 4-value references) or offset / level size (for 2-value reference points).
    """

    def __init__(self, dim: int = 256, levels: int = 4, heads: int = 8, points: int = 4):
        """Create the projections.

        Args:
            dim: Channels C.
            levels: Levels L.
            heads: Heads H.
            points: Points P per level and head.
        """
        super().__init__()
        self.levels, self.heads, self.points = levels, heads, points
        self.sampling_offsets = nn.Linear(dim, heads * levels * points * 2)
        self.attention_weights = nn.Linear(dim, heads * levels * points)
        self.value_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Start with point k of head h at distance k + 1 in direction 2 pi h / H, uniform weights."""
        angle = torch.arange(self.heads, dtype=torch.float32) * (2 * math.pi / self.heads)
        direction = torch.stack([angle.cos(), angle.sin()], dim=-1)
        direction = direction / direction.abs().max(-1, keepdim=True).values  # (H, 2) on the unit square
        distance = torch.arange(1, self.points + 1, dtype=torch.float32)
        offsets = direction[:, None, None] * distance[None, None, :, None]  # (H, 1, P, 2)
        nn.init.zeros_(self.sampling_offsets.weight)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(offsets.expand(-1, self.levels, -1, -1).flatten())
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        for layer in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self, query: torch.Tensor, reference: torch.Tensor, tokens: torch.Tensor, shapes: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Attend from queries to image tokens.

        Args:
            query: (B, Q, C) queries (with position embedding).
            reference: (B, Q, L, 2) points or (B, Q, L, 4) boxes, normalized.
            tokens: (B, N, C) image tokens.
            shapes: (height, width) of each level.

        Returns:
            (B, Q, C).
        """
        values = rearrange(self.value_proj(tokens), "b n (h d) -> b n h d", h=self.heads)
        axes = dict(h=self.heads, l=self.levels, p=self.points)
        offsets = rearrange(self.sampling_offsets(query), "b q (h l p c) -> b q h l p c", c=2, **axes)
        weights = rearrange(self.attention_weights(query), "b q (h lp) -> b q h lp", h=self.heads).softmax(-1)
        weights = rearrange(weights, "b q h (l p) -> b q h l p", l=self.levels)
        centers = reference[:, :, None, :, None, :2]
        if reference.shape[-1] == 2:
            size = torch.tensor([[w, h] for h, w in shapes], dtype=offsets.dtype, device=offsets.device)
            locations = centers + offsets / size[:, None]
        else:
            locations = centers + offsets / self.points * reference[:, :, None, :, None, 2:] * 0.5
        # Sampling runs in float32 (float64 stays float64), as the reference implementation does.
        precision = torch.float64 if values.dtype == torch.float64 else torch.float32
        with torch.autocast(values.device.type, enabled=False):
            sampled = sample_levels(values.to(precision), shapes, locations.to(precision), weights.to(precision))
        return self.output_proj(sampled.to(values.dtype))


class EncoderLayer(nn.Module):
    """Deformable self-attention over image tokens + feed-forward, post-norm."""

    def __init__(self, dim: int, ffn: int, levels: int, heads: int, points: int):
        """Create the layer.

        Args:
            dim: Channels C.
            ffn: Hidden width of the feed-forward block.
            levels: Levels L.
            heads: Heads H.
            points: Sampling points P.
        """
        super().__init__()
        self.self_attn = DeformableAttention(dim, levels, heads, points)
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, ffn)
        self.linear2 = nn.Linear(ffn, dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self, tokens: torch.Tensor, position: torch.Tensor, reference: torch.Tensor, shapes: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Refine image tokens.

        Args:
            tokens: (B, N, C).
            position: (B, N, C) position + level embedding.
            reference: (B, N, L, 2) token centers.
            shapes: (height, width) of each level.

        Returns:
            (B, N, C).
        """
        tokens = self.norm1(tokens + self.self_attn(tokens + position, reference, tokens, shapes))
        return self.norm2(tokens + self.linear2(F.relu(self.linear1(tokens))))


class DecoderLayer(nn.Module):
    """Query self-attention, deformable cross-attention to the image, feed-forward; post-norm."""

    def __init__(self, dim: int, ffn: int, levels: int, heads: int, points: int):
        """Create the layer.

        Args:
            dim: Channels C.
            ffn: Hidden width of the feed-forward block.
            levels: Levels L.
            heads: Heads H.
            points: Sampling points P.
        """
        super().__init__()
        self.cross_attn = DeformableAttention(dim, levels, heads, points)
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, ffn)
        self.linear2 = nn.Linear(ffn, dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(
        self,
        queries: torch.Tensor,
        position: torch.Tensor,
        reference: torch.Tensor,
        tokens: torch.Tensor,
        shapes: list[tuple[int, int]],
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Refine queries.

        Args:
            queries: (B, Q, C).
            position: (B, Q, C) query position embedding.
            reference: (B, Q, L, 4) reference boxes per level.
            tokens: (B, N, C) encoded image tokens.
            shapes: (height, width) of each level.
            mask: (B H, Q, Q) bool, True blocks attention; or None.

        Returns:
            (B, Q, C).
        """
        positioned = queries + position
        attended = self.self_attn(positioned, positioned, queries, attn_mask=mask, need_weights=False)[0]
        queries = self.norm2(queries + attended)
        queries = self.norm1(queries + self.cross_attn(queries + position, reference, tokens, shapes))
        return self.norm3(queries + self.linear2(F.relu(self.linear1(queries))))
