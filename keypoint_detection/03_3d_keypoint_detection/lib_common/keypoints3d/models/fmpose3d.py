"""P7: FMPose3D (Wang, Yu, Mathis, CVPR 2026), flow-matching 2D -> 3D lifting.

Reference: github.com/AdaptiveMotorControlLab/FMPose3D (Apache-2.0).
Own implementation following ``model_GAMLP.py``, ``graph_frames.py``,
``FMPose3D_main.py`` and ``aggregation_methods.py``.

How it works:
  * Training (conditional flow matching): draw noise x0 ~ N(0, I) of the
    pose's shape and a time t ~ U(0, 1); the network sees the 2D points, the
    mixed pose y_t = (1 - t) x0 + t y and t, and regresses the velocity
    y - x0 with MSE.
  * Inference: start from fresh noise and integrate the predicted velocity
    with a few Euler steps (3 by default). Different noise gives different
    hypotheses; the official test also lifts the mirrored 2D input.
  * Aggregation (RPEA): per point, the hypotheses whose 3D point projects
    closest to the observed 2D point get softmax(-distance / temperature)
    weights among the top k.

The network is a graph + attention MLP over the points (one token per
point). The graph is built from the schema, not from a fixed human layout:
edges = parent links, symmetric links = mirror partners, distance to the
center = tree distance to the minimum-eccentricity point. So the same code
serves animals (the official repo hard-codes a 26-point Animal3D layout
with the same rules).

Shapes: B batch, K points, C channels, H hypotheses, P graph partitions.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath
from torch import nn

from ..camera import project, solve_translation
from ..schema import PointSchema
from .base import to_relative
from .lifting import LiftingModel


def center_distances(schema: PointSchema, center: int | None = None) -> np.ndarray:
    """Number of tree edges from each point to the graph's center point.

    The official layouts hard-code these distances around a hand-picked
    center (Human3.6M: the spine; Animal3D: the neck). By default the
    center here is the point whose farthest point is nearest (minimum
    eccentricity), which picks the official spine for Human3.6M.

    Args:
        schema: Point definition (tree = parent links).
        center: Center point; None picks the minimum-eccentricity point.

    Returns:
        (K,) distances.
    """
    k = schema.num_points
    hops = np.full((k, k), np.inf)
    np.fill_diagonal(hops, 0)
    for i, j in schema.edges:
        hops[i, j] = hops[j, i] = 1
    for m in range(k):  # Floyd-Warshall on the small tree
        hops = np.minimum(hops, hops[:, m : m + 1] + hops[m : m + 1, :])
    if center is None:
        center = int(np.argmin(hops.max(1)))
    return hops[center]


def partition_adjacency(schema: PointSchema, center: int | None = None) -> np.ndarray:
    """ST-GCN "spatial" partitions of the single-frame point graph.

    Same rules as the official ``Graph(layout, 'spatial', pad=1)``:
    neighbours = parent links + mirror links; the adjacency with self loops
    is column-normalized (A D^-1); entries go to
      0: self (hop 0),
      1: neighbour farther from the center than the point ("close" in the
         official naming),
      2: neighbour nearer to the center,
      3: mirror partner.
    Hop-1 neighbours at the same depth that are not mirror partners are
    dropped, exactly as in the official loop.

    Args:
        schema: Point definition.
        center: Center point for the distances (see ``center_distances``).

    Returns:
        (4, K, K) partition matrices.
    """
    k = schema.num_points
    mirror = {(i, j) for i, j in enumerate(schema.flip_indices) if i != j}
    links = set(schema.edges) | mirror
    adjacency = np.eye(k)
    for i, j in links:
        adjacency[i, j] = adjacency[j, i] = 1
    degree = adjacency.sum(0)
    normalized = adjacency / np.where(degree > 0, degree, 1)[None, :]  # A D^-1
    depth = center_distances(schema, center)
    parts = np.zeros((4, k, k))
    for i in range(k):
        parts[0, i, i] = normalized[i, i]
        for j in range(k):
            if i == j or adjacency[j, i] == 0:
                continue
            if (i, j) in mirror:
                parts[3, j, i] = normalized[j, i]
            elif depth[j] > depth[i]:
                parts[1, j, i] = normalized[j, i]
            elif depth[j] < depth[i]:
                parts[2, j, i] = normalized[j, i]
    return parts


class TimeEmbedding(nn.Module):
    """Random Fourier features of t followed by a small MLP (official)."""

    def __init__(self, dim: int = 32, hidden: int = 64) -> None:
        """Fixed random frequencies and the projection.

        Args:
            dim: Embedding width (even).
            hidden: MLP hidden width.
        """
        super().__init__()
        self.register_buffer("frequencies", torch.randn(dim // 2))
        self.proj = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embed times.

        Args:
            t: (B,) times in [0, 1].

        Returns:
            (B, dim) embeddings.
        """
        angles = 2 * math.pi * t[:, None] * self.frequencies
        return self.proj(torch.cat((angles.sin(), angles.cos()), -1))


class GraphConv(nn.Module):
    """One 1x1 projection per partition, then aggregation over neighbours."""

    def __init__(self, dim: int, adjacency: torch.Tensor) -> None:
        """Build the projection.

        Args:
            dim: Channel width (in = out).
            adjacency: (P, K, K) partition matrices.
        """
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.parts = adjacency.shape[0]
        self.proj = nn.Linear(dim, dim * self.parts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate.

        Args:
            x: (B, K, C) point tokens.

        Returns:
            (B, K, C): out[w] = sum_p sum_v A[p, v, w] * W_p x[v].
        """
        y = rearrange(self.proj(x), "b v (p c) -> b p c v", p=self.parts)
        return rearrange(torch.einsum("bpcv,pvw->bcw", y, self.adjacency), "b c w -> b w c")


class GraphAttentionBlock(nn.Module):
    """Official ``Block``: x + droppath(GCN(LN_points(x)) + MHSA(LN(x))), then MLP.

    The GCN branch's layer norm normalizes over the points (not channels),
    as in the official code.
    """

    def __init__(
        self, num_points: int, dim: int, adjacency: torch.Tensor, heads: int, mlp_hidden: int,
        drop: float, attention_drop: float, projection_drop: float, drop_path: float,
    ) -> None:
        """Build the branches.

        Args:
            num_points: K (size of the point-axis layer norm).
            dim: Token width.
            adjacency: (P, K, K) partitions.
            heads: Attention heads.
            mlp_hidden: MLP hidden width.
            drop: MLP dropout.
            attention_drop: Dropout of the attention weights.
            projection_drop: Dropout after the attention projection.
            drop_path: Stochastic depth rate.
        """
        super().__init__()
        self.norm_points = nn.LayerNorm(num_points, eps=1e-6)
        self.gcn = GraphConv(dim, adjacency)
        self.norm_attention = nn.LayerNorm(dim, eps=1e-6)
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.attention_drop = attention_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(projection_drop)
        self.norm_mlp = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim), nn.Dropout(drop),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: (B, K, C) tokens.

        Returns:
            (B, K, C) tokens.
        """
        # Layer norm over the K points: (B, K, C) -> (B, C, K) -> back.
        graph = self.gcn(rearrange(self.norm_points(rearrange(x, "b k c -> b c k")), "b c k -> b k c"))
        q, k, v = rearrange(self.qkv(self.norm_attention(x)), "b n (s h d) -> s b h n d", s=3, h=self.heads)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attention_drop if self.training else 0.0
        )
        attended = self.proj_drop(self.proj(rearrange(attended, "b h n d -> b n (h d)")))
        x = x + self.drop_path(graph + attended)
        return x + self.drop_path(self.mlp(self.norm_mlp(x)))


class FMPose3D(LiftingModel):
    """P7: velocity network + Euler sampling + RPEA aggregation.

    Differences from the official run (recorded in the README):
      * RPEA needs the root's camera position to project the hypotheses; the
        official code takes it from the ground truth. Here it is solved by
        least squares from the input 2D points (no ground truth at test).
      * The official training target keeps the root joint's absolute camera
        position (discarded at test); here the target is the relative pose
        only, since the crop's 2D points carry no absolute position.
    """

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build the network with the official sizes.

        Args:
            schema: Point definition.
            config: Run configuration (channel, layers, hypotheses, steps,
                topk, temperature, flip_test, input_size).
        """
        super().__init__(schema)
        dim = config.get("channel", 512)
        depth = config.get("layers", 5)
        self.steps = config.get("sample_steps", 3)
        self.hypotheses = config.get("hypotheses", 1)
        self.topk = config.get("topk", 8)
        self.temperature = config.get("temperature", 0.005)
        self.flip_test = config.get("flip_test", True)
        h, w = config["input_size"]
        self.side, self.size_xy = w, (w, h)  # official screen units use the width
        adjacency = partition_adjacency(schema, config.get("graph_center"))
        adjacency = torch.tensor(adjacency, dtype=torch.float32)
        self.time_embed = TimeEmbedding(32, 64)
        self.encoder = nn.Sequential(nn.Linear(2 + 3 + 32, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
        rates = torch.linspace(0, config.get("drop_path", 0.2), depth).tolist()
        self.blocks = nn.ModuleList(
            GraphAttentionBlock(self.num_points, dim, adjacency, 8, config.get("mlp_hidden", 1024),
                                config.get("dropout", 0.1), 0.2, 0.25, rate)
            for rate in rates
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.decoder = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 3))

    def velocity(self, points_2d: torch.Tensor, y_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predicted velocity.

        Args:
            points_2d: (B, K, 2) 2D points in [-1, 1].
            y_t: (B, K, 3) current pose (m).
            t: (B,) times.

        Returns:
            (B, K, 3) velocity.
        """
        time = self.time_embed(t)[:, None].expand(-1, self.num_points, -1)  # (B, K, 32)
        x = self.encoder(torch.cat((points_2d, y_t, time), -1))
        for block in self.blocks:
            x = block(x)
        return self.decoder(self.norm(x))

    def sample(self, points_2d: torch.Tensor) -> torch.Tensor:
        """Euler integration of the velocity from fresh noise.

        Args:
            points_2d: (B, K, 2) 2D points in [-1, 1].

        Returns:
            (B, K, 3) one hypothesis.
        """
        y = torch.randn(*points_2d.shape[:2], 3, device=points_2d.device, dtype=points_2d.dtype)
        dt = 1.0 / self.steps
        for s in range(self.steps):
            t = points_2d.new_full((points_2d.shape[0],), s * dt)
            y = y + dt * self.velocity(points_2d, y, t)
        return y

    def aggregate(self, hypotheses: torch.Tensor, pixels: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
        """RPEA: per point, softmax over the top-k best-reprojecting hypotheses.

        Args:
            hypotheses: (B, H, K, 3) relative poses.
            pixels: (B, K, 2) observed 2D points, crop pixels.
            intrinsics: (B, 3, 3) crop intrinsics.

        Returns:
            (B, K, 3) aggregated relative pose.
        """
        b, h, k, _ = hypotheses.shape
        # One root position for all hypotheses (official: the ground truth).
        root = solve_translation(hypotheses.mean(1), pixels, intrinsics)  # (B, 3)
        absolute = rearrange(hypotheses + root[:, None, None], "b h k c -> (b h) k c")
        projected = project(absolute, intrinsics.repeat_interleave(h, 0))
        projected = rearrange(projected, "(b h) k c -> b h k c", h=h)
        # Distances in the official screen units: 2 / width per pixel.
        distance = (projected - pixels[:, None]).norm(dim=-1) * 2 / self.side  # (B, H, K)
        top = min(self.topk, h)
        values, index = distance.topk(top, dim=1, largest=False)  # (B, top, K)
        weights = torch.softmax(-values.clamp(max=self.temperature * 20) / self.temperature, 1)
        chosen = torch.gather(hypotheses, 1, index[..., None].expand(-1, -1, -1, 3))
        return (chosen * weights[..., None]).sum(1)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Training: the velocity for the loss; evaluation: sampled poses.

        Args:
            batch: Dataset batch.

        Returns:
            Training: velocity, target_velocity (B, K, 3). Evaluation:
            relative (B, K, 3).
        """
        coordinates = self.input_2d(batch)  # (B, K, 2) in [0, 1]
        points_2d = coordinates * 2 - 1
        if self.training:
            target = batch["relative"]
            noise = torch.randn_like(target)
            t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
            y_t = (1 - t[:, None, None]) * noise + t[:, None, None] * target
            return {"velocity": self.velocity(points_2d, y_t, t), "target_velocity": target - noise}
        hypotheses = [self.sample(points_2d) for _ in range(self.hypotheses)]
        if self.flip_test:
            order = list(self.schema.flip_indices)
            mirrored = (points_2d * points_2d.new_tensor([-1.0, 1.0]))[:, order]
            for _ in range(self.hypotheses):
                hypotheses.append((self.sample(mirrored) * points_2d.new_tensor([-1.0, 1.0, 1.0]))[:, order])
        hypotheses = to_relative(rearrange(torch.stack(hypotheses, 1), "b h k c -> (b h) k c"), self.schema)
        hypotheses = rearrange(hypotheses, "(b h) k c -> b h k c", b=points_2d.shape[0])
        pixels = coordinates * coordinates.new_tensor(self.size_xy) - 0.5
        relative = self.aggregate(hypotheses, pixels, batch["intrinsics"])
        return {"relative": to_relative(relative, self.schema)}

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Official objective: MSE of the velocity.

        Args:
            output: Training outputs.
            batch: Dataset batch.

        Returns:
            Named losses.
        """
        loss = F.mse_loss(output["velocity"], output["target_velocity"])
        return {"velocity_mse": loss, "total": loss}
