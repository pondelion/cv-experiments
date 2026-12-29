"""P8: 3D-LFM (Dabhi, Jeni, Lucey, CVPR 2024), category-agnostic 2D -> 3D lifting.

There is no public training code (the repository holds a demo only), so
this follows the paper (arXiv 2312.11894 v3). Values the paper does not give
are chosen here and listed in ``CHOSEN``; the README repeats them.

How it works:
  * 2D points are masked, centered on the visible points and scaled into
    [-1, 1] keeping the aspect ratio.
  * Each point becomes a token by fixed random Fourier features of its own
    2D position (TPE). No per-point learned embedding exists, so the same
    weights accept any number and order of points: this is what lets the
    paper train one model over 30 categories.
  * Each layer runs graph attention (attention restricted to skeleton
    neighbours) and global self-attention side by side and concatenates
    them.
  * A shape decoder outputs one 3D point per token in a canonical frame;
    the loss first rotates the prediction onto the target (Procrustes),
    so the network does not have to guess the camera rotation.

Shapes: B batch, K points, D token width.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..schema import PointSchema
from .base import to_relative
from .lifting import LiftingModel

#: Settings the paper leaves open, with the value used here.
CHOSEN = {
    "fourier_std": 1.0,  # "sampled from a normal distribution, scaled appropriately"
    "graph_attention": "self-attention masked to tree neighbours + self",
    "merge": "Linear(2D -> D) after the concatenation, pre-norm residuals",
    "mlp_ratio": 4,
    "decoder": "Linear(D, D) + GELU + Linear(D, 3)",
    "procrustes_scale": False,  # paper: a scale factor; off keeps metric output
    "camera_rotation_at_test": "least-squares orthographic fit to the 2D input, nearest rotation",
}


def visible_normalize(points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Center on the visible points and scale isotropically into [-1, 1].

    Args:
        points: (B, K, 2) 2D points.
        mask: (B, K) 1 for visible points.

    Returns:
        (B, K, 2) normalized points, zero where masked.
    """
    weight = mask[..., None].to(points.dtype)
    center = (points * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1)
    centered = (points - center) * weight
    scale = centered.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return centered / scale


def rotation_procrustes(source: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scale: bool) -> torch.Tensor:
    """Rotate (and optionally scale) centered ``source`` onto ``target``.

    Minimizes || M (target - gamma * source R) ||_F over rotations R
    (determinant +1), with gradients through the SVD.

    Args:
        source: (B, K, 3) predicted canonical shape.
        target: (B, K, 3) reference shape.
        mask: (B, K) points used for the fit.
        scale: Also fit the scale gamma.

    Returns:
        (B, K, 3) aligned source.
    """
    w = mask[..., None].to(source.dtype)
    mean = lambda x: (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1)  # noqa: E731
    s, t = source - mean(source), target - mean(target)
    u, sigma, vt = torch.linalg.svd((s * w).transpose(1, 2) @ t)  # (B, 3, 3)
    sign = torch.sign(torch.linalg.det(u @ vt))
    fix = torch.ones_like(sigma)
    fix[:, -1] = sign
    rotation = u @ torch.diag_embed(fix) @ vt
    aligned = s @ rotation
    if scale:
        gamma = (sigma * fix).sum(-1) / (s.square() * w).sum((1, 2)).clamp_min(1e-12)
        aligned = aligned * gamma[:, None, None]
    return aligned + mean(target)


def orthographic_rotation(shape: torch.Tensor, points_2d: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Camera rotation that makes the shape's x, y match the 2D input best.

    Fits the linear map M (2 x 3) with 2D ~ shape @ M^T by least squares,
    then takes the nearest matrix with orthonormal rows (U V^T of its SVD);
    the third row is their cross product. Exact for a noiseless scaled
    orthographic view.

    Args:
        shape: (B, K, 3) centered canonical shape.
        points_2d: (B, K, 2) centered 2D points (y down, as the image).
        mask: (B, K) points used.

    Returns:
        (B, 3, 3) rotation R with camera points = shape @ R^T.
    """
    w = mask[..., None].to(shape.dtype)
    cross = (points_2d * w).transpose(1, 2) @ shape  # (B, 2, 3)
    gram = (shape * w).transpose(1, 2) @ shape + 1e-6 * torch.eye(3, device=shape.device)  # (B, 3, 3)
    linear = torch.linalg.solve(gram, cross.transpose(1, 2)).transpose(1, 2)  # M (B, 2, 3)
    u, _, vt = torch.linalg.svd(linear, full_matrices=False)  # (B,2,2), (B,2,3)
    rows = u @ vt  # (B, 2, 3) orthonormal rows
    return torch.cat((rows, torch.linalg.cross(rows[:, 0], rows[:, 1])[:, None]), 1)


class HybridLayer(nn.Module):
    """Graph attention and global self-attention, concatenated."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int) -> None:
        """Build the layer.

        Args:
            dim: Token width D.
            heads: Attention heads.
            mlp_ratio: FFN hidden width / D.
        """
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.local = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.globl = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.merge = nn.Linear(2 * dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x: torch.Tensor, neighbours: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: (B, K, D) tokens.
            neighbours: (K, K) True where attention is not allowed.
            padding: (B, K) True for masked points (not attended to).

        Returns:
            (B, K, D) tokens.
        """
        h = self.norm(x)
        local, _ = self.local(h, h, h, attn_mask=neighbours, key_padding_mask=padding, need_weights=False)
        globl, _ = self.globl(h, h, h, key_padding_mask=padding, need_weights=False)
        x = x + self.merge(torch.cat((local, globl), -1))
        return x + self.mlp(self.norm_mlp(x))


class LiftingFoundationModel(LiftingModel):
    """P8: TPE tokens -> 4 hybrid layers -> canonical shape (Procrustes MSE)."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build the network.

        Args:
            schema: Point definition (only the tree for graph attention).
            config: Run configuration (dim, heads, layers, fourier_std,
                procrustes_scale, use_inside_mask).
        """
        super().__init__(schema)
        dim = config.get("dim", 256)  # paper: 256 / 4 heads for 1k-10k samples
        self.dim = dim
        self.procrustes_scale = config.get("procrustes_scale", CHOSEN["procrustes_scale"])
        self.use_inside_mask = config.get("use_inside_mask", False)
        std = config.get("fourier_std", CHOSEN["fourier_std"])
        self.register_buffer("omega", torch.randn(2, dim // 2) * std)
        self.register_buffer("phase", torch.randn(dim // 2) * std)
        blocked = torch.ones(self.num_points, self.num_points, dtype=torch.bool)
        blocked.fill_diagonal_(False)
        for i, j in schema.edges:
            blocked[i, j] = blocked[j, i] = False
        self.register_buffer("blocked", blocked)
        self.layers = nn.ModuleList(
            HybridLayer(dim, config.get("heads", 4), CHOSEN["mlp_ratio"]) for _ in range(config.get("layers", 4))
        )
        self.decoder = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))

    def tokens(self, normalized: torch.Tensor) -> torch.Tensor:
        """Tokenized positional encoding (paper Eq. 4).

        Args:
            normalized: (B, K, 2) points in [-1, 1].

        Returns:
            (B, K, D) sqrt(2 / D) [sin(W w + b), cos(W w + b)].
        """
        angles = normalized @ self.omega + self.phase
        return math.sqrt(2 / self.dim) * torch.cat((angles.sin(), angles.cos()), -1)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Predict the canonical shape, and its camera-frame version.

        Args:
            batch: Dataset batch.

        Returns:
            canonical (B, K, 3), mask (B, K), relative (B, K, 3) rotated into
            the camera by the orthographic fit to the 2D input.
        """
        coordinates = self.input_2d(batch)
        if self.use_inside_mask:
            mask = batch["inside"].bool()
        else:
            mask = torch.ones(coordinates.shape[:2], dtype=torch.bool, device=coordinates.device)
        normalized = visible_normalize(coordinates, mask)
        x = self.tokens(normalized)
        for layer in self.layers:
            x = layer(x, self.blocked, ~mask)
        canonical = self.decoder(x)
        weight = mask[..., None].to(canonical.dtype)
        centered = canonical - (canonical * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True)
        rotation = orthographic_rotation(centered, normalized, mask)
        camera = centered @ rotation.transpose(1, 2)
        return {"canonical": canonical, "mask": mask, "relative": to_relative(camera, self.schema)}

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Paper Eq. 8: MSE after Procrustes-aligning the prediction to the target.

        Args:
            output: Forward outputs.
            batch: Dataset batch.

        Returns:
            Named losses.
        """
        mask = output["mask"]
        aligned = rotation_procrustes(output["canonical"], batch["relative"], mask, self.procrustes_scale)
        error = (aligned - batch["relative"]).square().sum(-1)  # (B, K)
        loss = (error * mask).sum() / mask.sum().clamp_min(1)
        return {"procrustes_mse": loss, "total": loss}
