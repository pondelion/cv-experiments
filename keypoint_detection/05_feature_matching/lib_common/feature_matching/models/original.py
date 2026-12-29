"""O1〜O4: own matchers, from the simplest learned matcher to a detector-free one.

Each step adds one mechanism to the previous one, so that its effect can be
read from the difference:

* O1: each descriptor goes through an MLP on its own (no other points, no
  position); the assignment is a dual softmax of the outputs + a
  per-point "matchable" probability (as P2's head). The effect of learning
  alone over the rule-based R1.
* O2: O1 + a positional encoding of the keypoint and 4 pre-norm transformer
  layers (self-attention within an image, cross-attention between images).
  The effect of context.
* O3: O2 + image features at the keypoints (shared DINOv3 ConvNeXt-T, stride
  8, bilinear) concatenated to the descriptor before the MLP. The effect of
  image information beyond the fixed descriptor.
* O4 (no keypoints): shared backbone features at 1/8 and 1/2. Every 1/8
  cell of image 0 is matched to the cells of image 1 by a dual softmax of
  feature similarities (mutual best, probability > 0.2); each match is then
  refined in a 5 x 5 window of the 1/2 features of image 1 by a soft-argmax
  of the correlation with the image 0 point. The simplest detector-free
  matcher (no transformer), as a baseline for P4 / P5.

Losses: O1〜O3 the assignment NLL of the ground-truth point matches
(supervision.py, as P1 / P2); O4 the NLL of the dual softmax at the true
cell plus the L2 error of the refined position (in window units, for cells
whose true position falls inside the window), as LoFTR.

Shapes: B = batch, M / N = keypoints of image 0 / 1, D = width, h = heads,
L = cells of image 0 (h0 x w0 at 1/8), S = cells of image 1, K = matches.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..shared04 import DINOV3, Pyramid, relative_homography
from ..supervision import assignment_nll, dense_flow_from_homography, point_matches_from_homography
from .base import MatchingModel, batch_features, points_of_matches, resize_long_side
from .lightglue import MatchAssignment, filter_matches, normalize_keypoints


def sample_map(feature_map: torch.Tensor, points: torch.Tensor, stride: int) -> torch.Tensor:
    """Bilinear features at pixel points.

    Args:
        feature_map: (B, C, h, w) at ``stride``.
        points: (B, N, 2) pixels of the image.

    Returns:
        (B, N, C).
    """
    h, w = feature_map.shape[-2:]
    # pixel centre p of the image sits at (p + 0.5) / stride - 0.5 on the map
    grid = (points + 0.5) / stride - 0.5
    grid = torch.stack([grid[..., 0] / max(w - 1, 1), grid[..., 1] / max(h - 1, 1)], -1) * 2 - 1
    sampled = F.grid_sample(feature_map, grid[:, None], mode="bilinear", align_corners=True)  # (B, C, 1, N)
    return rearrange(sampled, "b c 1 n -> b n c")


class Block(nn.Module):
    """Pre-norm attention (self or cross) + pre-norm MLP, both residual."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm_q, self.norm_kv, self.norm_mlp = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        q = rearrange(self.q(self.norm_q(x)), "b n (h d) -> b h n d", h=self.heads)
        k, v = rearrange(self.kv(self.norm_kv(source)), "b n (two h d) -> two b h n d", two=2, h=self.heads)
        x = x + self.out(rearrange(F.scaled_dot_product_attention(q, k, v), "b h n d -> b n (h d)"))
        return x + self.mlp(self.norm_mlp(x))


class SparseMatcher(MatchingModel):
    """O1 / O2 / O3 (see the module docstring).

    Args:
        variant: o1 / o2 / o3.
        input_dim: Descriptor size of the features (128 for SIFT).
        dim / layers / heads: Width, transformer layers (O2 / O3), heads.
        image_dim: Channels of the image features (O3).
        backbone / pretrained_backbone: Shared backbone (O3).
        filter_threshold: Match score threshold at inference.
        positive / negative: Ground-truth thresholds in px.
    """

    def __init__(self, variant: str, input_dim: int = 128, dim: int = 256, layers: int = 4, heads: int = 4,
                 image_dim: int = 128, backbone: str = DINOV3, pretrained_backbone: bool = True,
                 filter_threshold: float = 0.1, positive: float = 3.0, negative: float = 3.0) -> None:
        super().__init__()
        assert variant in ("o1", "o2", "o3"), variant
        self.variant, self.filter_threshold = variant, filter_threshold
        self.positive, self.negative = positive, negative
        self.pyramid = Pyramid(backbone, (8,), (image_dim,), pretrained_backbone) if variant == "o3" else None
        in_dim = input_dim + (image_dim if variant == "o3" else 0)
        self.input_mlp = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(),
                                       nn.Linear(dim, dim))
        if variant != "o1":
            self.position = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
            self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(2 * layers))  # self, cross, self, ...
        self.assignment = MatchAssignment(dim)

    def describe(self, f: dict, image: torch.Tensor | None, size: torch.Tensor) -> torch.Tensor:
        """Input tokens (B, N, D)."""
        x = f["descriptors"]
        if self.pyramid is not None:
            x = torch.cat([x, sample_map(self.pyramid(image)[0], f["keypoints"], 8)], -1)
        x = self.input_mlp(x)
        if self.variant != "o1":
            x = x + self.position(normalize_keypoints(f["keypoints"], size))
        return x

    def log_assignment(self, f0, f1, images0, images1, size0, size1) -> torch.Tensor:
        """(B, M+1, N+1) log assignment."""
        x0, x1 = self.describe(f0, images0, size0), self.describe(f1, images1, size1)
        if self.variant != "o1":
            for i in range(0, len(self.blocks), 2):
                x0, x1 = self.blocks[i](x0, x0), self.blocks[i](x1, x1)  # self (shared weights for both images)
                x0, x1 = self.blocks[i + 1](x0, x1), self.blocks[i + 1](x1, x0)  # cross
        return self.assignment(x0, x1)

    def match(self, features0, features1, image0, image1):
        f0 = {k: v[None] for k, v in features0.items()}
        f1 = {k: v[None] for k, v in features1.items()}
        size0 = torch.tensor([[image0.shape[-1], image0.shape[-2]]], device=image0.device)
        size1 = torch.tensor([[image1.shape[-1], image1.shape[-2]]], device=image1.device)
        scores = self.log_assignment(f0, f1, image0[None], image1[None], size0, size1)
        matches0, _ = filter_matches(scores, self.filter_threshold)
        return points_of_matches(features0, features1, matches0[0])

    def training_loss(self, batch, step):
        f0, f1 = batch_features(batch, 0), batch_features(batch, 1)
        images = batch["images"]
        height, width = images.shape[-2:]
        size = torch.tensor([[width, height]], device=images.device).expand(len(images), -1)
        truth = point_matches_from_homography(f0["keypoints"], f1["keypoints"],
                                              relative_homography(batch["homographies"], 0, 1),
                                              self.positive, self.negative)
        loss, logs = assignment_nll(self.log_assignment(f0, f1, images[:, 0], images[:, 1], size, size), truth)
        return loss.mean(), logs


class DenseMatcher(MatchingModel):
    """O4: coarse dual-softmax matching at 1/8 + soft-argmax refinement at 1/2.

    Args:
        coarse_dim / fine_dim: Channels of the 1/8 and 1/2 maps.
        temperature: Softmax temperature of the coarse similarity.
        threshold: Coarse match probability threshold at inference (LoFTR's 0.2).
        window: Refinement window size at 1/2 (odd).
        fine_weight: Weight of the refinement loss.
        max_side: Inference images are shrunk to this longer side (as P4).
        backbone / pretrained_backbone: Shared backbone.
    """

    uses_features = False

    def __init__(self, coarse_dim: int = 256, fine_dim: int = 64, temperature: float = 0.1, threshold: float = 0.2,
                 window: int = 5, fine_weight: float = 1.0, max_side: int | None = 1152, backbone: str = DINOV3,
                 pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.max_side = max_side
        self.temperature, self.threshold, self.window, self.fine_weight = temperature, threshold, window, fine_weight
        # stride 1 is required by Pyramid's shallow stem below the backbone; only 1/2 and 1/8 are used
        self.pyramid = Pyramid(backbone, (1, 2, 8), (16, fine_dim, coarse_dim), pretrained_backbone)
        radius = window // 2
        offsets = torch.stack(torch.meshgrid(torch.arange(-radius, radius + 1), torch.arange(-radius, radius + 1),
                                             indexing="xy"), -1).reshape(-1, 2).float()
        self.register_buffer("offsets", offsets, persistent=False)  # (window^2, 2) as (dx, dy) on the 1/2 map

    def features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, H, W) -> 1/8 map (B, Cc, h, w) L2-normalised over channels, 1/2 map (B, Cf, H/2, W/2)."""
        _, fine, coarse = self.pyramid(images)
        return F.normalize(coarse, dim=1), fine

    def coarse_log_probability(self, coarse0: torch.Tensor, coarse1: torch.Tensor) -> torch.Tensor:
        """(B, L, S) log of the dual-softmax probability."""
        similarity = torch.einsum("bcl,bcs->bls", coarse0.flatten(2), coarse1.flatten(2)) / self.temperature
        return similarity.log_softmax(1) + similarity.log_softmax(2)

    def refine(self, fine0: torch.Tensor, fine1: torch.Tensor, points0: torch.Tensor,
               centres1: torch.Tensor) -> torch.Tensor:
        """Soft-argmax offsets (B, K, 2) in window units ([-1, 1]) of the image 0 points around image 1 centres.

        Args:
            points0 / centres1: (B, K, 2) pixels.
        """
        query = sample_map(fine0, points0, 2)  # (B, K, Cf)
        radius = self.window // 2
        positions = centres1[:, :, None] + self.offsets * 2  # (B, K, window^2, 2) px, 1/2-map steps
        b, k = positions.shape[:2]
        window = sample_map(fine1, rearrange(positions, "b k w c -> b (k w) c"), 2)
        window = rearrange(window, "b (k w) c -> b k w c", k=k)  # (B, K, window^2, Cf)
        heat = torch.einsum("bkc,bkwc->bkw", query, window) / query.shape[-1] ** 0.5
        return torch.einsum("bkw,wc->bkc", heat.softmax(-1), self.offsets) / radius

    def match(self, features0, features1, image0, image1):
        (image0, scale0), (image1, scale1) = resize_long_side(image0, self.max_side), resize_long_side(image1, self.max_side)
        points0, points1 = self.match_resized(image0, image1)
        return points0 * scale0, points1 * scale1

    def match_resized(self, image0: torch.Tensor, image1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Matches of two images already at the inference size."""
        coarse0, fine0 = self.features(image0[None])
        coarse1, fine1 = self.features(image1[None])
        probability = self.coarse_log_probability(coarse0, coarse1)[0].exp()  # (L, S)
        best0, best1 = probability.max(1), probability.max(0)
        index0 = torch.arange(len(best0.indices), device=probability.device)
        keep = (best1.indices[best0.indices] == index0) & (best0.values > self.threshold)
        cells0, cells1 = index0[keep], best0.indices[keep]
        if len(cells0) == 0:  # no mutual cell above the threshold (e.g. untrained model)
            return probability.new_zeros(0, 2), probability.new_zeros(0, 2)
        w0, w1 = coarse0.shape[-1], coarse1.shape[-1]
        centre = lambda cells, w: torch.stack([cells % w, cells // w], -1).float() * 8 + 3.5  # noqa: E731
        points0, centres1 = centre(cells0, w0)[None], centre(cells1, w1)[None]
        offsets = self.refine(fine0, fine1, points0, centres1)
        points1 = centres1 + offsets * (self.window // 2) * 2
        return points0[0], points1[0]

    def training_loss(self, batch, step):
        images = batch["images"]
        height, width = images.shape[-2:]
        homography = relative_homography(batch["homographies"], 0, 1)
        coarse0, fine0 = self.features(images[:, 0])
        coarse1, fine1 = self.features(images[:, 1])
        h1, w1 = coarse1.shape[-2:]
        points0, points1, inside = dense_flow_from_homography(height, width, 8, homography, (width, height))
        target = (points1[..., 1] // 8).long().clamp(0, h1 - 1) * w1 + (points1[..., 0] // 8).long().clamp(0, w1 - 1)
        log_probability = self.coarse_log_probability(coarse0, coarse1)  # (B, L, S)
        picked = log_probability.gather(2, target[..., None])[..., 0]  # (B, L)
        coarse_loss = -(picked * inside).sum() / inside.sum().clamp(min=1)
        # refinement around the true cell (training uses the ground-truth coarse match, as LoFTR)
        centres1 = torch.stack([target % w1, target // w1], -1).float() * 8 + 3.5
        offsets = self.refine(fine0, fine1, points0[None].expand(len(images), -1, -1), centres1)
        truth = (points1 - centres1) / ((self.window // 2) * 2)
        valid = inside & (truth.abs().max(-1).values < 1)
        fine_loss = ((offsets - truth).pow(2).sum(-1) * valid).sum() / valid.sum().clamp(min=1)
        loss = coarse_loss + self.fine_weight * fine_loss
        return loss, {"coarse_nll": coarse_loss.item(), "fine_l2": fine_loss.item(),
                      "valid_cells": inside.float().sum(-1).mean().item()}
