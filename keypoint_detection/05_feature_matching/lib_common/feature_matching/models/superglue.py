"""P1: SuperGlue (Sarlin et al., CVPR 2020) on the fixed SIFT features.

Own implementation following glue-factory's ``gluefactory_nonfree/superglue.py``
(the official model with a training loss); module names match it so that the
official SuperPoint weights load for the equivalence test.

* Input: descriptor + MLP(normalised keypoint, detection score)
  (keypoints centred, divided by 0.7 x the longer image side).
* 18 attention layers alternating self (within an image) and cross
  (between images), each adding MLP([x, message]) to x (4 heads).
* Assignment: similarity of projected descriptors / sqrt(D), plus a learned
  "unmatched" score for an extra row and column, made a soft assignment by
  50 Sinkhorn iterations in the log domain (optimal transport).
* Training: NLL of the assignment (glue-factory's negative weighting).
* Inference: mutual best matches with score > 0.2.

With SIFT the descriptor size D is 128 (SuperGlue's own SIFT models also use
the descriptor size). Shapes: B = batch, D = descriptor size, M / N =
keypoints of image 0 / 1, h = 4 heads.
"""

from __future__ import annotations

import copy

import torch
from einops import rearrange
from torch import nn

from ..shared04 import relative_homography
from ..supervision import assignment_nll, point_matches_from_homography
from .base import MatchingModel, batch_features, points_of_matches
from .lightglue import filter_matches


def mlp(channels: list[int]) -> nn.Sequential:
    """1x1 Conv1d layers with BatchNorm + ReLU between them (not after the last)."""
    layers = []
    for i in range(1, len(channels)):
        layers.append(nn.Conv1d(channels[i - 1], channels[i], kernel_size=1))
        if i < len(channels) - 1:
            layers += [nn.BatchNorm1d(channels[i]), nn.ReLU()]
    return nn.Sequential(*layers)


def normalize_keypoints(keypoints: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """(B, N, 2) px -> centred, divided by 0.7 x the longer side; size (B, 2) = (W, H)."""
    size = size.to(keypoints)
    return (keypoints - size[:, None] / 2) / (size.max(1).values * 0.7)[:, None, None]


class KeypointEncoder(nn.Module):
    """(x, y, score) -> D (channels first)."""

    def __init__(self, dim: int, layers: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__()
        self.encoder = mlp([3, *layers, dim])
        nn.init.constant_(self.encoder[-1].bias, 0.0)

    def forward(self, keypoints: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([rearrange(keypoints, "b n c -> b c n"), scores[:, None]], 1)  # (B, 3, N)
        return self.encoder(inputs)  # (B, D, N)


class MultiHeadedAttention(nn.Module):
    """Attention with the official channel split (channel = head dim x heads, head fastest)."""

    def __init__(self, heads: int, dim: int) -> None:
        super().__init__()
        self.heads = heads
        self.merge = nn.Conv1d(dim, dim, kernel_size=1)
        self.proj = nn.ModuleList([copy.deepcopy(self.merge) for _ in range(3)])

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        q, k, v = [rearrange(layer(x), "b (d h) n -> b d h n", h=self.heads)
                   for layer, x in zip(self.proj, (query, key, value))]
        scores = torch.einsum("bdhn,bdhm->bhnm", q, k) / q.shape[1] ** 0.5
        out = torch.einsum("bhnm,bdhm->bdhn", scores.softmax(-1), v)
        return self.merge(rearrange(out, "b d h n -> b (d h) n"))


class AttentionalPropagation(nn.Module):
    """Message from ``source`` to ``x``; returns the update MLP([x, message])."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.attn = MultiHeadedAttention(heads, dim)
        self.mlp = mlp([dim * 2, dim * 2, dim])
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([x, self.attn(x, source, source)], 1))


class AttentionalGNN(nn.Module):
    """Alternating self / cross layers (residual)."""

    def __init__(self, dim: int, names: list[str]) -> None:
        super().__init__()
        self.layers = nn.ModuleList([AttentionalPropagation(dim, 4) for _ in names])
        self.names = names

    def forward(self, desc0: torch.Tensor, desc1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for layer, name in zip(self.layers, self.names):
            source0, source1 = (desc0, desc1) if name == "self" else (desc1, desc0)
            desc0, desc1 = desc0 + layer(desc0, source0), desc1 + layer(desc1, source1)
        return desc0, desc1


def log_optimal_transport(scores: torch.Tensor, alpha: torch.Tensor, iterations: int) -> torch.Tensor:
    """Sinkhorn in the log domain with a dustbin row / column of score alpha.

    Args:
        scores: (B, M, N).

    Returns:
        (B, M+1, N+1) log assignment, scaled so that a full match has probability 1.
    """
    b, m, n = scores.shape
    ms, ns = scores.new_tensor(m), scores.new_tensor(n)
    couplings = torch.cat([torch.cat([scores, alpha.expand(b, m, 1)], -1),
                           torch.cat([alpha.expand(b, 1, n), alpha.expand(b, 1, 1)], -1)], 1)
    norm = -(ms + ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])[None].expand(b, -1)  # rows: M points + dustbin
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])[None].expand(b, -1)
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iterations):
        u = log_mu - torch.logsumexp(couplings + v[:, None], dim=2)
        v = log_nu - torch.logsumexp(couplings + u[:, :, None], dim=1)
    return couplings + u[:, :, None] + v[:, None] - norm


class SuperGlueModel(MatchingModel):
    """P1 SuperGlue.

    Args:
        dim: Descriptor size of the features (128 for SIFT).
        layers: Self + cross layer pairs (official 9).
        sinkhorn_iterations / filter_threshold: glue-factory defaults (50 / 0.2).
        positive / negative: Ground-truth thresholds in px (as P2).
    """

    def __init__(self, dim: int = 128, layers: int = 9, sinkhorn_iterations: int = 50,
                 filter_threshold: float = 0.2, positive: float = 3.0, negative: float = 3.0) -> None:
        super().__init__()
        self.dim, self.iterations, self.filter_threshold = dim, sinkhorn_iterations, filter_threshold
        self.positive, self.negative = positive, negative
        self.kenc = KeypointEncoder(dim)
        self.gnn = AttentionalGNN(dim, ["self", "cross"] * layers)
        self.final_proj = nn.Conv1d(dim, dim, kernel_size=1)
        self.bin_score = nn.Parameter(torch.tensor(1.0))

    def log_assignment(self, f0: dict, f1: dict, size0: torch.Tensor, size1: torch.Tensor) -> torch.Tensor:
        """(B, M+1, N+1) log assignment."""
        desc0 = rearrange(f0["descriptors"], "b n d -> b d n")
        desc1 = rearrange(f1["descriptors"], "b n d -> b d n")
        desc0 = desc0 + self.kenc(normalize_keypoints(f0["keypoints"], size0), f0["keypoint_scores"])
        desc1 = desc1 + self.kenc(normalize_keypoints(f1["keypoints"], size1), f1["keypoint_scores"])
        desc0, desc1 = self.gnn(desc0, desc1)
        scores = torch.einsum("bdn,bdm->bnm", self.final_proj(desc0), self.final_proj(desc1)) / self.dim ** 0.5
        return log_optimal_transport(scores, self.bin_score, self.iterations)

    def match(self, features0, features1, image0, image1):
        f0 = {k: v[None] for k, v in features0.items()}
        f1 = {k: v[None] for k, v in features1.items()}
        size0 = torch.tensor([[image0.shape[-1], image0.shape[-2]]], device=image0.device)
        size1 = torch.tensor([[image1.shape[-1], image1.shape[-2]]], device=image1.device)
        matches0, _ = filter_matches(self.log_assignment(f0, f1, size0, size1), self.filter_threshold)
        return points_of_matches(features0, features1, matches0[0])

    def training_loss(self, batch, step):
        f0, f1 = batch_features(batch, 0), batch_features(batch, 1)
        height, width = batch["images"].shape[-2:]
        size = torch.tensor([[width, height]], device=batch["images"].device).expand(len(batch["images"]), -1)
        truth = point_matches_from_homography(f0["keypoints"], f1["keypoints"],
                                              relative_homography(batch["homographies"], 0, 1),
                                              self.positive, self.negative)
        loss, logs = assignment_nll(self.log_assignment(f0, f1, size, size), truth, joint_negative_count=True)
        logs["bin_score"] = self.bin_score.item()
        return loss.mean(), logs
