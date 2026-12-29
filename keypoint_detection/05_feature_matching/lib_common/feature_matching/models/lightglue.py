"""P2: LightGlue (Lindenberger et al., ICCV 2023), trained as glue-factory's homography stage.

Own implementation following glue-factory's ``matchers/lightglue.py`` (the
official training code); module names match the official ones so that the
official weights load for the equivalence test.

* Input: keypoints normalised by the image size (centre 0, longer side
  [-1, 1]) plus, for SIFT, the raw scale and orientation (``add_scale_ori``,
  as the released SIFT model); descriptors projected 128 -> 256.
* Position: a learned Fourier map of the point gives a rotary encoding of
  queries and keys in the self-attention (relative positions).
* 9 layers of self-attention (within an image) + cross-attention (between
  images, one shared similarity for both directions).
* Each layer can produce an assignment: dual softmax of projected
  descriptors + per-point matchability (sigmoid), giving an (M+1) x (N+1)
  log assignment with an "unmatched" row / column.
* Training: assignment NLL at every layer (deep supervision, layer weights
  gamma^(L-1-i) with gamma = 1) + a confidence head per layer that learns
  whether the layer's matches already equal the final ones (used for early
  stopping at inference; glue-factory evaluates without it).
* Inference: mutual best matches of the last layer with score > 0.1.

Shapes: B = batch, M / N = keypoints of image 0 / 1, D = 256, h = 4 heads,
d = 64 per head, L = layers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..supervision import assignment_nll, point_matches_from_homography
from ..shared04 import relative_homography
from .base import MatchingModel, batch_features, points_of_matches


def normalize_keypoints(keypoints: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """(B, N, 2) px -> centred, divided by half the longer side; size (B, 2) = (W, H)."""
    size = size.to(keypoints)
    return (keypoints - size[:, None] / 2) / (size.max(-1).values / 2)[:, None, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs (x1, x2) -> (-x2, x1) of the last axis."""
    x1, x2 = rearrange(x, "... (d two) -> two ... d", two=2)
    return rearrange(torch.stack([-x2, x1]), "two ... d -> ... (d two)")


def apply_rotary(encoding: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Rotary encoding: encoding (2, B, 1, N, d) = (cos, sin), x (B, h, N, d)."""
    return x * encoding[0] + rotate_half(x) * encoding[1]


class LearnableFourierPositionalEncoding(nn.Module):
    """Point (B, N, P) -> (cos, sin) (2, B, 1, N, d) of a learned projection, each value repeated twice.

    Args:
        inputs: P (2 for x, y; 4 with scale and orientation).
        dim: d (head size).
        gamma: Initial scale of the projection (std gamma^-2).
    """

    def __init__(self, inputs: int, dim: int, gamma: float = 1.0) -> None:
        super().__init__()
        self.Wr = nn.Linear(inputs, dim // 2, bias=False)
        nn.init.normal_(self.Wr.weight.data, mean=0, std=gamma ** -2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.Wr(x)  # (B, N, d/2)
        embedding = torch.stack([projected.cos(), projected.sin()])[:, :, None]  # (2, B, 1, N, d/2)
        return embedding.repeat_interleave(2, dim=-1)  # (2, B, 1, N, d)


def ffn(dim: int) -> nn.Sequential:
    """Update MLP of [x, message] (2D -> D)."""
    return nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.LayerNorm(2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))


class SelfBlock(nn.Module):
    """Self-attention within one image with rotary positions, then x + MLP([x, message])."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.Wqkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.ffn = ffn(dim)

    def forward(self, x: torch.Tensor, encoding: torch.Tensor) -> torch.Tensor:
        # official layout of the projection: (heads, head dim, q/k/v) interleaved
        q, k, v = rearrange(self.Wqkv(x), "b n (h d three) -> three b h n d", h=self.heads, three=3)
        q, k = apply_rotary(encoding, q), apply_rotary(encoding, k)
        context = F.scaled_dot_product_attention(q, k, v)  # (B, h, N, d)
        message = self.out_proj(rearrange(context, "b h n d -> b n (h d)"))
        return x + self.ffn(torch.cat([x, message], -1))


class CrossBlock(nn.Module):
    """Cross-attention between the images with one similarity matrix for both directions."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.to_qk = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.ffn = ffn(dim)

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        split = lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads)  # noqa: E731
        qk0, qk1 = split(self.to_qk(x0)) * self.scale ** 0.5, split(self.to_qk(x1)) * self.scale ** 0.5
        v0, v1 = split(self.to_v(x0)), split(self.to_v(x1))
        similarity = torch.einsum("bhid,bhjd->bhij", qk0, qk1)  # (B, h, M, N)
        message0 = torch.einsum("bhij,bhjd->bhid", similarity.softmax(-1), v1)
        message1 = torch.einsum("bhij,bhid->bhjd", similarity.softmax(-2), v0)
        merge = lambda t: self.to_out(rearrange(t, "b h n d -> b n (h d)"))  # noqa: E731
        x0 = x0 + self.ffn(torch.cat([x0, merge(message0)], -1))
        x1 = x1 + self.ffn(torch.cat([x1, merge(message1)], -1))
        return x0, x1


class TransformerLayer(nn.Module):
    """Self-attention in each image, then cross-attention."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.self_attn = SelfBlock(dim, heads)
        self.cross_attn = CrossBlock(dim, heads)

    def forward(self, desc0, desc1, encoding0, encoding1):
        return self.cross_attn(self.self_attn(desc0, encoding0), self.self_attn(desc1, encoding1))


def sigmoid_log_double_softmax(similarity: torch.Tensor, z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
    """(B, M, N) similarity, (B, M, 1) / (B, N, 1) matchability logits -> (B, M+1, N+1) log assignment."""
    b, m, n = similarity.shape
    certainty = F.logsigmoid(z0) + F.logsigmoid(z1).transpose(1, 2)  # (B, M, N)
    scores = similarity.new_zeros(b, m + 1, n + 1)
    scores[:, :m, :n] = similarity.log_softmax(2) + similarity.log_softmax(1) + certainty
    scores[:, :-1, -1] = F.logsigmoid(-z0[..., 0])
    scores[:, -1, :-1] = F.logsigmoid(-z1[..., 0])
    return scores


class MatchAssignment(nn.Module):
    """Log assignment of one layer: projected descriptors' similarity + matchability."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.matchability = nn.Linear(dim, 1)
        self.final_proj = nn.Linear(dim, dim)

    def forward(self, desc0: torch.Tensor, desc1: torch.Tensor) -> torch.Tensor:
        d = desc0.shape[-1]
        m0, m1 = self.final_proj(desc0) / d ** 0.25, self.final_proj(desc1) / d ** 0.25
        similarity = torch.einsum("bmd,bnd->bmn", m0, m1)
        return sigmoid_log_double_softmax(similarity, self.matchability(desc0), self.matchability(desc1))


def filter_matches(scores: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Mutual best matches above ``threshold`` of a (B, M+1, N+1) log assignment.

    Returns:
        matches0 (B, M) long (-1 = unmatched), their scores (B, M).
    """
    inner = scores[:, :-1, :-1]
    best0, best1 = inner.max(2), inner.max(1)
    index0 = torch.arange(inner.shape[1], device=scores.device)[None]
    mutual0 = index0 == best1.indices.gather(1, best0.indices)
    scores0 = torch.where(mutual0, best0.values.exp(), torch.zeros_like(best0.values))
    valid0 = mutual0 & (scores0 > threshold)
    return torch.where(valid0, best0.indices, -1), scores0


class TokenConfidence(nn.Module):
    """Per point: will this layer's best match equal the final layer's? (sigmoid)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.token = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())

    def loss(self, desc0, desc1, assignment_now, assignment_final) -> torch.Tensor:
        """BCE on the stopped-gradient descriptors (B,)."""
        logit0 = self.token[0](desc0.detach())[..., 0]
        logit1 = self.token[0](desc1.detach())[..., 0]
        now, final = assignment_now.detach(), assignment_final.detach()
        correct0 = final[:, :-1, :].max(-1).indices == now[:, :-1, :].max(-1).indices
        correct1 = final[:, :, :-1].max(-2).indices == now[:, :, :-1].max(-2).indices
        bce = lambda logit, target: F.binary_cross_entropy_with_logits(logit, target.float(), reduction="none")  # noqa: E731
        return (bce(logit0, correct0).mean(-1) + bce(logit1, correct1).mean(-1)) / 2


class LightGlueModel(MatchingModel):
    """P2 LightGlue on the fixed SIFT features.

    Args:
        input_dim: Descriptor size of the features (128 for SIFT).
        dim / layers / heads: Transformer size (official 256 / 9 / 4).
        add_scale_ori: Also encode the keypoint scale and orientation (released SIFT model: True).
        filter_threshold: Match score threshold at inference.
        gamma: Layer weight base of the deep supervision.
        positive / negative: Ground-truth thresholds in px (glue-factory homography: 3 / 3).
    """

    def __init__(self, input_dim: int = 128, dim: int = 256, layers: int = 9, heads: int = 4,
                 add_scale_ori: bool = True, filter_threshold: float = 0.1, gamma: float = 1.0,
                 positive: float = 3.0, negative: float = 3.0) -> None:
        super().__init__()
        self.add_scale_ori, self.filter_threshold, self.gamma = add_scale_ori, filter_threshold, gamma
        self.positive, self.negative = positive, negative
        self.input_proj = nn.Linear(input_dim, dim) if input_dim != dim else nn.Identity()
        self.posenc = LearnableFourierPositionalEncoding(2 + 2 * add_scale_ori, dim // heads)
        self.transformers = nn.ModuleList([TransformerLayer(dim, heads) for _ in range(layers)])
        self.log_assignment = nn.ModuleList([MatchAssignment(dim) for _ in range(layers)])
        self.token_confidence = nn.ModuleList([TokenConfidence(dim) for _ in range(layers - 1)])

    def encode(self, f: dict, size: torch.Tensor) -> torch.Tensor:
        """Positional encoding input (B, N, 2 or 4)."""
        points = normalize_keypoints(f["keypoints"], size)
        if self.add_scale_ori:
            points = torch.cat([points, f["scales"][..., None], f["oris"][..., None]], -1)
        return self.posenc(points)

    def layers(self, f0: dict, f1: dict, size0: torch.Tensor, size1: torch.Tensor) -> list[tuple]:
        """Descriptors after every layer [(desc0 (B, M, D), desc1 (B, N, D))]."""
        encoding0, encoding1 = self.encode(f0, size0), self.encode(f1, size1)
        desc0, desc1 = self.input_proj(f0["descriptors"]), self.input_proj(f1["descriptors"])
        out = []
        for layer in self.transformers:
            desc0, desc1 = layer(desc0, desc1, encoding0, encoding1)
            out.append((desc0, desc1))
        return out

    def match(self, features0, features1, image0, image1):
        f0 = {k: v[None] for k, v in features0.items()}
        f1 = {k: v[None] for k, v in features1.items()}
        size0 = torch.tensor([[image0.shape[-1], image0.shape[-2]]], device=image0.device)
        size1 = torch.tensor([[image1.shape[-1], image1.shape[-2]]], device=image1.device)
        desc0, desc1 = self.layers(f0, f1, size0, size1)[-1]
        matches0, _ = filter_matches(self.log_assignment[-1](desc0, desc1), self.filter_threshold)
        return points_of_matches(features0, features1, matches0[0])

    def training_loss(self, batch, step):
        f0, f1 = batch_features(batch, 0), batch_features(batch, 1)
        height, width = batch["images"].shape[-2:]
        size = torch.tensor([[width, height]], device=batch["images"].device).expand(len(batch["images"]), -1)
        truth = point_matches_from_homography(f0["keypoints"], f1["keypoints"],
                                              relative_homography(batch["homographies"], 0, 1),
                                              self.positive, self.negative)
        outputs = self.layers(f0, f1, size, size)
        n = len(outputs)
        final = self.log_assignment[-1](*outputs[-1])
        total, logs = assignment_nll(final, truth)
        weights, confidence = 1.0, 0.0
        for i in range(n - 1):
            assignment = self.log_assignment[i](*outputs[i])
            nll, _ = assignment_nll(assignment, truth)
            weight = self.gamma ** (n - i - 1) if self.gamma > 0 else i + 1
            total, weights = total + weight * nll, weights + weight
            confidence = confidence + self.token_confidence[i].loss(*outputs[i], assignment, final) / (n - 1)
        loss = (total / weights + confidence).mean()
        logs.update({"last_nll": assignment_nll(final.detach(), truth)[0].mean().item(),
                     "confidence": float(torch.as_tensor(confidence).detach().mean())})
        return loss, logs
