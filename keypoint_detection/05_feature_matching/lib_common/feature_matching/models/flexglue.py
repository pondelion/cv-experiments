"""P3: FlexGlue (Lindenberger et al., 2026), sparse-to-dense matching with covisibility.

Own implementation following the official inference code (cvg/FlexGlue,
``flexglue.py``, ``utils/modules.py``, ``utils/ops.py``); the training losses
follow the paper (Sec. 3.4, App. D.2), since the official training code is
not released. Module names of the matcher match the official ones so that
its weights load for the equivalence test.

Pipeline (one image pair):

1. Dense features at stride 8 (256 channels) of each image, resized to
   512 x 512 (squashed, official): the shared DINOv3 ConvNeXt-T stages + the
   official head (``LinearConvHead``: stride-4 stage unshuffled to stride 8,
   1x1 projections of the coarser stages, MLP, LayerNorm). Official: ConvNeXt-B.
2. Tokens = projected features (512 wide) of every cell; 9 layers of
   self-attention (rotary encoding of the cell centres, q / k LayerNorm) and
   cross-attention (no position) over all tokens of both images.
3. Readout per layer (``MatchHead``): a query point of image i reads its
   token (bilinear) and compares it (cosine, 64-dim projection, learned
   temperature) with all tokens of image j. The 1.5-entmax probabilities in
   the 3 x 3 cells around the best cell give the expected position; a small
   MLP on the tokens at the query and at that position adds a sub-cell
   offset (soft-argmax over 17 bins per axis, +-1 cell). Confidence =
   matchability (sigmoid) x the window mass. A covisibility vote per token
   (sigmoid, averaged) says whether the two images show the same scene.
4. Inference (official default with keypoints in both images): each
   keypoint is matched to its predicted point (both directions
   concatenated); kept if confidence >= 0.1, the reverse prediction lands
   within 3 px (cycle check, pixels of the 512 x 512 input) and both points
   lie inside the images.

Training (paper): queries = one random point per 16 x 16 cell of the
512 x 512 input; for every layer (heads 0..L, averaged) the loss is
10 x Fenchel-Young loss of the 1.5-entmax against the bilinear weights of the
true position over its 4 surrounding cells + generalised Charbonnier loss
(alpha 0.5, c 0.24 px) of the refined position (coarse position detached,
only targets within +-1 cell) + balanced BCE of the matchability (is the
true position inside the other image); with negative pairs (one image
flipped horizontally, as the paper's fine-tuning stage) also a balanced BCE
of the covisibility votes, and no matching losses on those pairs.

Shapes: B = batch, D = 512, h = 8 heads, d = 64, P = cells of one image
(64 x 64 at 512 px), Q = query points, C = 256 feature channels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..shared04 import DINOV3, TimmStages, relative_homography
from ..supervision import warp_points
from .base import MatchingModel


# ---------------------------------------------------------------- geometry helpers
def normalize(points: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Pixels (B, ..., 2) of a (W, H) image (size (B, 2)) -> [-1, 1] (image edges at -1 / 1)."""
    size = size.view(size.shape[0], *[1] * (points.dim() - 2), 2)
    return points / size * 2 - 1


def denormalize(points: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Inverse of ``normalize``."""
    size = size.view(size.shape[0], *[1] * (points.dim() - 2), 2)
    return (points + 1) / 2 * size


def cell_centres(h: int, w: int, device) -> torch.Tensor:
    """(h*w, 2) normalised (x, y) centres of an h x w grid (row-major)."""
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([(x + 0.5) / w, (y + 0.5) / h], -1).flatten(0, 1) * 2 - 1


def sample(features: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinear (B, C, H, W) at normalised points (B, Q, 2) -> (B, Q, C) (border padding)."""
    out = F.grid_sample(features, points[:, None], "bilinear", padding_mode="border", align_corners=False)
    return rearrange(out, "b c 1 q -> b q c")


# ---------------------------------------------------------------- 1.5-entmax
def sorted_entmax15_threshold(ys: torch.Tensor) -> torch.Tensor:
    """Threshold tau of 1.5-entmax, p = (y - tau)_+^2, from scores sorted descending (..., K) -> (..., 1)."""
    rho = torch.arange(1, ys.shape[-1] + 1, device=ys.device, dtype=ys.dtype)
    mean = ys.cumsum(-1) / rho
    mean_sq = ys.square().cumsum(-1) / rho
    delta = (1 - rho * (mean_sq - mean.square())) / rho
    # sqrt of max(delta, 0) whose gradient is 0 (not 0 x inf = NaN) where delta <= 0
    positive = delta > 0
    tau = mean - torch.where(positive, torch.where(positive, delta, torch.ones_like(delta)).sqrt(), 0.0)
    support = (tau <= ys).sum(-1, keepdim=True)
    return tau.gather(-1, support - 1)


def entmax15_logits_threshold(logits: torch.Tensor, k: int = 512) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scaled scores y = (z - max) / 2, their threshold and the argmax index, as the official readout.

    Returns:
        y (B, Q, P), tau (B, Q, 1), best (B, Q, 1).
    """
    if logits.shape[-1] > k:  # maximum and threshold from the same top-k
        top_values, top_index = logits.topk(k, dim=-1)
        best_value, best = top_values[..., :1], top_index[..., :1]
        return (logits - best_value) / 2, sorted_entmax15_threshold((top_values - best_value) / 2), best
    best_value, best = logits.max(-1, keepdim=True)
    y = (logits - best_value) / 2
    return y, sorted_entmax15_threshold(y.sort(-1, descending=True).values), best


def window_readout(logits: torch.Tensor, grid: torch.Tensor, hw: tuple[int, int],
                   radius: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Expected position (B, Q, 2) and probability mass (B, Q) in the 3 x 3 cells around the argmax."""
    y, tau, best = entmax15_logits_threshold(logits)
    h, w = hw
    r = torch.arange(-radius, radius + 1, device=y.device)
    ny = (best // w)[..., None] + r[:, None]  # (B, Q, 1, 1) + (3, 1) -> (B, Q, 3, 1)
    nx = (best % w)[..., None] + r[None, :]  # (B, Q, 1, 1) + (1, 3) -> (B, Q, 1, 3)
    inside = ((ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)).flatten(-2)  # (B, Q, 3, 3) -> (B, Q, 9)
    window = (ny.clamp(0, h - 1) * w + nx.clamp(0, w - 1)).flatten(-2)
    p = (y.gather(-1, window) - tau).clamp_min(0).square()
    position = (p[..., None] * grid[window]).sum(-2) / p.sum(-1, keepdim=True)
    return position, (p * inside).sum(-1)


def entmax15(logits: torch.Tensor) -> torch.Tensor:
    """Full 1.5-entmax probabilities of z (training): p = ((z / 2 - tau)_+)^2."""
    y = logits / 2
    y = y - y.max(-1, keepdim=True).values
    tau = sorted_entmax15_threshold(y.sort(-1, descending=True).values)
    return (y - tau).clamp_min(0).square()


def fenchel_young_entmax15(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fenchel-Young loss of 1.5-entmax (paper Eq. 2): <p - w, z> + H(p) - H(w), H = Tsallis entropy.

    Args:
        logits / target: (..., P), target sums to 1.

    Returns:
        (...,) loss; its gradient w.r.t. the logits is p - w.
    """
    alpha = 1.5
    p = entmax15(logits)
    tsallis = lambda q: (1 - q.pow(alpha).sum(-1)) / (alpha * (alpha - 1))  # noqa: E731
    return ((p - target) * logits).sum(-1) + tsallis(p) - tsallis(target)


def charbonnier(x: torch.Tensor, alpha: float = 0.5, c: float = 0.24) -> torch.Tensor:
    """Generalised Charbonnier (Barron) loss of distances x."""
    return abs(alpha - 2) / alpha * (((x / c) ** 2 / abs(alpha - 2) + 1) ** (alpha / 2) - 1)


def balanced_bce(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of the BCE over positives and over negatives (each half), over masked entries; scalar."""
    loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    pos, neg = (labels & mask).float(), (~labels & mask).float()
    return 0.5 * (loss * pos).sum() / pos.sum().clamp(min=1) + 0.5 * (loss * neg).sum() / neg.sum().clamp(min=1)


# ---------------------------------------------------------------- dense descriptor
class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of (B, C, H, W)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(super().forward(rearrange(x, "b c h w -> b h w c")), "b h w c -> b c h w")


class LinearConvHead(nn.Module):
    """Official stride-8 head on the 4 ConvNeXt stages (strides 4, 8, 16, 32)."""

    def __init__(self, in_dims: tuple[int, ...], dim: int = 512, out_dim: int = 256) -> None:
        super().__init__()
        fine_in, *coarse_in = in_dims
        c4 = dim // 4
        self.stem = nn.Sequential(LayerNorm2d(fine_in), nn.Conv2d(fine_in, c4, 3, padding=1), LayerNorm2d(c4),
                                  nn.GELU())
        self.norms = nn.ModuleList(LayerNorm2d(c) for c in coarse_in)
        self.fine_proj = nn.Conv2d(4 * c4, dim, 1)
        self.projs = nn.ModuleList(nn.Conv2d(c, dim, 1, bias=False) for c in coarse_in)
        self.mlp = nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.down = nn.Conv2d(dim, out_dim, 1)
        self.out_norm = LayerNorm2d(out_dim)

    def forward(self, stages: list[torch.Tensor]) -> torch.Tensor:
        fine, *coarse = stages
        h, w = coarse[0].shape[-2:]
        x = self.fine_proj(F.pixel_unshuffle(self.stem(fine), 2))  # stride 4 -> 8
        for norm, proj, c in zip(self.norms, self.projs, coarse):
            c = proj(norm(c))
            x = x + (F.interpolate(c, (h, w), mode="bilinear", align_corners=False) if c.shape[-2:] != (h, w) else c)
        return self.out_norm(self.down(x + self.mlp(x)))


class DenseDescriptor(nn.Module):
    """Image (B, 3, H, W) in [0, 1] -> stride-8 features (B, 256, s/8, s/8) of the s x s resized image."""

    def __init__(self, backbone: str, pretrained: bool, resize: tuple[int, int] = (512, 512)) -> None:
        super().__init__()
        self.backbone = TimmStages(backbone, pretrained)
        self.head = LinearConvHead(self.backbone.channels)
        self.resize = resize

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images, self.resize, mode="bilinear", align_corners=False)
        return self.head(self.backbone(x))


# ---------------------------------------------------------------- transformer
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = rearrange(x, "... (d two) -> two ... d", two=2)
    return rearrange(torch.stack([-x2, x1]), "two ... d -> ... (d two)")


def ffn(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.LayerNorm(2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))


def mlp(dims: list[int]) -> nn.Sequential:
    """Linear layers with LayerNorm + ReLU between them."""
    layers = []
    for i in range(1, len(dims)):
        layers.append(nn.Linear(dims[i - 1], dims[i]))
        if i < len(dims) - 1:
            layers += [nn.LayerNorm(dims[i]), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class FourierEncoding(nn.Module):
    """Cell centre (P, 2) -> rotary (cos, sin) (2, P, d) of a learned projection, each value twice."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.Wr = nn.Linear(2, dim // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.Wr(x)
        return torch.stack([projected.cos(), projected.sin()]).repeat_interleave(2, dim=-1)


class SelfBlock(nn.Module):
    """Self-attention with q / k LayerNorm per head and rotary positions; x + MLP([x, norm(message)])."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.Wqkv = nn.Linear(dim, 3 * dim)
        self.q_norm, self.k_norm = nn.LayerNorm(dim // heads), nn.LayerNorm(dim // heads)
        self.out_proj = nn.Linear(dim, dim)
        self.message_norm = nn.LayerNorm(dim)
        self.ffn = ffn(dim)

    def forward(self, x: torch.Tensor, encoding: torch.Tensor) -> torch.Tensor:
        q, k, v = rearrange(self.Wqkv(x), "b p (h d three) -> three b h p d", h=self.heads, three=3)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        q, k = q * encoding[0] + rotate_half(q) * encoding[1], k * encoding[0] + rotate_half(k) * encoding[1]
        message = self.out_proj(rearrange(F.scaled_dot_product_attention(q, k, v), "b h p d -> b p (h d)"))
        return x + self.ffn(torch.cat([x, self.message_norm(message)], -1))


class CrossBlock(nn.Module):
    """Cross-attention (shared q / k projection, LayerNorm per head, no positions)."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.to_qk, self.to_v, self.to_out = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.qk_norm = nn.LayerNorm(dim // heads)
        self.message_norm = nn.LayerNorm(dim)
        self.ffn = ffn(dim)

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        split = lambda t: rearrange(t, "b p (h d) -> b h p d", h=self.heads)  # noqa: E731
        qk0, qk1 = self.qk_norm(split(self.to_qk(x0))), self.qk_norm(split(self.to_qk(x1)))
        v0, v1 = split(self.to_v(x0)), split(self.to_v(x1))
        merge = lambda t: self.to_out(rearrange(t, "b h p d -> b p (h d)"))  # noqa: E731
        m0 = merge(F.scaled_dot_product_attention(qk0.to(v0.dtype), qk1.to(v0.dtype), v1))
        m1 = merge(F.scaled_dot_product_attention(qk1.to(v0.dtype), qk0.to(v0.dtype), v0))
        return (x0 + self.ffn(torch.cat([x0, self.message_norm(m0)], -1)),
                x1 + self.ffn(torch.cat([x1, self.message_norm(m1)], -1)))


class TransformerLayer(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.self_attn = SelfBlock(dim, heads)
        self.cross_attn = CrossBlock(dim, heads)

    def forward(self, x0, x1, encoding0, encoding1):
        return self.cross_attn(self.self_attn(x0, encoding0), self.self_attn(x1, encoding1))


# ---------------------------------------------------------------- readout head
class OffsetHead(nn.Module):
    """Sub-cell offset: soft-argmax over 17 bins per axis spanning +-1 cell -> normalised (B, Q, 2)."""

    def __init__(self, dim: int, hidden: int = 256, bins: int = 16) -> None:
        super().__init__()
        self.bins = bins
        self.query_encoder, self.match_encoder = mlp([dim, hidden, hidden]), mlp([dim, hidden, hidden])
        self.head = mlp([2 * hidden, 2 * hidden, 2 * (bins + 2)])  # the last bin per axis is unused (official)

    def forward(self, f_query: torch.Tensor, f_match: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        x = torch.cat([self.query_encoder(f_query), self.match_encoder(f_match)], -1)
        logits = rearrange(self.head(x), "b q (xy k) -> b q xy k", xy=2)[..., : self.bins + 1]
        bins = torch.arange(self.bins + 1, device=x.device, dtype=x.dtype)
        delta = ((logits.softmax(-1) * bins).sum(-1) / self.bins - 0.5) * 2  # (B, Q, 2) in cells, [-1, 1]
        return torch.stack([delta[..., 0] * 2 / hw[1], delta[..., 1] * 2 / hw[0]], -1)


class MatchHead(nn.Module):
    """Readout of one layer (no matchability / covisibility on the raw features, layer 0)."""

    def __init__(self, dim: int, search_dim: int, cross: bool) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(10.0))
        self.to_search = nn.Linear(dim, search_dim)
        self.matchability = nn.Linear(dim, 1) if cross else None
        self.offset_head = OffsetHead(dim)
        self.covisibility = nn.Linear(dim, 1) if cross else None

    def forward(self, points_i: torch.Tensor, cf_i: torch.Tensor, cf_j: torch.Tensor) -> dict:
        """Normalised query points (B, Q, 2) of image i -> prediction in image j.

        Args:
            cf_i / cf_j: Tokens as maps (B, D, h, w).

        Returns:
            point (B, Q, 2) normalised in j, coarse (B, Q, 2) before the offset, logits (B, Q, P),
            matchability_logit (B, Q) or None, confidence (B, Q).
        """
        hw = cf_j.shape[-2:]
        search = F.normalize(self.to_search(rearrange(cf_j, "b c h w -> b (h w) c")), dim=-1)
        f_query = sample(cf_i, points_i)
        query = F.normalize(self.to_search(f_query), dim=-1)
        logits = query @ search.mT * self.temperature
        grid = cell_centres(*hw, logits.device)
        coarse, mass = window_readout(logits, grid, hw)
        point = coarse + self.offset_head(f_query, sample(cf_j, coarse), hw)
        out = {"point": point, "coarse": coarse, "logits": logits, "matchability_logit": None, "confidence": mass}
        if self.matchability is not None:
            out["matchability_logit"] = self.matchability(f_query)[..., 0]
            out["confidence"] = torch.sigmoid(out["matchability_logit"]) * mass
        return out


# ---------------------------------------------------------------- model
class FlexGlueModel(MatchingModel):
    """P3 FlexGlue (keypoints from the fixed SIFT features, image features from the shared backbone).

    Args:
        input_dim / dim / search_dim / layers / heads: Official sizes (256 / 512 / 64 / 9 / 8).
        resize: Descriptor input size (official 512 x 512).
        filter_threshold / max_distance_px: Official inference gates (0.1, 3 px cycle error).
        query_cell: Training query grid pitch in px of the resized input (paper: 16).
        negative_fraction: Fraction of training pairs turned into negatives by flipping view 1.
        backbone / pretrained_backbone: Shared backbone.
    """

    def __init__(self, input_dim: int = 256, dim: int = 512, search_dim: int = 64, layers: int = 9, heads: int = 8,
                 resize: tuple[int, int] = (512, 512), filter_threshold: float = 0.1, max_distance_px: float = 3.0,
                 query_cell: int = 16, negative_fraction: float = 0.0, backbone: str = DINOV3,
                 pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.descriptor = DenseDescriptor(backbone, pretrained_backbone, tuple(resize))
        self.resize = tuple(resize)
        self.filter_threshold, self.max_distance_px = filter_threshold, max_distance_px
        self.query_cell, self.negative_fraction = query_cell, negative_fraction
        self.input_proj = nn.Linear(input_dim, dim)
        self.posenc = FourierEncoding(dim // heads)
        self.transformers = nn.ModuleList(TransformerLayer(dim, heads) for _ in range(layers))
        self.heads = nn.ModuleList(MatchHead(dim, search_dim, cross=k > 0) for k in range(layers + 1))

    def token_maps(self, features0: torch.Tensor, features1: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Token maps (B, D, h, w) of both images after 0..L layers."""
        hw0, hw1 = features0.shape[-2:], features1.shape[-2:]
        encoding0 = self.posenc(cell_scaled(hw0, features0.device))  # (2, P0, d)
        encoding1 = self.posenc(cell_scaled(hw1, features1.device))
        x0 = self.input_proj(rearrange(features0, "b c h w -> b (h w) c"))
        x1 = self.input_proj(rearrange(features1, "b c h w -> b (h w) c"))
        as_map = lambda x, hw: rearrange(x.float(), "b (h w) c -> b c h w", h=hw[0])  # noqa: E731
        maps = [(as_map(x0, hw0), as_map(x1, hw1))]
        for layer in self.transformers:
            x0, x1 = layer(x0, x1, encoding0, encoding1)
            maps.append((as_map(x0, hw0), as_map(x1, hw1)))
        return maps

    def covisibility_score(self, layer: int, cf0: torch.Tensor, cf1: torch.Tensor) -> torch.Tensor:
        """(B,) mean covisibility vote of all tokens after ``layer`` (1 for the raw features)."""
        head = self.heads[layer].covisibility
        if head is None:
            return cf0.new_ones(cf0.shape[0])
        tokens = torch.cat([rearrange(cf0, "b c h w -> b (h w) c"), rearrange(cf1, "b c h w -> b (h w) c")], 1)
        return torch.sigmoid(head(tokens)).mean((1, 2))

    def match(self, features0, features1, image0, image1):
        sizes = [torch.tensor([[im.shape[-1], im.shape[-2]]], device=im.device, dtype=torch.float32)
                 for im in (image0, image1)]
        keypoints = [features0["keypoints"][None].float(), features1["keypoints"][None].float()]
        return self.match_dense_features(self.descriptor(image0[None]), self.descriptor(image1[None]), keypoints, sizes)

    def match_dense_features(self, dense0: torch.Tensor, dense1: torch.Tensor, keypoints: list, sizes: list):
        """Matches from the stride-8 features (1, 256, h, w) of both images.

        Args:
            keypoints: [(1, N0, 2), (1, N1, 2)] pixels; sizes: [(1, 2), (1, 2)] = (W, H) of the images.
        """
        resized = torch.tensor([[self.resize[1], self.resize[0]]], device=dense0.device, dtype=torch.float32)
        maps = self.token_maps(dense0, dense1)
        cf, head = maps[-1], self.heads[-1]
        points0, points1 = [], []
        for i, j in ((0, 1), (1, 0)):
            query = normalize(keypoints[i], sizes[i])
            forward = head(query, cf[i], cf[j])
            confidence = forward["confidence"]
            valid = torch.ones_like(confidence, dtype=torch.bool)
            if self.max_distance_px:  # reverse prediction from the predicted point (official cycle check)
                back = head(forward["point"], cf[j], cf[i])
                error = (denormalize(back["point"], resized) - denormalize(query, resized)).norm(dim=-1)
                valid &= error < self.max_distance_px
                confidence = (confidence * back["confidence"]).sqrt()
            # inside both images (official border check with a 0 px margin, in resized pixels)
            for p in (query, forward["point"]):
                q = denormalize(p, resized)
                valid &= ((q > 0) & (q < resized[:, None])).all(-1)
            keep = (valid & (confidence > self.filter_threshold))[0]
            predicted = denormalize(forward["point"], sizes[j])[0]
            pair = (keypoints[i][0][keep], predicted[keep])
            points0.append(pair[i])
            points1.append(pair[j])
        return torch.cat(points0), torch.cat(points1)

    def training_loss(self, batch, step):
        images = batch["images"]
        b, _, _, height, width = images.shape
        homography = relative_homography(batch["homographies"], 0, 1)  # view 0 px -> view 1 px
        negative = torch.rand(b, device=images.device) < self.negative_fraction
        view1 = torch.where(negative[:, None, None, None], images[:, 1].flip(-1), images[:, 1])
        maps = self.token_maps(self.descriptor(images[:, 0]), self.descriptor(view1))
        size = torch.tensor([[width, height]], device=images.device, dtype=torch.float32).expand(b, -1)
        rh, rw = self.resize
        resized = torch.tensor([[rw, rh]], device=images.device, dtype=torch.float32).expand(b, -1)
        # queries: one random point per query_cell x query_cell cell of the resized input, in normalised units
        gh, gw = rh // self.query_cell, rw // self.query_cell
        y, x = torch.meshgrid(torch.arange(gh, device=images.device), torch.arange(gw, device=images.device),
                              indexing="ij")
        cells = torch.stack([x, y], -1).reshape(1, -1, 2).float()
        jitter = torch.rand(b, cells.shape[1], 2, device=images.device)
        queries = (cells + jitter) / torch.tensor([gw, gh], device=images.device) * 2 - 1  # (B, Q, 2)
        homographies = {(0, 1): homography, (1, 0): torch.linalg.inv(homography)}
        total, logs = 0.0, {}
        for layer, (cf0, cf1) in enumerate(maps):
            head = self.heads[layer]
            layer_loss = 0.0
            for i, j in ((0, 1), (1, 0)):
                out = head(queries, (cf0, cf1)[i], (cf0, cf1)[j])
                truth = normalize(warp_points(denormalize(queries, size), homographies[(i, j)]), size)
                visible = (truth.abs() < 1).all(-1) & ~negative[:, None]
                hw = (cf0, cf1)[j].shape[-2:]
                target = bilinear_cell_weights(truth, hw)  # (B, Q, P)
                coarse = fenchel_young_entmax15(out["logits"], target)
                coarse = (coarse * visible).sum() / visible.sum().clamp(min=1)
                # refined position = detached coarse position + offset (paper Eq. 3), error in resized px,
                # only for targets within +-1 cell of the coarse position (the offset range)
                refined = out["coarse"].detach() + (out["point"] - out["coarse"])
                error_px = (denormalize(refined, resized) - denormalize(truth, resized)).norm(dim=-1)
                cells = torch.tensor([hw[1], hw[0]], device=images.device)
                within = (((out["coarse"].detach() - truth).abs() * cells / 2) <= 1).all(-1) & visible
                fine = (charbonnier(error_px) * within).sum() / within.sum().clamp(min=1)
                layer_loss = layer_loss + 10 * coarse + fine
                if out["matchability_logit"] is not None:  # label: the true point is inside the other image
                    keep = ~negative[:, None].expand_as(visible)
                    layer_loss = layer_loss + balanced_bce(out["matchability_logit"], visible, keep)
            if head.covisibility is not None and self.negative_fraction > 0:
                tokens = torch.cat([rearrange(cf0, "b c h w -> b (h w) c"), rearrange(cf1, "b c h w -> b (h w) c")], 1)
                votes = head.covisibility(tokens)[..., 0]
                labels = (~negative)[:, None].expand_as(votes)
                layer_loss = layer_loss + balanced_bce(votes, labels, torch.ones_like(labels))
            total = total + layer_loss / 2
            if layer == len(maps) - 1:
                logs = {"last_layer": float(layer_loss.detach()) / 2}
        loss = total / len(maps)
        logs["loss"] = float(loss)
        return loss, logs


def cell_scaled(hw: tuple[int, int], device) -> torch.Tensor:
    """Cell centres scaled by the longer grid side (official ``cell_centers(h, w, scale=(max, max))``)."""
    h, w = hw
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    side = max(hw)
    return torch.stack([(x + 0.5) / side, (y + 0.5) / side], -1).flatten(0, 1) * 2 - 1


def bilinear_cell_weights(points: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Bilinear weights (B, Q, h*w) of normalised points over the 4 surrounding cell centres."""
    h, w = hw
    x = (points[..., 0] + 1) / 2 * w - 0.5  # cell coordinates (centre of cell k at k)
    y = (points[..., 1] + 1) / 2 * h - 0.5
    x0, y0 = x.floor().clamp(0, w - 1), y.floor().clamp(0, h - 1)
    fx, fy = (x - x0).clamp(0, 1), (y - y0).clamp(0, 1)
    x1, y1 = (x0 + 1).clamp(max=w - 1), (y0 + 1).clamp(max=h - 1)
    weights = torch.zeros(*points.shape[:-1], h * w, device=points.device)
    for cx, cy, wt in ((x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)), (x0, y1, (1 - fx) * fy),
                       (x1, y1, fx * fy)):
        weights.scatter_add_(-1, (cy * w + cx).long()[..., None], wt[..., None])
    return weights
