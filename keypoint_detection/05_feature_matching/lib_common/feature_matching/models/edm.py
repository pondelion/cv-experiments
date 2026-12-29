"""P4: EDM, Efficient Deep feature Matching (Li et al., ICCV 2025), detector-free.

Own implementation following the official code (chicleee/EDM: ``edm.py``,
``neck/``, ``head/``, ``utils/supervision.py``, ``losses/edm_loss.py``); module
names match the official ones below the backbone so that its weights load
for the equivalence test.

* Features: 1/8 (128 ch), 1/16 (256), 1/32 (256) maps and a 1/8 fine map
  (two residual blocks on the 1/8 map + 1x1 conv to 256). Official: a small
  ResNet-18 on the grey image; here the shared DINOv3 ConvNeXt-T stages
  (``Pyramid``) on the grey image repeated to 3 channels.
* Correlation Injection Module (neck): 4 attention layers (self, cross, self,
  cross; cosine attention with scale 20, RoPE in the self layers) on the
  1/32 maps of both images; the result is injected into the 1/16 and then
  the 1/8 maps through sigmoid gates + upsampled features + depthwise convs.
* Coarse matching: dual softmax of the 1/8 features (temperature 0.1); the
  top-k rows (k = 35 % of the cells) by their best probability, each with
  its best column.
* Fine matching: for every coarse match, both directions (0 -> 1 and 1 -> 0)
  predict an x and a y offset within the 8 px cell (soft-argmax over 17
  bins in [-0.5, 0.5] cell) and an uncertainty; the direction with the
  lower uncertainty is kept. Matches with coarse probability <= 0.05 or
  outside the images are dropped.
* Training: focal loss on the dual-softmax probabilities of the true cell
  pairs (positives only); for the fine offsets the residual log-likelihood
  estimation loss (Laplace distribution with predicted scale + a RealNVP
  flow), weight 0.2. True cell pairs come from the homography (nearest cell,
  checked by mapping back); up to 32 predicted coarse matches without a
  true offset in the cell are replaced by true pairs (official padding).

Positions are cell indices x 8 (the top-left pixel of the cell), as the
official code. Shapes: B = batch, L / S = 1/8 cells of image 0 / 1, C = 256,
K = coarse matches.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import distributions, nn

from ..shared04 import DINOV3, Pyramid, relative_homography
from ..supervision import warp_points
from .base import MatchingModel, resize_long_side

CELL = 8


def to_grey(images: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) RGB -> (B, 1, H, W) with the ITU-R 601 weights (as kornia / OpenCV)."""
    weights = images.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (images * weights).sum(1, keepdim=True)


# ---------------------------------------------------------------- backbone
class BasicBlock(nn.Module):
    """ResNet basic block (stride 1, same width)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(dim), nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class Backbone(nn.Module):
    """Grey image -> [f8 (128), f16 (256), f32 (256), f8_fine (256)] from the shared backbone."""

    def __init__(self, backbone: str, pretrained: bool, dims: tuple[int, ...] = (128, 256, 256)) -> None:
        super().__init__()
        self.pyramid = Pyramid(backbone, (8, 16, 32), dims, pretrained)
        # official fine branch on the 1/8 map
        self.fine_conv = nn.Sequential(nn.Sequential(BasicBlock(dims[0]), BasicBlock(dims[0])),
                                       nn.Conv2d(dims[0], dims[2], 1, bias=False), nn.BatchNorm2d(dims[2]))

    def forward(self, grey: torch.Tensor) -> list[torch.Tensor]:
        f8, f16, f32 = self.pyramid(grey.expand(-1, 3, -1, -1))
        return [f8, f16, f32, self.fine_conv(f8)]


# ---------------------------------------------------------------- neck
def conv_bn(c_in: int, c_out: int, kernel: int = 1, groups: int = 1, act: nn.Module | None = None) -> nn.Sequential:
    """Conv (no bias) + BatchNorm (+ activation), official ``Conv2d_BN_Act`` names (c, bn, a)."""
    layers = [("c", nn.Conv2d(c_in, c_out, kernel, 1, kernel // 2, groups=groups, bias=False)),
              ("bn", nn.BatchNorm2d(c_out))]
    if act is not None:
        layers.append(("a", act))
    return _named(layers)


def _named(layers: list) -> nn.Sequential:
    sequential = nn.Sequential()
    for name, module in layers:
        sequential.add_module(name, module)
    return sequential


def rope_tables(h: int, w: int, dim: int, ratio: tuple[float, float], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Official 2D sinusoidal RoPE tables (1, h, w, dim), positions 1..h / 1..w scaled by ratio, stored in fp16."""
    i = torch.arange(1, h + 1, device=device, dtype=torch.float32)[:, None, None].expand(h, w, 1) * ratio[0]
    j = torch.arange(1, w + 1, device=device, dtype=torch.float32)[None, :, None].expand(h, w, 1) * ratio[1]
    div = torch.exp(torch.arange(0, dim // 4, device=device).float() * (-math.log(10000.0) / (dim // 4)))
    sin = torch.zeros(h, w, dim // 2, device=device, dtype=torch.float16)
    cos = torch.zeros(h, w, dim // 2, device=device, dtype=torch.float16)
    sin[..., 0::2], sin[..., 1::2] = torch.sin(i * div).half(), torch.sin(j * div).half()
    cos[..., 0::2], cos[..., 1::2] = torch.cos(i * div).half(), torch.cos(j * div).half()
    return cos.repeat_interleave(2, -1)[None], sin.repeat_interleave(2, -1)[None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = rearrange(x, "... (d two) -> two ... d", two=2)
    return rearrange(torch.stack([-x2, x1]), "two ... d -> ... (d two)")


class EncoderLayer(nn.Module):
    """Official ``AG_RoPE_EncoderLayer`` with aggregation size 1 (no pooling)."""

    def __init__(self, dim: int, heads: int, rope: bool) -> None:
        super().__init__()
        self.heads, self.rope = heads, rope
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.merge = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, 2 * dim, bias=False), nn.LeakyReLU(inplace=True),
                                 nn.Linear(2 * dim, dim, bias=False))
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, source: torch.Tensor, rope: tuple | None) -> torch.Tensor:
        """x (B, C, H0, W0), source (B, C, H1, W1) -> updated x."""
        b, c, h0, w0 = x.shape
        query = self.norm1(rearrange(x, "b c h w -> b h w c"))
        src = self.norm1(rearrange(source, "b c h w -> b h w c"))
        q, k, v = self.q_proj(query), self.k_proj(src), self.v_proj(src)
        if self.rope:
            cos, sin = rope
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        split = lambda t: F.normalize(rearrange(t, "b h w (n d) -> b (h w) n d", n=self.heads), dim=3)  # noqa: E731
        qn, kn = split(q), split(k)
        vv = rearrange(v, "b h w (n d) -> b (h w) n d", n=self.heads)
        attention = torch.softmax(20.0 * torch.einsum("blnd,bsnd->blsn", qn, kn), dim=2)
        message = self.merge(rearrange(torch.einsum("blsn,bsnd->blnd", attention, vv), "b l n d -> b l (n d)"))
        message = rearrange(message, "b (h w) c -> b h w c", h=h0)
        out = self.norm2(self.mlp(torch.cat([rearrange(x, "b c h w -> b h w c"), message], -1)))
        return x + rearrange(out, "b h w c -> b c h w")


class LocalFeatureTransformer(nn.Module):
    """self, cross, self, cross on the 1/32 maps (cross updates image 1 with the new image 0)."""

    def __init__(self, dim: int = 256, heads: int = 8, names: tuple[str, ...] = ("self", "cross") * 2) -> None:
        super().__init__()
        self.names = names
        self.layers = nn.ModuleList(EncoderLayer(dim, heads, rope=name == "self") for name in names)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, feat0, feat1, rope0, rope1):
        for layer, name in zip(self.layers, self.names):
            if name == "self":
                feat0, feat1 = layer(feat0, feat0, rope0), layer(feat1, feat1, rope1)
            else:
                feat0 = layer(feat0, feat1, None)
                feat1 = layer(feat1, feat0, None)
        return feat0, feat1


class CIM(nn.Module):
    """Correlation Injection Module."""

    def __init__(self, dims: tuple[int, int, int] = (128, 256, 256), heads: int = 8) -> None:
        super().__init__()
        c = dims[-1]
        self.fc32, self.fc16, self.fc8 = conv_bn(dims[2], c), conv_bn(dims[1], c), conv_bn(dims[0], c)
        self.att32, self.att16 = conv_bn(c, c, act=nn.Sigmoid()), conv_bn(c, c, act=nn.Sigmoid())
        self.dwconv16 = nn.Sequential(conv_bn(c, c, 3, groups=c, act=nn.GELU()), conv_bn(c, c))
        self.dwconv8 = nn.Sequential(conv_bn(c, c, 3, groups=c, act=nn.GELU()), conv_bn(c, c))
        self.loftr_32 = LocalFeatureTransformer(c, heads)

    def inject(self, f8: torch.Tensor, f16: torch.Tensor, f32: torch.Tensor) -> torch.Tensor:
        """1/32 -> 1/16 -> 1/8 with gates (one image or a batch of both)."""
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="bilinear")  # noqa: E731
        f16 = self.dwconv16(self.fc16(f16) * up(self.att32(f32)) + up(f32))
        return self.dwconv8(self.fc8(f8) * up(self.att16(f16)) + up(f16))

    def forward(self, feats0: list, feats1: list, rope0, rope1) -> tuple[torch.Tensor, torch.Tensor]:
        f32_0, f32_1 = self.loftr_32(self.fc32(feats0[2]), self.fc32(feats1[2]), rope0, rope1)
        if feats0[0].shape == feats1[0].shape:  # official: same size -> one batched pass
            out = self.inject(torch.cat([feats0[0], feats1[0]]), torch.cat([feats0[1], feats1[1]]),
                              torch.cat([f32_0, f32_1]))
            return out.chunk(2)
        return self.inject(feats0[0], feats0[1], f32_0), self.inject(feats1[0], feats1[1], f32_1)


# ---------------------------------------------------------------- fine head
def conv1d_bn(c_in: int, c_out: int, act: bool = True) -> nn.Sequential:
    layers = [("c", nn.Conv1d(c_in, c_out, 1, bias=False)), ("bn", nn.BatchNorm1d(c_out))]
    if act:
        layers.append(("a", nn.GELU()))
    return _named(layers)


class RealNVP(nn.Module):
    """Normalising flow of the RLE loss (mmpose / official, 6 coupling layers on 2D)."""

    def __init__(self, channel: int = 64) -> None:
        super().__init__()
        self.register_buffer("loc", torch.zeros(2))
        self.register_buffer("cov", torch.eye(2))
        self.register_buffer("mask", torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32))
        scale = lambda: nn.Sequential(nn.Linear(2, channel), nn.GELU(), nn.Linear(channel, channel), nn.GELU(),  # noqa: E731
                                      nn.Linear(channel, 2), nn.Tanh())
        trans = lambda: nn.Sequential(nn.Linear(2, channel), nn.GELU(), nn.Linear(channel, channel), nn.GELU(),  # noqa: E731
                                      nn.Linear(channel, 2))
        self.s = nn.ModuleList(scale() for _ in range(6))
        self.t = nn.ModuleList(trans() for _ in range(6))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        log_det, z = x.new_zeros(x.shape[0]), x
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det = log_det - s.sum(1)
        return distributions.MultivariateNormal(self.loc, self.cov).log_prob(z) + log_det


class FineMatching(nn.Module):
    """Axis-wise offset classification (17 bins) + uncertainty per direction."""

    def __init__(self, dim: int = 256, bins: int = 16) -> None:
        super().__init__()
        self.bins = bins
        self.query_encoder = nn.Sequential(conv1d_bn(dim, dim), conv1d_bn(dim, dim))
        self.reference_encoder = nn.Sequential(conv1d_bn(dim, dim), conv1d_bn(dim, dim))
        self.merge_qr = nn.Sequential(conv1d_bn(2 * dim, 2 * dim), conv1d_bn(2 * dim, 2 * dim))
        self.x_head = nn.Sequential(conv1d_bn(2 * dim, 2 * dim), nn.Conv1d(2 * dim, bins + 2, 1))
        self.y_head = nn.Sequential(conv1d_bn(2 * dim, 2 * dim), nn.Conv1d(2 * dim, bins + 2, 1))
        self.flow = RealNVP()
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, fine_q, fine_r, coarse_q, coarse_r) -> tuple[torch.Tensor, torch.Tensor]:
        """Features (B, 2K, C) of the query / reference cells -> offset (2BK, 2) in cells, sigma (2BK, 2).

        Rows: all 0 -> 1 directions of the batch, then all 1 -> 0 (official bi-directional order).
        """
        q = self.query_encoder(rearrange(fine_q + coarse_q, "b k c -> b c k"))
        r = self.reference_encoder(rearrange(fine_r + coarse_r, "b k c -> b c k"))
        out = self.merge_qr(torch.cat([q, r], 1))
        rows = []
        for head in (self.x_head, self.y_head):
            logits = rearrange(head(out), "b c k -> b k c")
            forward, backward = logits.chunk(2, dim=1)
            rows.append(torch.cat([forward.reshape(-1, self.bins + 2), backward.reshape(-1, self.bins + 2)]))
        bins = torch.arange(self.bins + 1, device=out.device, dtype=out.dtype)
        coord = torch.stack([(r[:, : self.bins + 1].softmax(1) * bins).sum(1) / self.bins - 0.5 for r in rows], 1)
        sigma = torch.stack([r[:, -1].sigmoid() for r in rows], 1)
        return coord, sigma


# ---------------------------------------------------------------- model
class EDMModel(MatchingModel):
    """P4 EDM.

    Args:
        temperature / threshold: Dual-softmax temperature (0.1), coarse probability gate (outdoor 0.05).
        topk_ratio: Coarse matches = this fraction of the 1/8 cells of image 0 (official advice 0.35).
        train_size: (H, W) of the training views, for the RoPE position scaling (official NPE).
        focal_alpha / focal_gamma / fine_weight / pad: Official loss settings (0.25, 2, 0.2, 32).
        sigma_threshold: Minimum fine score (official outdoor 1e-6).
        max_side: Inference images are shrunk to this longer side (official MegaDepth test size 1152;
            the 1/8 dual softmax at 1600 px would need several GB per pair).
        backbone / pretrained_backbone: Shared backbone.
    """

    uses_features = False

    def __init__(self, temperature: float = 0.1, threshold: float = 0.05, topk_ratio: float = 0.35,
                 train_size: tuple[int, int] = (480, 640), focal_alpha: float = 0.25, focal_gamma: float = 2.0,
                 fine_weight: float = 0.2, pad: int = 32, sigma_threshold: float = 1e-6, max_side: int | None = 1152,
                 backbone: str = DINOV3, pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.max_side = max_side
        self.temperature, self.threshold, self.topk_ratio = temperature, threshold, topk_ratio
        self.train_size, self.sigma_threshold = tuple(train_size), sigma_threshold
        self.focal_alpha, self.focal_gamma, self.fine_weight, self.pad = focal_alpha, focal_gamma, fine_weight, pad
        self.backbone = Backbone(backbone, pretrained_backbone)
        self.neck = CIM()
        self.fine_matching = FineMatching()

    def rope(self, f32: torch.Tensor, image_hw: tuple[int, int]) -> tuple:
        """RoPE tables of a 1/32 map; positions scaled by train / test size (official NPE)."""
        h, w = f32.shape[-2:]
        ratio = (self.train_size[0] / image_hw[0], self.train_size[1] / image_hw[1])
        return rope_tables(h, w, f32.shape[1], ratio, f32.device)

    def features(self, grey0: torch.Tensor, grey1: torch.Tensor):
        """Coarse (B, L, C) / (B, S, C), fine maps and the 1/8 sizes."""
        feats0, feats1 = self.backbone(grey0), self.backbone(grey1)
        c0, c1 = self.neck(feats0, feats1, self.rope(feats0[2], grey0.shape[-2:]),
                           self.rope(feats1[2], grey1.shape[-2:]))
        hw0, hw1 = c0.shape[-2:], c1.shape[-2:]
        flat = lambda t: rearrange(t, "b c h w -> b (h w) c")  # noqa: E731
        return flat(c0), flat(c1), flat(feats0[3]), flat(feats1[3]), hw0, hw1

    def confidence(self, c0: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
        """(B, L, S) dual-softmax probabilities."""
        c0, c1 = c0 / c0.shape[-1] ** 0.5, c1 / c1.shape[-1] ** 0.5
        similarity = torch.einsum("blc,bsc->bls", c0, c1) / self.temperature
        if self.training:
            return similarity.softmax(1) * similarity.softmax(2)
        exp = similarity.exp()  # official inference: exp + L1 normalisation (no max subtraction)
        return F.normalize(exp, p=1, dim=1) * F.normalize(exp, p=1, dim=2)

    def select(self, conf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-k rows by their best probability: b_ids, i_ids, j_ids, mconf (B*k,)."""
        best, best_index = conf.max(2)
        k = max(1, min(int(self.topk_ratio * conf.shape[1]), conf.shape[1]))
        _, i_ids = best.topk(k)
        b_ids = torch.arange(conf.shape[0], device=conf.device)[:, None].expand(-1, k).flatten()
        i_ids = i_ids.flatten()
        j_ids = best_index[b_ids, i_ids]
        return b_ids, i_ids, j_ids, conf[b_ids, i_ids, j_ids]

    def fine(self, f0, f1, c0, c1, b_ids, i_ids, j_ids, batch: int):
        """Offsets / sigmas for both directions of the selected cells."""
        gather = lambda t, ids: t[b_ids, ids].reshape(batch, -1, t.shape[-1])  # noqa: E731
        ff0, ff1, cc0, cc1 = gather(f0, i_ids), gather(f1, j_ids), gather(c0, i_ids), gather(c1, j_ids)
        return self.fine_matching(torch.cat([ff0, ff1], 1), torch.cat([ff1, ff0], 1),
                                  torch.cat([cc0, cc1], 1), torch.cat([cc1, cc0], 1))

    def match(self, features0, features1, image0, image1):
        (image0, scale0), (image1, scale1) = resize_long_side(image0, self.max_side), resize_long_side(image1, self.max_side)
        points0, points1 = self.match_resized(image0, image1)
        return points0 * scale0, points1 * scale1  # official: positions x scale (no half-pixel shift)

    def match_resized(self, image0: torch.Tensor, image1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Matches of two images already at the inference size."""
        grey0, grey1 = to_grey(image0[None]), to_grey(image1[None])
        c0, c1, f0, f1, hw0, hw1 = self.features(grey0, grey1)
        b_ids, i_ids, j_ids, mconf = self.select(self.confidence(c0, c1))
        coord, sigma = self.fine(f0, f1, c0, c1, b_ids, i_ids, j_ids, 1)
        position = lambda ids, w: torch.stack([ids % w, ids // w], 1).float() * CELL  # noqa: E731
        kpts0_c, kpts1_c = position(i_ids, hw0[1]), position(j_ids, hw1[1])
        offset01, offset10 = (coord * CELL).clamp(-CELL / 2, CELL / 2).chunk(2)
        points0 = torch.cat([kpts0_c, kpts0_c + offset10])
        points1 = torch.cat([kpts1_c + offset01, kpts1_c])
        h0, w0 = image0.shape[-2:]
        h1, w1 = image1.shape[-2:]
        inside = lambda p, w, h: (p[:, 0] >= 0) & (p[:, 0] <= w) & (p[:, 1] >= 0) & (p[:, 1] <= h)  # noqa: E731
        keep = (torch.cat([mconf, mconf]) > self.threshold) & inside(points0, w0, h0) & inside(points1, w1, h1)
        score = 1.0 - sigma.mean(-1)
        score01, score10 = score.chunk(2)
        better = torch.cat([score01 > score10, ~(score01 > score10)])  # keep the more certain direction
        keep &= better & (score > self.sigma_threshold)
        return points0[keep], points1[keep]

    def training_loss(self, batch, step):
        images = batch["images"]
        b, _, _, height, width = images.shape
        grey0, grey1 = to_grey(images[:, 0]), to_grey(images[:, 1])
        c0, c1, f0, f1, hw0, hw1 = self.features(grey0, grey1)
        conf = self.confidence(c0, c1)
        homography = relative_homography(batch["homographies"], 0, 1)
        truth = coarse_truth(hw0, hw1, homography)
        # coarse: focal loss on the true cell pairs (sparse supervision)
        positive = truth["conf_gt"] > 0
        p = conf[positive].clamp(1e-6, 1 - 1e-6)
        coarse_loss = (-self.focal_alpha * (1 - p).pow(self.focal_gamma) * p.log()).mean() if positive.any() \
            else conf.sum() * 0
        b_ids, i_ids, j_ids, mconf = self.select(conf.detach())
        i_ids, j_ids = pad_with_truth(b_ids, i_ids, j_ids, truth, self.pad)
        coord, sigma = self.fine(f0, f1, c0, c1, b_ids, i_ids, j_ids, b)
        offset01 = truth["w_pt0"][b_ids, i_ids] - truth["pt1"][j_ids]
        offset10 = truth["w_pt1"][b_ids, j_ids] - truth["pt0"][i_ids]
        target = torch.cat([offset01, offset10])  # px, in [-4, 4] when inside the cell
        valid = (target.abs() < CELL // 2).all(-1)
        target = target / CELL
        if valid.any():
            s = sigma[valid].clamp(1e-6, 1 - 1e-6)
            error = (coord[valid] - target[valid]) / s
            nf_loss = torch.log(s) - self.fine_matching.flow.log_prob(error)[:, None]
            q_log = torch.log(s * 2) + (coord[valid] - target[valid]).abs() / (s + 1e-9)  # Laplace
            fine_loss = (q_log + nf_loss).mean() * self.fine_weight
        else:
            fine_loss = coord.sum() * 0
        loss = coarse_loss + fine_loss
        return loss, {"coarse_focal": coarse_loss.item(), "fine_rle": fine_loss.item(),
                      "true_pairs": positive.float().sum().item() / b, "fine_valid": valid.float().mean().item()}


@torch.no_grad()
def coarse_truth(hw0: tuple[int, int], hw1: tuple[int, int], homography: torch.Tensor) -> dict:
    """Official ``spvs_coarse`` with the homography instead of depth: true cell pairs and warped cell positions."""
    (h0, w0), (h1, w1) = hw0, hw1
    device = homography.device
    grid = lambda h, w: torch.stack(torch.meshgrid(torch.arange(w, device=device), torch.arange(h, device=device),  # noqa: E731
                                                   indexing="xy"), -1).reshape(-1, 2).float() * CELL
    pt0, pt1 = grid(h0, w0), grid(h1, w1)  # (L, 2), (S, 2) px
    b = len(homography)
    w_pt0 = warp_points(pt0[None].expand(b, -1, -1), homography)  # (B, L, 2)
    w_pt1 = warp_points(pt1[None].expand(b, -1, -1), torch.linalg.inv(homography))
    round0, round1 = (w_pt0 / CELL).round().long(), (w_pt1 / CELL).round().long()
    out0 = (round0[..., 0] < 0) | (round0[..., 0] >= w1) | (round0[..., 1] < 0) | (round0[..., 1] >= h1)
    out1 = (round1[..., 0] < 0) | (round1[..., 0] >= w0) | (round1[..., 1] < 0) | (round1[..., 1] >= h0)
    nearest1 = torch.where(out0, 0, round0[..., 0] + round0[..., 1] * w1)
    nearest0 = torch.where(out1, 0, round1[..., 0] + round1[..., 1] * w0)
    loop_back = nearest0.gather(1, nearest1)
    correct = loop_back == torch.arange(h0 * w0, device=device)[None]
    correct[:, 0] = False  # official: ignore the top-left corner (out-of-image cells map to 0)
    conf_gt = torch.zeros(b, h0 * w0, h1 * w1, device=device)
    b_ids, i_ids = torch.where(correct)
    j_ids = nearest1[b_ids, i_ids]
    conf_gt[b_ids, i_ids, j_ids] = 1
    return {"conf_gt": conf_gt, "b_ids": b_ids, "i_ids": i_ids, "j_ids": j_ids, "w_pt0": w_pt0, "w_pt1": w_pt1,
            "pt0": pt0, "pt1": pt1}


@torch.no_grad()
def pad_with_truth(b_ids, i_ids, j_ids, truth: dict, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Official training padding: per pair, replace predicted matches whose true offset is outside the
    cell by random true pairs until ``pad`` matches have a target (in order of the predictions)."""
    i_ids, j_ids = i_ids.clone(), j_ids.clone()
    offset = truth["w_pt0"][b_ids, i_ids] - truth["pt1"][j_ids]
    has_target = (offset.abs() < CELL // 2).all(-1)
    for batch_index in range(int(b_ids.max()) + 1):
        rows = torch.where(b_ids == batch_index)[0]
        missing = pad - int(has_target[rows].sum())
        if missing <= 0:
            continue
        candidates = torch.where(truth["b_ids"] == batch_index)[0]
        candidates = candidates[torch.randperm(len(candidates), device=candidates.device)][:missing]
        free = rows[~has_target[rows]][: len(candidates)]
        i_ids[free] = truth["i_ids"][candidates[: len(free)]]
        j_ids[free] = truth["j_ids"][candidates[: len(free)]]
    return i_ids, j_ids
