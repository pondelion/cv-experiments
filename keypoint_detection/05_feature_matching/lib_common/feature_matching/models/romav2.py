"""P5 RoMa v2 (Edstedt et al., 2025, arXiv 2511.15706): dense matcher with a frozen image encoder.

Structure of the official code (``vendor/romav2/src/romav2``) with its module names:

1. ``f``: frozen image encoder -> 2 token maps at stride 16 (official: DINOv3 ViT-L
   layers 11 / 17, 1024 channels).
2. ``matcher``: multi-view ViT (``mv_vit``, ViT-B, 12 blocks; even blocks attend over the
   tokens of both images, odd blocks within each image with RoPE) -> cosine-similarity
   softmax of every token of A over the tokens of B (temperature 0.1) -> the expected
   Fourier position embedding of B (``match_emb``) -> DPT head -> warp A -> B and an
   overlap logit at stride 4.
3. ``refiners``: 3 conv refiners at strides 4 / 2 / 1 on CNN features
   (``refiner_features``); each samples B's features at the current warp, adds a local
   correlation, and predicts a warp update, an overlap update and a precision (inverse
   covariance, Cholesky) update.
4. Matches: balanced sampling of 5000 correspondences from both directions (KDE).

Changes for this experiment (see the exp05004 README):

* Encoder = the shared timm DINOv3 ConvNeXt-T (frozen as official): stage 3 (stride 16,
  384 ch) projected to 768 ch by a linear layer (``feature_projection``, the only new
  layer) and stage 4 (stride 32, 768 ch) upsampled x2; so ``dim`` = feature size = 768
  (official 1024, ViT-L).
* Refiner features = ``Pyramid`` of the same ConvNeXt-T (trainable) at strides 1 / 2 / 4
  with 64 / 128 / 256 channels, the channels of the official VGG19-BN.
* Training (not released; from the paper, Sec. 3.3-3.5) on the COCO homography pairs:
  matcher first (``matcher_steps``), then the refiners with the matcher frozen, in one run
  with one learning-rate schedule (official: two runs of 300k steps).

Shapes: B = batch, H x W = image, h x w = token grid (H / 16), D = channels; warps are
(B, h', w', 2) in normalised coordinates [-1, 1] (``align_corners=False``).
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..shared04 import DINOV3, Pyramid, TimmStages, relative_homography
from ..supervision import dense_flow_from_homography
from .base import MatchingModel

# ---------------------------------------------------------------- geometry


def normalized_grid(b: int, h: int, w: int, device) -> torch.Tensor:
    """(B, h, w, 2) pixel centres in normalised coordinates (x, y) (official ``get_normalized_grid``)."""
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device)
    grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1)  # (h, w, 2)
    return grid[None].expand(b, -1, -1, -1)


def bhwc_interpolate(x: torch.Tensor, size: tuple[int, int], mode: str = "bilinear",
                     align_corners: bool | None = False) -> torch.Tensor:
    """F.interpolate of a (B, h, w, C) map."""
    out = F.interpolate(rearrange(x, "b h w c -> b c h w"), size=size, mode=mode, align_corners=align_corners)
    return rearrange(out, "b c h w -> b h w c")


def bhwc_grid_sample(x: torch.Tensor, grid: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    """Sample a (B, h, w, C) map at normalised positions (B, h', w', 2) -> (B, h', w', C)."""
    out = F.grid_sample(rearrange(x, "b h w c -> b c h w"), grid, mode=mode, align_corners=False)
    return rearrange(out, "b c h w -> b h w c")


# ---------------------------------------------------------------- multi-view ViT


def rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[x0 x1 | x2 x3] -> [-x2 -x3 | x0 x1] (official DINOv3 convention: halves, not pairs)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class RopePositionEmbedding(nn.Module):
    """Axial RoPE tables of an h x w grid (official DINOv3 ``RopePositionEmbedding``, base 100,
    coordinates normalised per axis to [-1, 1], tables in bfloat16 as official)."""

    def __init__(self, embed_dim: int, num_heads: int, base: float = 100.0, dtype=torch.bfloat16) -> None:
        super().__init__()
        d_head = embed_dim // num_heads
        self.dtype = dtype
        periods = base ** (2 * torch.arange(d_head // 4, dtype=dtype) / (d_head // 2))
        self.register_buffer("periods", periods, persistent=True)

    def forward(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        """sin, cos (h*w, D_head)."""
        dd = {"device": self.periods.device, "dtype": self.dtype}
        coords_h = torch.arange(0.5, h, **dd) / h
        coords_w = torch.arange(0.5, w, **dd) / w
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), -1).flatten(0, 1)  # (hw, 2) (y, x)
        coords = 2.0 * coords - 1.0
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]  # (hw, 2, D_head / 4)
        angles = angles.flatten(1, 2).tile(2)  # (hw, D_head)
        return torch.sin(angles), torch.cos(angles)


class SelfAttention(nn.Module):
    """Multi-head attention with a fused qkv (official layout "(three heads d)") and optional RoPE."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        # (B, N, 3D) -> 3 x (B, heads, N, D_head)
        q, k, v = rearrange(self.qkv(x), "b n (three h d) -> three b h n d", three=3, h=self.num_heads)
        if rope is not None:  # computed in the dtype of the tables (bfloat16), cast back
            sin, cos = rope
            dtype = q.dtype
            q, k = [((t.to(sin.dtype) * cos) + (rope_rotate_half(t.to(sin.dtype)) * sin)).to(dtype) for t in (q, k)]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(rearrange(out, "b h n d -> b n (h d)"))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SelfAttentionBlock(nn.Module):
    """Pre-norm transformer block (no layer scale, no drop path: official defaults)."""

    def __init__(self, dim: int, num_heads: int, ffn_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * ffn_ratio))

    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class MatchTransformer(nn.Module):
    """Official ``MatchTransformer`` (multiview, alternating attention, RoPE on the per-image blocks)."""

    def __init__(self, in_dim: int, out_dim: int, dim: int = 768, depth: int = 12, num_heads: int = 12) -> None:
        super().__init__()
        self.projector = nn.Linear(in_dim, dim)
        self.output_projector = nn.Linear(dim, out_dim)
        self.blocks = nn.ModuleList(SelfAttentionBlock(dim, num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.rope_embed = RopePositionEmbedding(dim, num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 2, h, w, in_dim) tokens of both images -> (B, 2, h, w, out_dim)."""
        b, v, h, w, _ = x.shape
        x = self.projector(rearrange(x, "b v h w d -> b (v h w) d"))
        for idx, block in enumerate(self.blocks):
            if idx % 2 == 1:  # within each image, with RoPE
                x = rearrange(x, "b (v n) d -> (b v) n d", v=v)
                x = block(x, self.rope_embed(h, w))
                x = rearrange(x, "(b v) n d -> b (v n) d", v=v)
            else:  # over the tokens of both images, no position
                x = block(x, None)
        x = self.output_projector(self.norm(x))
        return rearrange(x, "b (v h w) d -> b v h w d", v=v, h=h)


# ---------------------------------------------------------------- DPT head


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, padding=1)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # official: the first in-place ReLU also changes the skip input, so the skip is relu(x)
        x = F.relu(x)
        return self.conv2(F.relu(self.conv1(x))) + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, has_residual: bool = True) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, 1)
        self.resConfUnit1 = ResidualConvUnit(features) if has_residual else None
        self.resConfUnit2 = ResidualConvUnit(features)

    def forward(self, *xs: torch.Tensor, size=None) -> torch.Tensor:
        output = xs[0]
        if self.resConfUnit1 is not None:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        if size is None:
            size = (output.shape[-2] * 2, output.shape[-1] * 2)
        output = F.interpolate(output, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(output)


class DPTHead(nn.Module):
    """Official ``DPTHead`` (pos_embed False, feature_only False): 4 token maps at stride 16 ->
    maps at strides 4 / 8 / 16 / 32 -> RefineNet fusion -> (B, H / down_ratio, W / down_ratio, out_dim)."""

    def __init__(self, dim_in: int, out_dim: int, patch_size: int = 16, features: int = 256,
                 out_channels: tuple[int, ...] = (256, 512, 1024, 1024), down_ratio: int = 4, amp: bool = True) -> None:
        super().__init__()
        self.patch_size, self.down_ratio, self.out_channels, self.amp = patch_size, down_ratio, out_channels, amp
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList(nn.Conv2d(dim_in, oc, 1) for oc in out_channels)
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, stride=4),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, stride=2),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], 3, stride=2, padding=1),
        ])
        self.scratch = nn.Module()
        for i, oc in enumerate(out_channels, 1):
            setattr(self.scratch, f"layer{i}_rn", nn.Conv2d(oc, features, 3, padding=1, bias=False))
        self.scratch.refinenet1 = FeatureFusionBlock(features)
        self.scratch.refinenet2 = FeatureFusionBlock(features)
        self.scratch.refinenet3 = FeatureFusionBlock(features)
        self.scratch.refinenet4 = FeatureFusionBlock(features, has_residual=False)
        self.scratch.output_conv1 = nn.Conv2d(features, features // 2, 3, padding=1)
        self.scratch.output_conv2 = nn.Sequential(nn.Conv2d(features // 2, 32, 3, padding=1), nn.ReLU(inplace=True),
                                                  nn.Conv2d(32, out_dim, 1))

    def forward(self, tokens: list[torch.Tensor]) -> torch.Tensor:
        """tokens: maps (B, h, w, dim_in), repeated to 4 as official -> (B, H', W', out_dim)."""
        b, h, w, _ = tokens[0].shape
        factor = len(self.out_channels) // len(tokens)
        tokens = [t for t in tokens for _ in range(factor)]
        s = self.scratch
        with torch.autocast(tokens[0].device.type, torch.bfloat16, enabled=self.amp):  # official: bfloat16
            maps = []
            for i, x in enumerate(tokens):
                x = rearrange(self.norm(x), "b h w c -> b c h w")
                maps.append(self.resize_layers[i](self.projects[i](x)))
            layer_rn = [getattr(s, f"layer{i}_rn")(m) for i, m in enumerate(maps, 1)]  # strides 4, 8, 16, 32
            out = s.refinenet4(layer_rn[3], size=layer_rn[2].shape[2:])
            out = s.refinenet3(out, layer_rn[2], size=layer_rn[1].shape[2:])
            out = s.refinenet2(out, layer_rn[1], size=layer_rn[0].shape[2:])
            out = s.refinenet1(out, layer_rn[0])
            out = s.output_conv1(out)
            size = (h * self.patch_size // self.down_ratio, w * self.patch_size // self.down_ratio)
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=True)
        out = s.output_conv2(out.float())  # last convs in float32
        return rearrange(out, "b c h w -> b h w c")


# ---------------------------------------------------------------- matcher


class Matcher(nn.Module):
    """Official ``Matcher``: multi-view ViT, cosine softmax over B, expected position embedding, DPT head."""

    def __init__(self, dim: int = 768, feat_dim: int = 768, num_feature_layers: int = 2, temp: float = 0.1,
                 scale: float = 1.0, depth: int = 12, num_heads: int = 12, amp: bool = True) -> None:
        super().__init__()
        self.amp = amp
        self.register_buffer("omega", 2 * torch.pi * torch.randn(dim // 2, 2))
        self.register_buffer("scale", torch.tensor(scale))
        self.register_buffer("temp", torch.tensor(temp))
        self.mv_vit = MatchTransformer(feat_dim * num_feature_layers, dim, dim, depth, num_heads)
        self.head = DPTHead(dim, 3, down_ratio=4, amp=amp)  # warp (2) + overlap logit (1)

    def match_embedding(self, f_a: torch.Tensor, f_b: torch.Tensor, pos_emb: torch.Tensor):
        """Logits (B, hw_A, hw_B) of A's tokens over B's, and the expected embedding (B, h, w, D)."""
        b, h, w, _ = f_a.shape
        logits = torch.einsum("bxd,byd->bxy", F.normalize(f_a.flatten(1, 2), dim=-1),
                              F.normalize(f_b.flatten(1, 2), dim=-1)) / self.temp
        embedding = torch.einsum("bxy,byd->bxd", logits.softmax(-1), pos_emb.flatten(1, 2))
        return logits, rearrange(embedding, "b (h w) d -> b h w d", h=h)

    def forward(self, f_list_a: list[torch.Tensor], f_list_b: list[torch.Tensor], bidirectional: bool) -> dict:
        """Feature maps (B, h, w, feat_dim) of both images (same grid) -> warps / logits at stride 4."""
        f_a, f_b = torch.cat(f_list_a, -1), torch.cat(f_list_b, -1)
        b, h, w, _ = f_b.shape
        x = normalized_grid(b, h, w, f_b.device)
        x_emb = F.linear(x, self.scale * self.omega)  # (B, h, w, D / 2) random Fourier features
        pos_emb = torch.cat([x_emb.sin(), x_emb.cos()], -1)
        with torch.autocast(f_a.device.type, torch.bfloat16, enabled=self.amp):  # official: bfloat16
            f_mv = self.mv_vit(torch.stack([f_a, f_b], 1))
        f_mv = f_mv.float()  # (B, 2, h, w, D)
        f_mv_a, f_mv_b = f_mv[:, 0], f_mv[:, 1]
        preds = {}
        directions = [("AB", f_list_a, f_mv_a, f_mv_b)] + ([("BA", f_list_b, f_mv_b, f_mv_a)] if bidirectional else [])
        for name, f_list, mine, other in directions:
            logits, embedding = self.match_embedding(mine, other, pos_emb)
            out = self.head([f_list[0], f_list[-1] + mine + embedding])
            preds[f"attn_{name}_logits"] = logits
            preds[f"warp_{name}"], preds[f"confidence_{name}"] = out[..., :2], out[..., 2:]
        return preds


# ---------------------------------------------------------------- refiners


def local_correlation(feature0: torch.Tensor, feature1: torch.Tensor, radius: int, warp: torch.Tensor) -> torch.Tensor:
    """Official native ``local_correlation``: (B, C, h, w) features of A, B's features sampled on a
    (2r+1)^2 grid of steps 2 / h, 2 / w (1 cell) around the warp -> (B, (2r+1)^2, h, w), dot / sqrt(C)."""
    b, c, h, w = feature0.shape
    k = (2 * radius + 1) ** 2
    oy = torch.linspace(-2 * radius / h, 2 * radius / h, 2 * radius + 1, device=feature0.device)
    ox = torch.linspace(-2 * radius / w, 2 * radius / w, 2 * radius + 1, device=feature0.device)
    gy, gx = torch.meshgrid(oy, ox, indexing="ij")
    window = torch.stack([gx, gy], -1).reshape(k, 2)  # (K, 2) (x, y), y-major
    with torch.no_grad():
        coords = rearrange(warp[:, :, :, None] + window, "b h w k two -> b h (w k) two")
        sampled = F.grid_sample(feature1, coords, padding_mode="zeros", align_corners=False)
        sampled = rearrange(sampled, "b c h (w k) -> b c h w k", k=k)
    corr = (feature0[..., None] / c ** 0.5 * sampled).sum(1)  # (B, h, w, K)
    return rearrange(corr, "b h w k -> b k h w")


class Block(nn.Module):
    """Depthwise 5 x 5 conv + BatchNorm + ReLU + 1 x 1 conv (official refiner block)."""

    def __init__(self, dim: int, kernel_size: int = 5, bn_momentum: float = 0.01, amp: bool = True) -> None:
        super().__init__()
        self.amp = amp
        self.conv_depthwise = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.BatchNorm2d(dim, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=True)
        self.conv_pointwise = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, torch.bfloat16, enabled=self.amp):  # official: bfloat16
            return self.conv_pointwise(self.relu(self.norm(self.conv_depthwise(x))))


class ConvRefiner(nn.Module):
    """Official ``ConvRefiner``: warp update (refine_init 4) and overlap + precision (Cholesky) update."""

    def __init__(self, feat_dim: int, proj_dim: int, displacement_emb_dim: int, local_corr_radius: int | None,
                 hidden_blocks: int = 8, refine_init: float = 4.0, amp: bool = True) -> None:
        super().__init__()
        self.local_corr_radius, self.refine_init = local_corr_radius, refine_init
        self.proj = nn.Linear(feat_dim, proj_dim)
        hidden = 2 * proj_dim + displacement_emb_dim + ((2 * local_corr_radius + 1) ** 2 if local_corr_radius else 0)
        self.block1 = Block(hidden, amp=amp)
        self.hidden_blocks = nn.Sequential(*[Block(hidden, amp=amp) for _ in range(hidden_blocks)])
        self.disp_emb = nn.Conv2d(2, displacement_emb_dim, 1)
        self.warp_head = nn.Conv2d(hidden, 2, 1)
        self.confidence_head = nn.Conv2d(hidden, 4, 1)

    def forward(self, f_a: torch.Tensor, f_b: torch.Tensor, prev_warp: torch.Tensor,
                prev_confidence: torch.Tensor | None, scale_factor: torch.Tensor) -> dict:
        """f_a / f_b (B, h, w, feat_dim); prev_warp (B, h, w, 2); prev_confidence (B, h, w, 1 or 4).

        Returns:
            warp (B, h, w, 2), confidence (B, h, w, 4) = overlap logit, precision p00, p10, p11 (pixels).
        """
        b, h, w, _ = f_a.shape
        prev_warp = prev_warp.detach()
        prev_confidence = prev_confidence.detach() if prev_confidence is not None else None
        f_a, f_b = self.proj(f_a.float()), self.proj(f_b.float())
        with torch.no_grad():
            f_ba = bhwc_grid_sample(f_b, prev_warp)
        displacement = prev_warp - normalized_grid(b, h, w, f_a.device)
        emb = self.disp_emb(scale_factor[None, :, None, None] * rearrange(displacement, "b h w c -> b c h w"))
        f_a_map = rearrange(f_a, "b h w c -> b c h w")
        d = [f_a_map, rearrange(f_ba, "b h w c -> b c h w"), emb]
        if self.local_corr_radius is not None:
            d.append(local_correlation(f_a_map, rearrange(f_b, "b h w c -> b c h w"), self.local_corr_radius,
                                       prev_warp))
        z = self.hidden_blocks(self.block1(torch.cat(d, 1))).float()
        delta_warp = rearrange(self.warp_head(z), "b c h w -> b h w c")
        delta = rearrange(self.confidence_head(z), "b c h w -> b h w c")
        warp = prev_warp + delta_warp / (self.refine_init * torch.tensor((w, h), device=z.device))
        l00 = F.softplus(delta[..., 1]) + 1e-6
        l10 = delta[..., 2]
        l11 = F.softplus(delta[..., 3]) + 1e-6
        delta = torch.stack([delta[..., 0], l00 * l00, l00 * l10, l10 * l10 + l11 * l11], -1)
        if prev_confidence is None:
            confidence = delta
        elif prev_confidence.shape[-1] == 4:
            confidence = prev_confidence + delta
        else:  # after the matcher: overlap only
            confidence = delta + F.pad(prev_confidence, (0, 3))
        return {"warp": warp, "confidence": confidence}


def build_refiners(amp: bool = True) -> nn.ModuleDict:
    """Official "roma-4-pow2" refiners in the order 4, 2, 1."""
    return nn.ModuleDict({
        "4": ConvRefiner(256, 192, 79, 3, amp=amp),
        "2": ConvRefiner(128, 48, 23, 1, amp=amp),
        "1": ConvRefiner(64, 12, 8, None, amp=amp),
    })


# ---------------------------------------------------------------- losses (paper Sec. 3.3)


def robust_warp_loss(residual: torch.Tensor, stride: int, c: float = 1e-3, alpha: float = 0.5) -> torch.Tensor:
    """Generalised Charbonnier (ic)^a ((|r| / (ic))^2 + 1)^(a / 2) of (..., 2) normalised residuals."""
    cs = c * stride
    return cs ** alpha * ((residual.norm(dim=-1) / cs) ** 2 + 1) ** (alpha / 2)


def precision_nll(precision: torch.Tensor, residual_px: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL 1/2 r^T P r - 1/2 log det P + log 2 pi of (..., 3) precisions (p00, p10, p11)."""
    p00, p10, p11 = precision.unbind(-1)
    rx, ry = residual_px.unbind(-1)
    quadratic = p00 * rx * rx + 2 * p10 * rx * ry + p11 * ry * ry
    log_det = torch.log((p00 * p11 - p10 * p10).clamp_min(1e-12))
    return 0.5 * quadratic - 0.5 * log_det + math.log(2 * math.pi)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1)


def kde_density(x: torch.Tensor, std: float = 0.1) -> torch.Tensor:
    """Gaussian-kernel density (K,) of each of the (K, 4) points among them (official ``kde``, in float16;
    the K x K distance matrix is ~0.8 GB for the official K = 20000)."""
    x = x.half()
    return (-(torch.cdist(x, x) ** 2) / (2 * std ** 2)).exp().sum(-1)


# ---------------------------------------------------------------- model


class RoMaV2Model(MatchingModel):
    """P5 RoMa v2.

    Args:
        backbone / pretrained_backbone: timm encoder (frozen) and the refiner-feature backbone.
        dim / depth / heads: Multi-view ViT (official ViT-B: 768 / 12 / 12).
        lr_size / hr_size: Square inference sizes of the matcher pass and the second refiner
            pass (official "mega1500" setting: 800 / 1024; no hr pass if None).
        bidirectional / overlap_threshold / num_matches: official "mega1500" setting.
        matcher_steps: Training steps of the matcher stage; later steps train the refiners.
        ema_decay: Refiner EMA (paper: 0.999), used for inference after the refiner stage.
        amp: bfloat16 autocast where the official code uses it (encoder, multi-view ViT, DPT head,
            refiner blocks; refiner features on CUDA only).
    """

    uses_features = False

    def __init__(self, backbone: str = DINOV3, pretrained_backbone: bool = True, dim: int = 768, depth: int = 12,
                 heads: int = 12, lr_size: int = 800, hr_size: int | None = 1024, bidirectional: bool = True,
                 overlap_threshold: float = 0.05, num_matches: int = 5000, matcher_steps: int = 20000,
                 ema_decay: float = 0.999, anchor: int = 512, amp: bool = True) -> None:
        super().__init__()
        self.amp = amp
        self.f = TimmStages(backbone, pretrained_backbone, frozen=True)
        channels = dict(zip(self.f.strides, self.f.channels))
        self.feature_projection = nn.Linear(channels[16], dim)
        assert channels[32] == dim, "stage 4 channels must equal dim"
        self.matcher = Matcher(dim, dim, 2, depth=depth, num_heads=heads, amp=amp)
        self.refiner_features = Pyramid(backbone, (1, 2, 4), (64, 128, 256), pretrained_backbone)
        self.refiners = build_refiners(amp)
        # EMA copies of the refiner stage (features + refiners), no gradients
        self.refiners_ema = copy.deepcopy(self.refiners).requires_grad_(False)
        self.refiner_features_ema = copy.deepcopy(self.refiner_features).requires_grad_(False)
        self.register_buffer("ema_ready", torch.tensor(False))
        self.lr_size, self.hr_size, self.bidirectional = lr_size, hr_size, bidirectional
        self.overlap_threshold, self.num_matches = overlap_threshold, num_matches
        self.matcher_steps, self.ema_decay, self.anchor = matcher_steps, ema_decay, anchor

    # ------------------------------------------------------------ parts
    def encode(self, image: torch.Tensor) -> list[torch.Tensor]:
        """(B, 3, H, W) -> 2 frozen feature maps (B, H / 16, W / 16, dim)."""
        with torch.no_grad(), torch.autocast(image.device.type, torch.bfloat16, enabled=self.amp):
            stages = {s: m.float() for s, m in zip(self.f.strides, self.f(image))}
        s16 = self.feature_projection(rearrange(stages[16], "b c h w -> b h w c"))
        s32 = F.interpolate(stages[32], size=stages[16].shape[-2:], mode="bilinear", align_corners=False)
        return [s16, rearrange(s32, "b c h w -> b h w c")]

    def fine_features(self, image: torch.Tensor, ema: bool) -> dict[int, torch.Tensor]:
        """Refiner features {1, 2, 4: (B, H / s, W / s, C)}."""
        net = self.refiner_features_ema if ema else self.refiner_features
        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp and image.is_cuda):  # official VGG: bf16 on CUDA only
            maps = net(image)
        return {s: rearrange(m, "b c h w -> b h w c") for s, m in zip((1, 2, 4), maps)}

    def refine(self, features_a: dict, features_b: dict, warp: torch.Tensor, confidence: torch.Tensor,
               size: tuple[int, int], ema: bool, zero_precision_at_4: bool) -> list[dict]:
        """One pass of the refiners 4 -> 2 -> 1 at image size (H, W); outputs of every refiner."""
        h, w = size
        scale_factor = torch.tensor((w / self.anchor, h / self.anchor), device=warp.device)
        refiners = self.refiners_ema if ema else self.refiners
        outputs = []
        for key, refiner in refiners.items():
            stride = int(key)
            if zero_precision_at_4 and stride == 4:  # official: the stride-4 precision is absolute
                confidence = torch.cat([confidence[..., :1], torch.zeros_like(confidence[..., 1:])], -1)
            warp = bhwc_interpolate(warp.detach(), (h // stride, w // stride))
            confidence = bhwc_interpolate(confidence.detach(), (h // stride, w // stride))
            out = refiner(features_a[stride], features_b[stride], warp, confidence, scale_factor)
            warp, confidence = out["warp"], out["confidence"]
            outputs.append({"stride": stride, **out})
        return outputs

    def predict(self, image_a_lr, image_b_lr, image_a_hr=None, image_b_hr=None, ema: bool = False) -> dict:
        """Official ``RoMaV2.forward``: final warps / confidences of A -> B (and B -> A)."""
        preds = self.matcher(self.encode(image_a_lr), self.encode(image_b_lr), self.bidirectional)
        directions = ["AB", "BA"] if self.bidirectional else ["AB"]
        state = {d: (preds[f"warp_{d}"], preds[f"confidence_{d}"]) for d in directions}
        for stage, (img_a, img_b) in enumerate([(image_a_lr, image_b_lr), (image_a_hr, image_b_hr)]):
            if img_a is None:
                continue
            fa, fb = self.fine_features(img_a, ema), self.fine_features(img_b, ema)
            zero = image_a_hr is not None and stage == 1
            for d in directions:
                mine, other = (fa, fb) if d == "AB" else (fb, fa)
                last = self.refine(mine, other, *state[d], img_a.shape[-2:], ema, zero)[-1]
                state[d] = (last["warp"], last["confidence"])
        return {f"{k}_{d}": v for d in directions for k, v in zip(("warp", "confidence"), state[d])}

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def match(self, features0, features1, image0, image1):
        resize = lambda im, s: F.interpolate(im[None], size=(s, s), mode="bicubic", align_corners=False,  # noqa: E731
                                             antialias=True)
        lr = [resize(im, self.lr_size) for im in (image0, image1)]
        hr = [resize(im, self.hr_size) for im in (image0, image1)] if self.hr_size else [None, None]
        preds = self.predict(lr[0], lr[1], hr[0], hr[1], ema=bool(self.ema_ready))
        generator = torch.Generator(device=image0.device).manual_seed(0)
        matches = self.sample(preds, self.num_matches, generator)  # (K, 4) normalised
        (h0, w0), (h1, w1) = image0.shape[-2:], image1.shape[-2:]
        to_pixel = lambda x, w, h: torch.stack([(x[:, 0] + 1) / 2 * w, (x[:, 1] + 1) / 2 * h], -1)  # noqa: E731
        return to_pixel(matches[:, :2], w0, h0), to_pixel(matches[:, 2:], w1, h1)

    def sample(self, preds: dict, num: int, generator: torch.Generator) -> torch.Tensor:
        """Official ``sample``: confidence-weighted then KDE-balanced draw of (num, 4) matches (x_A, y_A, x_B, y_B)."""
        overlaps, matches = [], []
        for d in (["AB", "BA"] if self.bidirectional else ["AB"]):
            warp = preds[f"warp_{d}"][0]
            overlap = preds[f"confidence_{d}"][0, ..., 0].sigmoid()
            overlap = torch.where(overlap > self.overlap_threshold, torch.ones_like(overlap), overlap)
            h, w = warp.shape[:2]
            grid = normalized_grid(1, h, w, warp.device)[0]
            pair = torch.cat([grid, warp], -1) if d == "AB" else torch.cat([warp, grid], -1)
            matches.append(pair.reshape(-1, 4))
            overlaps.append(overlap.reshape(-1))
        matches, confidence = torch.cat(matches), torch.cat(overlaps)
        h = preds["warp_AB"].shape[1]
        confidence = confidence * matches.abs().amax(-1).le(1 - 1 / h).float()
        index = torch.multinomial(confidence, 4 * num, replacement=False, generator=generator)
        sampled = matches[index]
        density = kde_density(sampled)
        p = 1 / (density + 1)
        p[density < 10] = 1e-7  # at least ~10 close neighbours
        keep = torch.multinomial(p, min(num, len(sampled)), replacement=False, generator=generator)
        return sampled[keep]

    # ------------------------------------------------------------ training
    @torch.no_grad()
    def update_ema(self) -> None:
        """EMA of the refiner stage (first call copies the weights)."""
        pairs = [(self.refiners_ema, self.refiners), (self.refiner_features_ema, self.refiner_features)]
        decay = self.ema_decay if bool(self.ema_ready) else 0.0
        for ema, live in pairs:
            for pe, p in zip(ema.parameters(), live.parameters()):
                pe.lerp_(p, 1 - decay)
            for be, b in zip(ema.buffers(), live.buffers()):
                be.copy_(b)
        self.ema_ready.fill_(True)

    def truth(self, homography: torch.Tensor, height: int, width: int, stride: int):
        """GT warp (B, h, w, 2) normalised and inside mask (B, h, w) of image A's stride-``stride`` cells."""
        _, points1, inside = dense_flow_from_homography(height, width, stride, homography, (width, height))
        h, w = height // stride, width // stride
        size = torch.tensor([width, height], device=points1.device, dtype=points1.dtype)
        warp = (2 * points1 + 1) / size - 1
        return rearrange(warp, "b (h w) c -> b h w c", h=h), rearrange(inside, "b (h w) -> b h w", h=h)

    def training_loss(self, batch, step):
        images = batch["images"]  # (B, 2, 3, H, W), both views the same size
        height, width = images.shape[-2:]
        homography = relative_homography(batch["homographies"], 0, 1)
        if step < self.matcher_steps:
            return self.matcher_loss(images, homography, height, width)
        return self.refiner_loss(images, homography, height, width)

    def matcher_loss(self, images, homography, height, width):
        """Paper Eq. 2: NLL of the true B token + robust warp loss (stride 4) + 0.1 overlap BCE."""
        preds = self.matcher(self.encode(images[:, 0]), self.encode(images[:, 1]), bidirectional=False)
        # NLL over B's tokens: the token containing the GT position of A's token centre
        warp16, inside16 = self.truth(homography, height, width, 16)
        h16, w16 = height // 16, width // 16
        pixel = (warp16 + 1) / 2 * torch.tensor([width, height], device=images.device) - 0.5
        cell = (pixel / 16 + 1 / 32).floor().long()  # floor((x + 0.5) / 16)
        target = (cell[..., 1].clamp(0, h16 - 1) * w16 + cell[..., 0].clamp(0, w16 - 1)).flatten(1)
        log_p = preds["attn_AB_logits"].log_softmax(-1)  # (B, hw_A, hw_B)
        nll = -log_p.gather(-1, target[..., None])[..., 0]
        nll = masked_mean(nll, inside16.flatten(1).float())
        warp4, inside4 = self.truth(homography, height, width, 4)
        regression = masked_mean(robust_warp_loss(preds["warp_AB"] - warp4, 4), inside4.float())
        overlap = F.binary_cross_entropy_with_logits(preds["confidence_AB"][..., 0], inside4.float())
        loss = nll + regression + 0.1 * overlap
        return loss, {"stage": 0.0, "nll": nll.item(), "warp": regression.item(), "overlap": overlap.item()}

    def refiner_loss(self, images, homography, height, width):
        """Paper Eq. 5 at every refiner: robust warp loss + 0.01 overlap BCE + 0.001 precision NLL,
        with the matcher frozen (inference mode)."""
        self.update_ema()
        self.matcher.eval()
        with torch.no_grad():
            preds = self.matcher(self.encode(images[:, 0]), self.encode(images[:, 1]), bidirectional=False)
        fa, fb = self.fine_features(images[:, 0], False), self.fine_features(images[:, 1], False)
        outputs = self.refine(fa, fb, preds["warp_AB"], preds["confidence_AB"], (height, width), False, False)
        loss, logs = 0.0, {"stage": 1.0}
        for out in outputs:
            s = out["stride"]
            warp_gt, inside = self.truth(homography, height, width, s)
            residual = out["warp"] - warp_gt
            regression = masked_mean(robust_warp_loss(residual, s), inside.float())
            overlap = F.binary_cross_entropy_with_logits(out["confidence"][..., 0], inside.float())
            residual_px = residual.detach() * torch.tensor([width / 2, height / 2], device=images.device)
            close = inside & (residual_px.norm(dim=-1) < 8)
            precision = masked_mean(precision_nll(out["confidence"][..., 1:], residual_px), close.float())
            loss = loss + regression + 1e-2 * overlap + 1e-3 * precision
            logs.update({f"warp_{s}": regression.item(), f"overlap_{s}": overlap.item(),
                         f"precision_{s}": precision.item()})
        return loss, logs

    def train(self, mode: bool = True) -> "RoMaV2Model":
        super().train(mode)
        self.refiners_ema.eval()
        self.refiner_features_ema.eval()
        return self
