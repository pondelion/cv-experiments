"""RDD: Robust Feature Detector and Descriptor using Deformable Transformer (Chen et al., CVPR 2025).

Own implementation following the official code (xtcpete/rdd, Apache-2.0),
configuration ``configs/cvpr.yaml`` (ResNet-50 backbone). Parameter names
follow the official modules so that weights can be copied for the test.

How RDD works:
    * Descriptor: ImageNet ResNet-50 (frozen BatchNorm) features at 1/4 ...
      1/32 plus one extra 1/64 level, projected to 256-d and mixed by a
      4-layer multi-scale deformable-attention encoder (each position attends
      to 8 learned sampling points on each of the 5 levels). The levels are
      summed at 1/4 -> dense 256-d descriptors; a small head predicts a
      "matchability" map at 1/4.
    * Detector: a separate light CNN (ALIKE-like) giving a full-resolution
      score map; keypoints by NMS + soft-argmax (DKD, radius 2).

Training (two stages, as official):
    1. descriptor: dense 1/4 correspondences; focal dual-softmax loss on L2-
       normalised descriptors (scale 20, weight 5) + focal BCE of the
       matchability map at the corresponding cells.
    2. detector: descriptor frozen; ALIKE losses on 512 detections + equally
       many random points: peakiness (0.5), reprojection L1 (1) and score-map
       repeatability from the frozen descriptors' dual-softmax (0.5).

Shapes: B = batch, N = points, H x W = image, h x w = map size, C = 256.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange
from torch import nn
from torchvision.models import ResNet50_Weights, resnet
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops import FrozenBatchNorm2d

from ..data import relative_homography
from ..geometry import inside, warp_points
from .aliked import DKD, nms_points, pairwise_distance
from .backbones import DINOV3, TimmStages
from .base import LocalFeatureModel

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- descriptor network

class ResNetEncoder(nn.Module):
    """ResNet-50 layer1..layer4 outputs (strides 4, 8, 16, 32) with frozen BatchNorm."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        model = resnet.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None,
                                norm_layer=FrozenBatchNorm2d)
        self.body = IntermediateLayerGetter(model, {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"})


class Backbone(nn.Module):
    """ImageNet normalisation + ResNet-50 (official ``Backbone``)."""

    num_channels = (256, 512, 1024, 2048)

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(pretrained)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        return list(self.encoder.body((image - self.mean) / self.std).values())


def sine_position(b: int, h: int, w: int, dim: int, device) -> torch.Tensor:
    """DETR sine position encoding, normalised to [0, 2 pi] (no padding).

    Returns:
        (B, dim, h, w): first half encodes y, second half x.
    """
    half = dim // 2
    y = (torch.arange(1, h + 1, device=device, dtype=torch.float32) - 0.5) / (h + 1e-6) * 2 * math.pi
    x = (torch.arange(1, w + 1, device=device, dtype=torch.float32) - 0.5) / (w + 1e-6) * 2 * math.pi
    frequencies = 10000 ** (2 * (torch.arange(half, device=device) // 2) / half)

    def encode(values: torch.Tensor) -> torch.Tensor:
        angles = values[:, None] / frequencies                                 # (n, half)
        return torch.stack([angles[:, 0::2].sin(), angles[:, 1::2].cos()], -1).flatten(1)

    pos_y = encode(y)[:, None, :].expand(h, w, half)
    pos_x = encode(x)[None, :, :].expand(h, w, half)
    return rearrange(torch.cat([pos_y, pos_x], -1), "h w c -> 1 c h w").expand(b, -1, -1, -1)


def sample_and_mix(grids: torch.Tensor, weights: torch.Tensor, *level_values: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of every level at the sampling points, weighted and summed.

    Args:
        grids: ((B M), L, Q, P, 2) grid_sample coordinates.
        weights: ((B M), 1, Q, (L P)) attention weights.
        level_values: L tensors ((B M), D, h_l, w_l).

    Returns:
        ((B M), D, Q).
    """
    sampled = [F.grid_sample(v, grids[:, level], mode="bilinear", padding_mode="zeros", align_corners=False)
               for level, v in enumerate(level_values)]                               # L x ((B M), D, Q, P)
    return (torch.stack(sampled, -2).flatten(-2) * weights).sum(-1)


class MSDeformAttn(nn.Module):
    """Multi-scale deformable attention (Deformable DETR), pure PyTorch sampling.

    Each query predicts, per head and level, ``n_points`` offsets around its
    reference point and softmax weights over all levels x points; the output
    is the weighted sum of bilinearly sampled values.
    """

    def __init__(self, d_model: int = 256, n_levels: int = 5, n_heads: int = 8, n_points: int = 8) -> None:
        super().__init__()
        self.n_levels, self.n_heads, self.n_points = n_levels, n_heads, n_points
        self.chunk = 4096  # queries per recomputed chunk
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Official initialisation: offsets start on rays in n_heads directions, at distances 1..n_points."""
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        angles = torch.arange(self.n_heads, dtype=torch.float32) * (2 * math.pi / self.n_heads)
        directions = torch.stack([angles.cos(), angles.sin()], -1)
        directions = directions / directions.abs().max(-1, keepdim=True).values
        grid = directions[:, None, None, :].repeat(1, self.n_levels, self.n_points, 1)
        grid = grid * torch.arange(1, self.n_points + 1, dtype=torch.float32)[None, None, :, None]
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.flatten())
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(self, query: torch.Tensor, reference: torch.Tensor, value: torch.Tensor,
                shapes: list[tuple[int, int]]) -> torch.Tensor:
        """
        Args:
            query: (B, Q, C) (features + positions).
            reference: (B, Q, 2) normalised reference points (x, y) in [0, 1].
            value: (B, S, C) flattened features of all levels.
            shapes: (h, w) per level.

        Returns:
            (B, Q, C).
        """
        b, q, _ = query.shape
        m, lv, p = self.n_heads, self.n_levels, self.n_points
        values = rearrange(self.value_proj(value), "b s (m d) -> b s m d", m=m)
        offsets = rearrange(self.sampling_offsets(query), "b q (m l p two) -> b q m l p two", m=m, l=lv, p=p)
        weights = F.softmax(rearrange(self.attention_weights(query), "b q (m lp) -> b q m lp", m=m), -1)
        weights = rearrange(weights, "b q m (l p) -> (b m) 1 q (l p)", l=lv)
        normaliser = torch.tensor([[w, h] for h, w in shapes], device=query.device, dtype=query.dtype)  # (L, 2)
        locations = reference[:, :, None, None, None, :] + offsets / normaliser[None, None, None, :, None, :]
        grids = rearrange(2 * locations - 1, "b q m l p two -> (b m) l q p two")   # grid_sample coordinates
        starts = [sum(hh * ww for hh, ww in shapes[:level]) for level in range(len(shapes))]
        level_values = [rearrange(values[:, s:s + h * w], "b (h w) m d -> (b m) d h w", h=h, w=w)
                        for s, (h, w) in zip(starts, shapes)]
        # The official CUDA kernel does not keep the sampled values for the backward pass; here the
        # queries are processed in chunks whose sampling is recomputed in backward (same result,
        # memory of one chunk instead of B x heads x 32 x queries x 40 samples per layer).
        outputs = []
        for s in range(0, q, self.chunk):
            args = (grids[:, :, s:s + self.chunk], weights[:, :, s:s + self.chunk], *level_values)
            if torch.is_grad_enabled():
                outputs.append(torch.utils.checkpoint.checkpoint(sample_and_mix, *args, use_reentrant=False))
            else:
                outputs.append(sample_and_mix(*args))
        output = torch.cat(outputs, -1)                                              # ((B M), D, Q)
        return self.output_proj(rearrange(output, "(b m) d q -> b q (m d)", b=b))


class EncoderLayer(nn.Module):
    """Deformable self-attention + FFN, post-norm (official ``DeformableTransformerEncoderLayer``)."""

    def __init__(self, d_model: int = 256, d_ffn: int = 1024, dropout: float = 0.1, n_levels: int = 5,
                 n_heads: int = 8, n_points: int = 8, activation: str = "gelu") -> None:
        super().__init__()
        self.activation = {"gelu": F.gelu, "relu": F.relu}[activation]  # RDD gelu, TraqPoint relu
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1, self.dropout2, self.dropout3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.linear1, self.linear2 = nn.Linear(d_model, d_ffn), nn.Linear(d_ffn, d_model)

    def forward(self, src: torch.Tensor, pos: torch.Tensor, reference: torch.Tensor, shapes) -> torch.Tensor:
        src = self.norm1(src + self.dropout1(self.self_attn(src + pos, reference, src, shapes)))
        return self.norm2(src + self.dropout3(self.linear2(self.dropout2(self.activation(self.linear1(src))))))


class Encoder(nn.Module):
    def __init__(self, layers: int, **kwargs) -> None:
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(**kwargs) for _ in range(layers)])


class DeformableTransformer(nn.Module):
    """Encoder over the flattened levels with a learned level embedding."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, layers: int = 4, d_ffn: int = 1024,
                 dropout: float = 0.1, n_levels: int = 5, n_points: int = 8, activation: str = "gelu") -> None:
        super().__init__()
        self.encoder = Encoder(layers, d_model=d_model, d_ffn=d_ffn, dropout=dropout, n_levels=n_levels,
                               n_heads=n_heads, n_points=n_points, activation=activation)
        self.level_embed = nn.Parameter(torch.empty(n_levels, d_model))
        # Official: xavier on every matrix (this also replaces the attention's own offset / weight
        # initialisation, which the RDD code does not restore), normal level embedding.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.level_embed)

    def forward(self, srcs: list[torch.Tensor], positions: list[torch.Tensor]) -> list[torch.Tensor]:
        """Levels (B, C, h_l, w_l) -> encoded levels of the same shapes."""
        shapes = [tuple(s.shape[-2:]) for s in srcs]
        src = torch.cat([rearrange(s, "b c h w -> b (h w) c") for s in srcs], 1)
        pos = torch.cat([rearrange(p, "b c h w -> b (h w) c") + self.level_embed[i] for i, p in enumerate(positions)], 1)
        # Reference point of every position = its cell centre, normalised to [0, 1].
        reference = torch.cat([rearrange(torch.stack(torch.meshgrid(
            (torch.arange(w, device=src.device) + 0.5) / w, (torch.arange(h, device=src.device) + 0.5) / h,
            indexing="xy"), -1), "h w two -> (h w) two") for h, w in shapes])[None].expand(src.shape[0], -1, -1)
        for layer in self.encoder.layers:
            src = layer(src, pos, reference, shapes)
        sizes = [h * w for h, w in shapes]
        return [rearrange(part, "b (h w) c -> b c h w", h=h, w=w) for part, (h, w) in zip(src.split(sizes, 1), shapes)]


def basic_layer(c_in: int, c_out: int) -> nn.Module:
    """1x1 conv (no bias) -> BatchNorm (no affine) -> ReLU (official ``BasicLayer``)."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out, affine=False), nn.ReLU())


class BasicLayer(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.layer = basic_layer(c_in, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class RDDDescriptor(nn.Module):
    """ResNet-50 + 5-level deformable encoder -> (B, 256, H/4, W/4) descriptors and matchability."""

    def __init__(self, pretrained: bool = True, dim: int = 256, n_levels: int = 5, backbone: str = "official") -> None:
        """
        Args:
            pretrained: Pretrained backbone weights.
            backbone: "official" (ImageNet ResNet-50) or a timm model name
                whose 4 stages (1/4 ... 1/32) replace the ResNet-50 layers.
        """
        super().__init__()
        self.transformer = DeformableTransformer(d_model=dim, n_levels=n_levels)
        self.matchibility_head = nn.Sequential(BasicLayer(dim, dim // 2), BasicLayer(dim // 2, dim // 4),
                                               nn.Conv2d(dim // 4, 1, 1), nn.Sigmoid())
        encoder = Backbone(pretrained) if backbone == "official" else TimmStages(backbone, pretrained)
        channels = Backbone.num_channels if backbone == "official" else encoder.channels
        projections = [nn.Sequential(nn.Conv2d(c, dim, 1), nn.GroupNorm(32, dim)) for c in channels]
        projections.append(nn.Sequential(nn.Conv2d(channels[-1], dim, 3, stride=2, padding=1), nn.GroupNorm(32, dim)))
        self.input_proj = nn.ModuleList(projections)
        self.backbone = nn.Sequential(encoder)
        for projection in self.input_proj:
            nn.init.xavier_uniform_(projection[0].weight, gain=1)
            nn.init.constant_(projection[0].bias, 0)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, H, W) RGB in [0, 1] -> descriptors (B, C, H/4, W/4), matchability (B, 1, H/4, W/4)."""
        features = self.backbone[0](image)
        srcs = [projection(f) for projection, f in zip(self.input_proj, features)]
        srcs.append(self.input_proj[-1](features[-1]))                              # extra 1/64 level
        b = image.shape[0]
        positions = [sine_position(b, s.shape[-2], s.shape[-1], s.shape[1], image.device).to(s.dtype) for s in srcs]
        levels = self.transformer(srcs, positions)
        fused = levels[0]
        for level in levels[1:]:
            fused = fused + F.interpolate(level, size=fused.shape[-2:], mode="bilinear", align_corners=False)
        return fused, self.matchibility_head(fused)


# ---------------------------------------------------------------- detector network

class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1, self.bn1 = resnet.conv3x3(c_in, c_out), nn.BatchNorm2d(c_out)
        self.conv2, self.bn2 = resnet.conv3x3(c_out, c_out), nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1, self.bn1 = resnet.conv3x3(c_in, c_out), nn.BatchNorm2d(c_out)
        self.conv2, self.bn2 = resnet.conv3x3(c_out, c_out), nn.BatchNorm2d(c_out)
        self.downsample = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(out + self.downsample(x))


class RDDDetector(nn.Module):
    """Light CNN score map (official ``RDD_detector``, block dims 8 / 16 / 32 / 64)."""

    def __init__(self, dims=(8, 16, 32, 64)) -> None:
        super().__init__()
        hidden = dims[-1]
        self.register_buffer("mean", torch.tensor([0.430, 0.411, 0.296]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.213, 0.156, 0.143]).view(1, 3, 1, 1), persistent=False)
        self.block1 = ConvBlock(3, dims[0])
        self.block2, self.block3, self.block4 = (ResBlock(dims[i], dims[i + 1]) for i in range(3))
        self.conv1, self.conv2, self.conv3, self.conv4 = (resnet.conv1x1(d, hidden // 4) for d in dims)
        self.convhead2 = nn.Sequential(resnet.conv1x1(hidden, 1), nn.Sigmoid())

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, 1, H, W) scores in [0, 1]."""
        x1 = self.block1((image - self.mean) / self.std)                       # 1
        x2 = self.block2(F.max_pool2d(x1, 2))                                  # 1/2
        x3 = self.block3(F.max_pool2d(x2, 4))                                  # 1/8
        x4 = self.block4(F.max_pool2d(x3, 4))                                  # 1/32
        maps = [F.relu(conv(x)) for conv, x in zip((self.conv1, self.conv2, self.conv3, self.conv4), (x1, x2, x3, x4))]
        maps = [maps[0]] + [F.interpolate(m, scale_factor=s, mode="bilinear", align_corners=True)
                            for m, s in zip(maps[1:], (2, 8, 32))]
        return self.convhead2(torch.cat(maps, 1))


# ---------------------------------------------------------------- losses

def coarse_correspondences(homography: torch.Tensor, size: tuple[int, int], stride: int = 4
                           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense 1/stride correspondences, one per cell in both views (official ``spvs_coarse``).

    Args:
        homography: (3, 3) view 0 -> view 1 pixels.
        size: (W, H) of both views.

    Returns:
        cells0 (N, 2) fractional cells of view 0, cells1 (N, 2) integer cells of view 1.
    """
    w, h = size
    ys, xs = torch.meshgrid(torch.arange(h // stride, device=homography.device),
                            torch.arange(w // stride, device=homography.device), indexing="ij")
    cells1 = rearrange(torch.stack([xs, ys], -1).float(), "h w two -> (h w) two")
    pixels0 = warp_points(cells1[None] * stride, torch.linalg.inv(homography)[None])[0]
    good = (pixels0[:, 0] >= 0) & (pixels0[:, 0] < w) & (pixels0[:, 1] >= 0) & (pixels0[:, 1] < h)
    cells0, cells1 = pixels0[good] / stride, cells1[good]
    for view in (0, 1):  # keep one correspondence per cell of view 0, then of view 1
        cells = cells0 if view == 0 else cells1
        index = cells[:, 1].long() * (w // stride) + cells[:, 0].long()
        first = torch.full(((h // stride) * (w // stride),), len(index), device=index.device)
        first = first.scatter_reduce(0, index, torch.arange(len(index), device=index.device), "amin")
        keep = first[first < len(index)]
        cells0, cells1 = cells0[keep], cells1[keep]
    return cells0, cells1


def focal_dual_softmax_loss(desc0: torch.Tensor, desc1: torch.Tensor, scale: float = 20.0) -> torch.Tensor:
    """Focal loss (alpha 0.25, gamma 2) on the dual-softmax probability of the true partners.

    Args:
        desc0, desc1: (N, C), row i of both is a true match.
    """
    similarity = F.normalize(desc0, dim=-1) @ F.normalize(desc1, dim=-1).t() * scale
    probability = (similarity.softmax(0) * similarity.softmax(1)).diagonal()
    return (-0.25 * (1 - probability) ** 2 * probability.log()).mean()


def focal_heatmap_loss(matchability: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Focal BCE (0.25, gamma 2) of a (1, h, w) matchability map; positives at the corresponding cells."""
    labels = torch.zeros_like(matchability)
    labels[0, cells[:, 1].long(), cells[:, 0].long()] = 1.0
    bce = F.binary_cross_entropy(matchability, labels, reduction="none")
    return (0.25 * (1 - torch.exp(-bce)) ** 2 * bce).mean()


@torch.no_grad()
def dual_softmax_repeatability(queries: torch.Tensor, dense: torch.Tensor, pixels: torch.Tensor,
                               temperature: float = 0.1, scale: float = 20.0, chunk: int = 8192) -> torch.Tensor:
    """Dual-softmax match probability of each query with the dense map, read at its warped pixel.

    probability(i, p) = softmax over pixels(s) x softmax over queries(s), with
    s = scale * <query_i, dense_p>; it is mapped to exp((probability - 1) / temperature)
    and bilinearly read at ``pixels[i]``. Computed in chunks of pixels.

    Args:
        queries: (N, C) L2-normalised.
        dense: (C, H, W) L2-normalised.
        pixels: (N, 2) where each query should match.
    """
    c, h, w = dense.shape
    flat = dense.reshape(c, h * w)
    row_max = queries.new_full((len(queries),), -torch.inf)
    row_sum = queries.new_zeros((len(queries),))
    column_lse = queries.new_empty((h * w,))
    for start in range(0, h * w, chunk):
        logits = queries @ flat[:, start:start + chunk] * scale                     # (N, chunk)
        new_max = torch.maximum(row_max, logits.max(1).values)
        row_sum = row_sum * torch.exp(row_max - new_max) + torch.exp(logits - new_max[:, None]).sum(1)
        row_max = new_max
        column_lse[start:start + chunk] = logits.logsumexp(0)
    row_lse = row_max + row_sum.log()
    x0, y0 = pixels[:, 0].floor().long(), pixels[:, 1].floor().long()
    corners = [(x0, y0), (x0, y0 + 1), (x0 + 1, y0), (x0 + 1, y0 + 1)]
    result = torch.zeros(len(queries), device=queries.device)
    for cx, cy in corners:
        weight = (1 - (pixels[:, 0] - cx).abs()) * (1 - (pixels[:, 1] - cy).abs())
        weight = weight * ((cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)).float()
        index = cy.clamp(0, h - 1) * w + cx.clamp(0, w - 1)
        logits = (flat[:, index].t() * queries).sum(1) * scale
        probability = torch.exp(2 * logits - row_lse - column_lse[index]).clamp(1e-6, 1 - 1e-6)
        result = result + weight * torch.exp((probability - 1) / temperature)
    return result


# ---------------------------------------------------------------- model

class RDDModel(LocalFeatureModel):
    """RDD, one training stage per instance.

    Args:
        stage: "descriptor" or "detector".
        descriptor_checkpoint: best.pt of the descriptor stage (detector stage).
        keypoint_checkpoint: best.pt of a P2 ALIKED run. In the descriptor stage the
            detector is untrained, so (as the official validation, which uses the
            public ALIKED) keypoints come from this ALIKED; None = own detector.
        pretrained_backbone: Pretrained backbone weights (official True).
        backbone: timm model name of the descriptor backbone (default: the
            shared DINOv3 ConvNeXt-T, see ``backbones``) or "official" (ImageNet ResNet-50).
        train_top_k: Detections per image in the detector stage (official 512).
        gt_threshold / score_threshold: Detector-stage match distance (px, 5) and score threshold (0.1).

    Class attributes (overridden by TraqPoint, which reuses the descriptor stage):
        descriptor_class, detector_class: Networks built here.
        skip_batch_if_any_short: Descriptor stage: an image pair with < 30
            correspondences skips the whole batch (TraqPoint) instead of only that pair (RDD).
    """

    descriptor_class: type | None = None  # None = RDDDescriptor
    detector_class: type | None = None    # None = RDDDetector
    skip_batch_if_any_short = False

    def __init__(self, stage: str = "descriptor", descriptor_checkpoint: str | None = None,
                 keypoint_checkpoint: str | None = None, pretrained_backbone: bool = True, train_top_k: int = 512,
                 gt_threshold: float = 5.0, score_threshold: float = 0.1, backbone: str = DINOV3) -> None:
        super().__init__()
        self.stage = stage
        self.keypoint_model = None
        if stage == "descriptor" and keypoint_checkpoint is not None:
            from .aliked import ALIKEDModel
            aliked = ALIKEDModel(pretrained_backbone=False)  # weights come from the P2 checkpoint
            aliked.load_state_dict(torch.load(Path(keypoint_checkpoint), map_location="cpu", weights_only=True)["model"])
            object.__setattr__(self, "keypoint_model", aliked.eval().requires_grad_(False))  # not saved with RDD
        self.descriptor = (self.descriptor_class or RDDDescriptor)(pretrained_backbone, backbone=backbone)
        self.detector = (self.detector_class or RDDDetector)()
        self.dkd = DKD(radius=2)
        self.train_top_k, self.gt_threshold, self.score_threshold = train_top_k, gt_threshold, score_threshold
        if descriptor_checkpoint is not None:
            state = torch.load(Path(descriptor_checkpoint), map_location="cpu", weights_only=True)["model"]
            self.load_state_dict(state)
        self.frozen_part().requires_grad_(False)

    def frozen_part(self) -> nn.Module:
        """The detector while training the descriptor, and the other way round."""
        return self.detector if self.stage == "descriptor" else self.descriptor

    def train(self, mode: bool = True) -> "RDDModel":
        """The frozen part stays in eval mode (BatchNorm statistics / dropout)."""
        super().train(mode)
        self.frozen_part().eval()
        return self

    def optim_parameters(self) -> list:
        return [p for p in self.parameters() if p.requires_grad]

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """Official ``extract``: resize to multiples of 32, DKD top-k, bicubic descriptors at 1/4."""
        h, w = image.shape[-2:]
        h32, w32 = h // 32 * 32, w // 32 * 32
        resized = F.interpolate(image, (h32, w32), mode="bilinear", align_corners=False)
        descriptors, _ = self.descriptor(resized)
        if self.keypoint_model is not None:  # descriptor stage (official ``extract_3rd_party``)
            found = self.keypoint_model.to(image.device).extract(resized, max_keypoints)
            pixels, values = found["keypoints"], found["keypoint_scores"]
        else:
            scores = self.detector(resized)
            indices = self.dkd.candidates(scores, max_keypoints, alike_border=True)[0]
            keypoints, values, _ = self.dkd.refine(scores, indices)
            pixels = (keypoints + 1) / 2 * keypoints.new_tensor([w32 - 1, h32 - 1])
        grid = (2 * pixels + 1) / pixels.new_tensor([w32, h32]) - 1                    # align_corners=False
        sampled = F.grid_sample(F.normalize(descriptors, dim=1), grid.view(1, 1, -1, 2), mode="bicubic",
                                align_corners=False)
        return {"keypoints": pixels * pixels.new_tensor([w / w32, h / h32]),
                "descriptors": F.normalize(rearrange(sampled, "1 c 1 n -> n c"), dim=-1),
                "keypoint_scores": values}

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        if self.stage == "descriptor":
            return self.descriptor_loss(batch)
        return self.detector_loss(batch)

    def descriptor_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Focal dual-softmax (x5) + matchability focal BCE (x1, mean of the views), averaged over pairs."""
        images = batch["images"]
        b, _, _, h, w = images.shape
        (f0, m0), (f1, m1) = (self.descriptor(images[:, v]) for v in range(2))
        h01 = relative_homography(batch["homographies"], 0, 1)
        losses, logs, used = [], {"ds": 0.0, "heatmap": 0.0, "matches": 0.0}, 0
        for i in range(b):
            cells0, cells1 = coarse_correspondences(h01[i], (w, h))
            if len(cells0) < 30:
                if self.skip_batch_if_any_short:
                    losses = []
                    break
                continue
            if len(cells0) > 10000:
                keep = torch.randperm(len(cells0), device=cells0.device)[:10000]
                cells0, cells1 = cells0[keep], cells1[keep]
            x0, y0, x1, y1 = cells0[:, 0].long(), cells0[:, 1].long(), cells1[:, 0].long(), cells1[:, 1].long()
            loss_ds = 5.0 * focal_dual_softmax_loss(f0[i, :, y0, x0].t(), f1[i, :, y1, x1].t())
            loss_h = (focal_heatmap_loss(m0[i], cells0) + focal_heatmap_loss(m1[i], cells1)) / 2
            losses.append(loss_ds + loss_h)
            logs["ds"] += loss_ds.item()
            logs["heatmap"] += loss_h.item()
            logs["matches"] += len(cells0)
            used += 1
        if not losses:
            return (f0.sum() + f1.sum() + m0.sum() + m1.sum()) * 0.0, {"skipped": 1.0}
        return torch.stack(losses).mean(), {k: v / used for k, v in logs.items()}

    def detector_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """ALIKE losses with the frozen descriptors: 0.5 peaky + 1 reprojection + 0.5 score-map repeatability."""
        images = batch["images"]
        b, _, _, h, w = images.shape
        wh = images.new_tensor([w - 1, h - 1])
        with torch.no_grad():
            dense = [F.normalize(F.interpolate(self.descriptor(images[:, v])[0], size=(h, w), mode="bilinear",
                                               align_corners=True), dim=1) for v in range(2)]
        scores = [self.detector(images[:, v]) for v in range(2)]
        homographies = (relative_homography(batch["homographies"], 0, 1), relative_homography(batch["homographies"], 1, 0))
        sums = {"pk": images.new_zeros(()), "rp": images.new_zeros(()), "sm": images.new_zeros(())}
        counts = {k: 0 for k in sums}
        matches = 0
        for i in range(b):
            views = []
            for v in range(2):
                score_map = scores[v][i:i + 1]
                detected, _, dispersity = self.dkd.refine(
                    score_map, self.dkd.candidates(score_map, self.train_top_k, alike_border=True)[0])
                points = torch.cat([detected, torch.rand_like(detected) * 2 - 1])        # + random points
                values = F.grid_sample(score_map, points.view(1, 1, -1, 2), mode="bilinear", align_corners=True)[0, 0, 0]
                pixels = (points / 2 + 0.5) * wh
                keep = nms_points(pixels.detach(), values.detach(), self.dkd.radius)
                n = len(detected)
                views.append((pixels[keep], values[keep], dispersity[keep[:n]]))
                # Peakiness of the kept detections with score > threshold.
                valid = values[keep][: int(keep[:n].sum())] > self.score_threshold
                sums["pk"] = sums["pk"] + dispersity[keep[:n]][valid].sum()
                counts["pk"] += int(valid.sum())
            (px0, s0, _), (px1, s1, _) = views
            w01 = warp_points(px0[None], homographies[0][i:i + 1])[0]
            w10 = warp_points(px1[None], homographies[1][i:i + 1])[0]
            ids0, ids1 = torch.where(inside(w01, (w, h)))[0], torch.where(inside(w10, (w, h)))[0]
            if len(ids0) == 0 or len(ids1) == 0:
                continue
            dist = (pairwise_distance(px0[ids0], w10[ids1]) + pairwise_distance(px1[ids1], w01[ids0]).t()) / 2
            dist_l1 = (pairwise_distance(px0[ids0], w10[ids1], p=1) + pairwise_distance(px1[ids1], w01[ids0], p=1).t()) / 2
            row, col = dist.argmin(1), dist.argmin(0)
            a = torch.where(col[row] == torch.arange(len(row), device=row.device))[0]
            a = a[dist[a, row[a]].detach() < self.gt_threshold]
            matches += len(a)
            sa, sb = s0[ids0], s1[ids1]
            valid = (sa[a].detach() > self.score_threshold) & (sb[row[a]].detach() > self.score_threshold)
            sums["rp"] = sums["rp"] + dist_l1[a, row[a]][valid].sum()
            counts["rp"] += int(valid.sum())
            # Score-map repeatability: other view's score at the warped point x own score, weighted by
            # (1 - dual-softmax match probability of the frozen descriptors at that point).
            for (pa, wa, s_own, dense_a, dense_b, scores_b) in (
                    (px0[ids0], w01[ids0], sa, dense[0][i], dense[1][i], scores[1][i:i + 1]),
                    (px1[ids1], w10[ids1], sb, dense[1][i], dense[0][i], scores[0][i:i + 1])):
                grid = (2 * pa / wh - 1).view(1, 1, -1, 2)
                queries = F.normalize(F.grid_sample(dense_a[None], grid, mode="bilinear", align_corners=True)[0, :, 0].t(), dim=-1)
                repeatability = dual_softmax_repeatability(queries, dense_b, wa)
                other = F.grid_sample(scores_b, (2 * wa.detach() / wh - 1).view(1, 1, -1, 2), mode="bilinear",
                                      align_corners=True)[0, 0, 0]
                weight = other * s_own
                if float(weight.sum()) != 0:
                    sums["sm"] = sums["sm"] + ((1 - repeatability) * weight * len(weight) / weight.sum()).sum()
                    counts["sm"] += len(weight)
        losses = {k: sums[k] / max(counts[k], 1) for k in sums}
        loss = 0.5 * losses["pk"] + 1.0 * losses["rp"] + 0.5 * losses["sm"]
        return loss, {**{f"loss_{k}": float(v) for k, v in losses.items()}, "matches_per_pair": matches / b}
