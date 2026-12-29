"""Own (non-paper) baselines O1-O4: one change at a time on one backbone
(the shared DINOv3 ConvNeXt-T, ``backbones.Pyramid``; "official" = the small
scratch CNN ``Backbone`` below).

- O1: Harris corners (fixed, rule based) + learned descriptor (1/4 resolution).
- O2: O1 with a learned detector: per 8 x 8 cell, a soft position (softmax over
  the 64 pixels, temperature 0.1) trained to land on the same physical point
  in both views (only pairs already within 4 px, as ALIKE's reprojection loss),
  and a reliability score trained to predict whether that point's descriptor
  finds its true match.
- O3: O2 with the descriptor read from a full-resolution map that fuses all
  four backbone stages (instead of 1/4).
- O4: O3 with transformer self-attention over the whole image at 1/8.

Descriptor loss (all): dual-softmax cross-entropy between random points of
view 0 and their true positions in view 1.

Shapes: B = batch, C = channels, h x w = 1/8 map, N = points, D = 128.
"""

from __future__ import annotations

import kornia
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..data import relative_homography
from ..geometry import inside, sample_map, warp_points
from .backbones import DINOV3, Pyramid
from .base import LocalFeatureModel, l2_normalize, top_keypoints

DIM = 128


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 conv + BatchNorm + ReLU."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Backbone(nn.Module):
    """Four stages at 1, 1/2, 1/4, 1/8 resolution (32, 64, 128, 128 channels)."""

    channels = (32, 64, 128, 128)

    def __init__(self) -> None:
        super().__init__()
        c = self.channels
        self.stages = nn.ModuleList([conv_block(3, c[0]), conv_block(c[0], c[1]), conv_block(c[1], c[2]),
                                     conv_block(c[2], c[3])])

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """(B, 3, H, W) -> features [(B, 32, H, W), (B, 64, H/2, W/2), (B, 128, H/4, W/4), (B, 128, H/8, W/8)]."""
        features, x = [], image
        for i, stage in enumerate(self.stages):
            x = stage(x if i == 0 else F.max_pool2d(x, 2))
            features.append(x)
        return features


class GlobalAttention(nn.Module):
    """Transformer encoder over all 1/8 positions (O4), with learned-free sine positions."""

    def __init__(self, layers: int = 4, heads: int = 4) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(DIM, heads, dim_feedforward=2 * DIM, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)

    @staticmethod
    def positions(h: int, w: int, device: torch.device) -> torch.Tensor:
        """(h * w, DIM) 2D sine encoding (half for x, half for y)."""
        ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        freqs = torch.exp(torch.arange(0, DIM // 4, device=device) * (-4.0 / (DIM // 4)))  # (DIM / 4,)
        parts = []
        for coord in (xs, ys):
            angles = coord.flatten()[:, None].float() * freqs[None]
            parts += [angles.sin(), angles.cos()]
        return torch.cat(parts, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, DIM, h, w) -> same shape."""
        b, _, h, w = x.shape
        tokens = rearrange(x, "b c h w -> b (h w) c") + self.positions(h, w, x.device)[None]
        return rearrange(self.encoder(tokens), "b (h w) c -> b c h w", h=h, w=w)


class OriginalModel(LocalFeatureModel):
    """O1-O4 (see module docstring).

    Args:
        variant: o1 / o2 / o3 / o4.
        points_per_view: Random points per pair for the descriptor loss.
        inverse_temperature: Dual-softmax sharpness.
        harris_nms: NMS radius for O1's Harris corners.
        cell_temperature: Softmax temperature of the in-cell position (O2-O4); 0.1 as ALIKE's soft-argmax (1.0 blurred the points).
        match_threshold: Distance (px) for "true match" in the reliability target.
        backbone: timm model name (shared backbone, see ``backbones``) or
            "official" for the small scratch CNN of this module.
        pretrained_backbone: Load the timm weights.
    """

    def __init__(self, variant: str, points_per_view: int = 1024, inverse_temperature: float = 20.0,
                 harris_nms: int = 4, cell_temperature: float = 0.1, match_threshold: float = 4.0,
                 backbone: str = DINOV3, pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.variant = variant
        self.learned_detector = variant != "o1"
        self.full_resolution = variant in ("o3", "o4")
        self.points_per_view, self.inverse_temperature = points_per_view, inverse_temperature
        self.harris_nms, self.cell_temperature, self.match_threshold = harris_nms, cell_temperature, match_threshold
        # Same 4 maps (1, 1/2, 1/4, 1/8; 32, 64, 128, 128 channels) from either backbone.
        self.backbone = (Backbone() if backbone == "official"
                         else Pyramid(backbone, (1, 2, 4, 8), Backbone.channels, pretrained_backbone))
        c = Backbone.channels
        self.attention = GlobalAttention() if variant == "o4" else None
        if self.full_resolution:
            self.fuse = nn.Conv2d(sum(c), DIM, 3, padding=1)
        else:
            self.fuse = nn.Conv2d(c[2] + c[3], DIM, 3, padding=1)
        self.descriptor_head = nn.Conv2d(DIM, DIM, 1)
        if self.learned_detector:
            self.position_head = nn.Conv2d(c[3], 64, 1)  # 64 pixels of the 8 x 8 cell
            self.fine_position_head = nn.Sequential(nn.Conv2d(c[0], c[0], 3, padding=1), nn.ReLU(), nn.Conv2d(c[0], 1, 1))
            self.reliability_head = nn.Conv2d(c[3], 1, 1)
            ys, xs = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
            self.register_buffer("cell_offsets", torch.stack([xs, ys], -1).reshape(64, 2).float(), persistent=False)

    def dense(self, image: torch.Tensor) -> dict:
        """Dense outputs.

        Returns:
            descriptors (B, D, H', W') unnormalised (H' = H or H / 4), and for
            learned detectors positions (B, h, w, 2) image pixels of each
            cell's point and reliability (B, h, w) logits.
        """
        features = self.backbone(image)
        coarse = features[3]
        if self.attention is not None:
            coarse = self.attention(coarse)
        if self.full_resolution:
            size = features[0].shape[-2:]
            fused = torch.cat([features[0]] + [F.interpolate(f, size=size, mode="bilinear", align_corners=False)
                                               for f in features[1:3]]
                              + [F.interpolate(coarse, size=size, mode="bilinear", align_corners=False)], 1)
        else:
            size = features[2].shape[-2:]
            fused = torch.cat([features[2], F.interpolate(coarse, size=size, mode="bilinear", align_corners=False)], 1)
        out = {"descriptors": self.descriptor_head(F.relu(self.fuse(fused)))}
        if self.learned_detector:
            b, _, h, w = coarse.shape
            logits = self.position_head(coarse)  # (B, 64, h, w)
            # Per-pixel logits from the full-resolution features (B, 32, 8h, 8w) -> (B, 1, 8h, 8w) -> (B, 64, h, w);
            # channel = row * 8 + column of the cell, as cell_offsets. The 1/8 map alone cannot place a point to 1 px.
            fine = self.fine_position_head(features[0])
            logits = logits + rearrange(fine, "b 1 (h ky) (w kx) -> b (ky kx) h w", ky=8, kx=8)
            weights = (logits / self.cell_temperature).softmax(1)  # (B, 64, h, w)
            offset = torch.einsum("bkhw,kc->bhwc", weights, self.cell_offsets)  # (B, h, w, 2) inside the cell
            ys, xs = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device),
                                    indexing="ij")
            origin = torch.stack([xs, ys], -1).float() * 8
            out["positions"] = origin[None] + offset
            out["reliability"] = self.reliability_head(coarse)[:, 0]
        return out

    def describe(self, dense: dict, points: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """(B, N, 2) pixels -> (B, N, D) unit descriptors."""
        return l2_normalize(sample_map(dense["descriptors"], points, size))

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """See ``LocalFeatureModel.extract``."""
        size = (image.shape[-1], image.shape[-2])
        pad_h, pad_w = (-image.shape[-2]) % 8, (-image.shape[-1]) % 8
        padded = F.pad(image, (0, pad_w, 0, pad_h))
        dense = self.dense(padded)
        if self.learned_detector:
            positions = rearrange(dense["positions"], "1 h w two -> (h w) two")
            scores = rearrange(dense["reliability"], "1 h w -> (h w)").sigmoid()
            keep = inside(positions, size)
            positions, scores = positions[keep], scores[keep]
            scores, order = scores.topk(min(max_keypoints, len(scores)))
            keypoints = positions[order]
        else:
            gray = kornia.color.rgb_to_grayscale(image)
            response = kornia.feature.harris_response(gray, k=0.04)
            keypoints, scores = top_keypoints(response, max_keypoints, self.harris_nms, border=4)
        descriptors = self.describe(dense, keypoints[None], size)[0] if len(keypoints) else keypoints.new_zeros(0, DIM)
        return {"keypoints": keypoints, "descriptors": descriptors, "keypoint_scores": scores}

    def descriptor_loss(self, dense0: dict, dense1: dict, homography: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Dual-softmax cross-entropy on random points of view 0 and their true positions in view 1."""
        b = homography.shape[0]
        n = self.points_per_view
        losses = []
        for i in range(b):
            points0 = torch.rand(4 * n, 2, device=homography.device) * homography.new_tensor([size[0] - 1, size[1] - 1])
            points1 = warp_points(points0[None], homography[i:i + 1])[0]
            keep = inside(points1, size)
            points0, points1 = points0[keep][:n], points1[keep][:n]
            if len(points0) < 8:
                continue
            d0 = self.describe({"descriptors": dense0["descriptors"][i:i + 1]}, points0[None], size)[0]
            d1 = self.describe({"descriptors": dense1["descriptors"][i:i + 1]}, points1[None], size)[0]
            similarity = self.inverse_temperature * d0 @ d1.T  # (N, N), diagonal = true pairs
            target = torch.arange(len(d0), device=d0.device)
            losses.append(F.cross_entropy(similarity, target) + F.cross_entropy(similarity.T, target))
        return torch.stack(losses).mean() / 2 if losses else homography.new_zeros(())

    def detector_losses(self, dense0: dict, dense1: dict, homography: torch.Tensor,
                        size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Position consistency (px) and reliability BCE, view 0 -> view 1.

        The point of each view-0 cell is warped into view 1; when the nearest
        point of the 3 x 3 view-1 cells around it is within ``match_threshold``
        px, the two are pulled together (distance in px). The reliability target
        is 1 when that point's descriptor's nearest neighbour among all view-1
        cell points is within ``match_threshold`` px of the warped point.
        """
        b, h, w, _ = dense0["positions"].shape
        points0 = rearrange(dense0["positions"], "b h w two -> b (h w) two")
        points1 = rearrange(dense1["positions"], "b h w two -> b (h w) two")
        warped = warp_points(points0, homography)  # (B, h w, 2)
        cell = (warped.detach() // 8).long()
        # Candidates: the points of the 3 x 3 cells around the cell the warped point falls in -> (B, h w, 9, 2).
        shifts = torch.tensor([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], device=cell.device)
        neighbours = cell[..., None, :] + shifts  # (B, h w, 9, 2)
        index = neighbours[..., 1].clamp(0, h - 1) * w + neighbours[..., 0].clamp(0, w - 1)  # (B, h w, 9)
        candidates = points1.gather(1, rearrange(index, "b n k -> b (n k)")[..., None].expand(-1, -1, 2))
        candidates = rearrange(candidates, "b (n k) two -> b n k two", k=9)
        distance = (warped[..., None, :] - candidates).norm(dim=-1).min(-1).values  # (B, h w), nearest
        # Only pairs that are already near (within match_threshold) are pulled together, as ALIKE's
        # reprojection loss: points without a counterpart (flat cells, other corners) give no position loss.
        valid = inside(warped, size)
        near = valid & (distance.detach() < self.match_threshold)
        position = (distance * near).sum() / near.sum().clamp_min(1)
        with torch.no_grad():
            d0 = self.describe(dense0, points0, size)
            d1 = self.describe(dense1, points1, size)
            nearest = (d0 @ d1.transpose(1, 2)).argmax(-1)  # (B, h w)
            matched = points1.gather(1, nearest[..., None].expand(-1, -1, 2))
            target = ((matched - warped).norm(dim=-1) < self.match_threshold).float()
        logits = rearrange(dense0["reliability"], "b h w -> b (h w)")
        reliability = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
        accuracy = float((target * valid).sum() / valid.sum().clamp_min(1))
        return position, reliability, accuracy

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """Descriptor loss (+ detector losses for O2-O4), both directions."""
        images = batch["images"]
        size = (images.shape[-1], images.shape[-2])
        dense = [self.dense(images[:, v]) for v in range(2)]
        h01 = relative_homography(batch["homographies"], 0, 1)
        h10 = relative_homography(batch["homographies"], 1, 0)
        loss_desc = self.descriptor_loss(dense[0], dense[1], h01, size)
        logs = {"loss_descriptor": float(loss_desc)}
        loss = loss_desc
        if self.learned_detector:
            p01, r01, a01 = self.detector_losses(dense[0], dense[1], h01, size)
            p10, r10, a10 = self.detector_losses(dense[1], dense[0], h10, size)
            position, reliability = (p01 + p10) / 2, (r01 + r10) / 2
            loss = loss + position + reliability
            logs.update(loss_position_px=float(position), loss_reliability=float(reliability),
                        true_match_rate=(a01 + a10) / 2)
        return loss, logs
