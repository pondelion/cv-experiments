"""P2 ALIKED (Zhao et al., IEEE TIM 2023), own implementation.

Network: follows Shiaoming/ALIKED (``nets/aliked.py``, ``nets/blocks.py``);
parameter names match the official state dict so the official weights load
(used in the tests). ALIKED-N16: channels 16 / 32 / 64 / 128, descriptor 128,
SDDH with K = 3 and M = 16 sample positions, SELU, BatchNorm; blocks 3 and 4
use deformable convolutions.

Training: the official ALIKED training code is not public; the authors point
to the ALIKE training code (``ALIKE_code.zip``), whose correspondence search,
keypoint sampling, reprojection loss and dispersity peak loss are used here.
The descriptor and reliability losses are the sparse versions of the ALIKED
paper (Sec. V-C, V-D), because SDDH gives descriptors only at keypoints:
- sparse NRE: for each matched keypoint of view A, cross-entropy of its
  match in softmax((D_B d_A - 1) / 0.1) over the descriptors of all
  keypoints of view B; both directions.
- reliability: sum over matched keypoints of (1 - r) s / sum s with
  r = softmax(D_B d_A / 1) at the match.
Weights: reprojection 1, peak 0.5, descriptor 5, reliability 1.
Keypoints for the losses: top 400 detections + as many random points, then
NMS (ALIKE). Ground-truth matches: mutual nearest warped keypoints within 5 px.

Coordinates: pixel centres are integers (normalised [-1, 1] with
align_corners=True, as the official code).
Shapes: B = batch, N = keypoints, C = feature channels, D = 128, M = 16.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from ..data import relative_homography
from ..geometry import inside, warp_points
from .backbones import LIGHT, Pyramid
from .base import LocalFeatureModel, simple_nms

CONFIGS = {"aliked-t16": (8, 16, 32, 64, 64, 3, 16), "aliked-n16": (16, 32, 64, 128, 128, 3, 16),
           "aliked-n32": (16, 32, 64, 128, 128, 3, 32)}


class DeformableConv2d(nn.Module):
    """3x3 deformable convolution, offsets from a plain conv, clamped to max(H, W) / 4 (official)."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.offset_conv = nn.Conv2d(c_in, 18, 3, padding=1, bias=True)
        self.regular_conv = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        limit = max(x.shape[-2:]) / 4.0
        offset = self.offset_conv(x).clamp(-limit, limit)
        return torchvision.ops.deform_conv2d(x, offset, self.regular_conv.weight, self.regular_conv.bias, padding=(1, 1))


def conv3x3(c_in: int, c_out: int, deformable: bool) -> nn.Module:
    """Plain or deformable 3x3 convolution without bias."""
    return DeformableConv2d(c_in, c_out) if deformable else nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)


class ConvBlock(nn.Module):
    """[conv, BN, SELU] x 2."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1, self.bn1 = conv3x3(c_in, c_out, False), nn.BatchNorm2d(c_out)
        self.conv2, self.bn2 = conv3x3(c_out, c_out, False), nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.selu(self.bn1(self.conv1(x)))
        return F.selu(self.bn2(self.conv2(x)))


class ResBlock(nn.Module):
    """Residual block with a 1x1 projection shortcut."""

    def __init__(self, c_in: int, c_out: int, deformable: bool) -> None:
        super().__init__()
        self.conv1, self.bn1 = conv3x3(c_in, c_out, deformable), nn.BatchNorm2d(c_out)
        self.conv2, self.bn2 = conv3x3(c_out, c_out, deformable), nn.BatchNorm2d(c_out)
        self.downsample = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.selu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.selu(out + self.downsample(x))


class SDDH(nn.Module):
    """Sparse deformable descriptor head: M offsets from the K x K patch, aggregate sampled features."""

    def __init__(self, dim: int, kernel: int, n_pos: int) -> None:
        super().__init__()
        self.kernel, self.n_pos = kernel, n_pos
        self.offset_conv = nn.Sequential(nn.Conv2d(dim, 2 * n_pos, kernel), nn.SELU(),
                                         nn.Conv2d(2 * n_pos, 2 * n_pos, 1))
        self.sf_conv = nn.Conv2d(dim, dim, 1, bias=False)
        self.agg_weights = nn.Parameter(torch.rand(n_pos, dim, dim))

    def patches(self, x: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        """K x K feature patches around integer pixels (official ``get_patches_lg``, clamped inside).

        Args:
            x: (C, H, W).
            pixels: (N, 2) long.

        Returns:
            (N, C, K, K).
        """
        c, h, w = x.shape
        k = self.kernel
        corner = (pixels - k / 2 + 1).long()
        corner[:, 0] = corner[:, 0].clamp(0, w - 1 - k)
        corner[:, 1] = corner[:, 1].clamp(0, h - 1 - k)
        offset = torch.arange(k, device=x.device)
        dy, dx = torch.meshgrid(offset, offset, indexing="ij")
        ys = corner[:, 1, None, None] + dy  # (N, K, K)
        xs = corner[:, 0, None, None] + dx
        return x[:, ys, xs].permute(1, 0, 2, 3)

    def forward(self, x: torch.Tensor, keypoints: list[torch.Tensor]) -> list[torch.Tensor]:
        """Descriptors of normalised keypoints.

        Args:
            x: (B, C, H, W) normalised feature map.
            keypoints: per image (N, 2) in [-1, 1].

        Returns:
            per image (N, D) unit descriptors.
        """
        b, c, h, w = x.shape
        wh = x.new_tensor([w - 1, h - 1])
        limit = max(h, w) / 4.0
        out = []
        for i in range(b):
            pixels = (keypoints[i] / 2 + 0.5) * wh  # (N, 2)
            n = len(pixels)
            offset = self.offset_conv(self.patches(x[i], pixels.long())).clamp(-limit, limit)  # (N, 2M, 1, 1)
            offset = offset[:, :, 0, 0].view(n, 2, self.n_pos).permute(0, 2, 1)  # (N, M, 2)
            positions = 2.0 * (pixels[:, None] + offset) / wh - 1  # (N, M, 2)
            features = F.grid_sample(x[i:i + 1], positions.reshape(1, n * self.n_pos, 1, 2), mode="bilinear",
                                     align_corners=True)  # (1, C, N M, 1)
            features = features.reshape(c, n, self.n_pos, 1).permute(1, 0, 2, 3)  # (N, C, M, 1)
            features = F.selu(self.sf_conv(features))[..., 0]  # (N, C, M)
            out.append(F.normalize(torch.einsum("ncp,pcd->nd", features, self.agg_weights), dim=1))
        return out


class ALIKEDNetwork(nn.Module):
    """Backbone + feature aggregation + score head + SDDH (official layout and names)."""

    def __init__(self, model_name: str = "aliked-n16", backbone: str = "official",
                 pretrained_backbone: bool = True) -> None:
        """
        Args:
            model_name: aliked-t16 / aliked-n16 / aliked-n32.
            backbone: "official" (block1..block4) or a timm model name giving
                the same 4 maps (1, 1/2, 1/8, 1/32; c1..c4 channels) via
                ``backbones.Pyramid``.
            pretrained_backbone: Load the timm weights.
        """
        super().__init__()
        c1, c2, c3, c4, dim, k, m = CONFIGS[model_name]
        if backbone == "official":
            self.block1 = ConvBlock(3, c1)
            self.block2 = ResBlock(c1, c2, False)
            self.block3 = ResBlock(c2, c3, True)
            self.block4 = ResBlock(c3, c4, True)
            self.pyramid = None
        else:
            self.pyramid = Pyramid(backbone, (1, 2, 8, 32), (c1, c2, c3, c4), pretrained_backbone)
        self.conv1, self.conv2 = nn.Conv2d(c1, dim // 4, 1, bias=False), nn.Conv2d(c2, dim // 4, 1, bias=False)
        self.conv3, self.conv4 = nn.Conv2d(c3, dim // 4, 1, bias=False), nn.Conv2d(dim, dim // 4, 1, bias=False)
        self.score_head = nn.Sequential(nn.Conv2d(dim, 8, 1, bias=False), nn.SELU(),
                                        nn.Conv2d(8, 4, 3, padding=1, bias=False), nn.SELU(),
                                        nn.Conv2d(4, 4, 3, padding=1, bias=False), nn.SELU(),
                                        nn.Conv2d(4, 1, 3, padding=1, bias=False))
        self.desc_head = SDDH(dim, k, m)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, H, W) -> normalised feature map (B, dim, H, W), score map (B, 1, H, W) in (0, 1).

        As the official InputPadder, the image is padded (replicate, split
        between both sides) to a multiple of 32 and the outputs are cropped back.
        """
        h, w = image.shape[-2:]
        pad_h, pad_w = (-h) % 32, (-w) % 32
        top, left = pad_h // 2, pad_w // 2
        x = F.pad(image, (left, pad_w - left, top, pad_h - top), mode="replicate")
        if self.pyramid is None:
            x1 = self.block1(x)
            x2 = self.block2(F.avg_pool2d(x1, 2))
            x3 = self.block3(F.avg_pool2d(x2, 4))
            x4 = self.block4(F.avg_pool2d(x3, 4))
        else:
            x1, x2, x3, x4 = self.pyramid(x)
        size = x1.shape[-2:]
        up = lambda t, s: F.interpolate(t, scale_factor=s, mode="bilinear", align_corners=True)  # noqa: E731
        fused = torch.cat([F.selu(self.conv1(x1)), up(F.selu(self.conv2(x2)), 2), up(F.selu(self.conv3(x3)), 8),
                           up(F.selu(self.conv4(x4)), 32)], 1)
        assert fused.shape[-2:] == size
        scores = torch.sigmoid(self.score_head(fused))
        features = F.normalize(fused, dim=1)
        crop = (slice(None), slice(None), slice(top, top + h), slice(left, left + w))
        return features[crop], scores[crop]


class DKD(nn.Module):
    """Differentiable keypoint detection: NMS top-k, soft-argmax in a 5 x 5 window (temperature 0.1)."""

    def __init__(self, radius: int = 2, temperature: float = 0.1) -> None:
        super().__init__()
        self.radius, self.temperature = radius, temperature
        r = torch.linspace(-radius, radius, 2 * radius + 1)
        gy, gx = torch.meshgrid(r, r, indexing="ij")
        self.register_buffer("grid", torch.stack([gx, gy], -1).reshape(-1, 2), persistent=False)  # (25, 2) xy

    def candidates(self, scores: torch.Tensor, top_k: int, alike_border: bool = False) -> list[torch.Tensor]:
        """Flat indices of the top-k NMS maxima.

        Border: ALIKED removes ``radius`` rows / columns on every side; ALIKE's
        training code removes ``radius + 1`` at the top / left.
        """
        b, _, h, w = scores.shape
        nms = simple_nms(scores.detach(), self.radius)
        top = self.radius + 1 if alike_border else self.radius
        nms[:, :, :top] = 0
        nms[:, :, :, :top] = 0
        nms[:, :, h - self.radius:] = 0
        nms[:, :, :, w - self.radius:] = 0
        return list(nms.view(b, -1).topk(min(top_k, h * w), dim=1).indices)

    def refine(self, scores: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Soft-argmax around integer maxima of one image.

        Args:
            scores: (1, 1, H, W).
            indices: (N,) flat indices.

        Returns:
            keypoints (N, 2) normalised, scores (N,), dispersity (N,).
        """
        _, _, h, w = scores.shape
        k = 2 * self.radius + 1
        patches = F.unfold(scores, k, padding=self.radius)[0].t()[indices]  # (N, 25)
        weights = ((patches - patches.max(1, keepdim=True).values.detach()) / self.temperature).exp()
        residual = weights @ self.grid / weights.sum(1, keepdim=True)  # (N, 2)
        distance = (((self.grid[None] - residual[:, None]) / self.radius).norm(dim=-1)) ** 2
        dispersity = (weights * distance).sum(1) / weights.sum(1)
        pixels = torch.stack([indices % w, indices // w], 1).float() + residual
        normalised = pixels / pixels.new_tensor([w - 1, h - 1]) * 2 - 1
        value = F.grid_sample(scores, normalised.view(1, 1, -1, 2), mode="bilinear", align_corners=True)[0, 0, 0]
        return normalised, value, dispersity


def pairwise_distance(a: torch.Tensor, b: torch.Tensor, p: int = 2) -> torch.Tensor:
    """(N, 2), (M, 2) -> (N, M) exact distances."""
    return torch.cdist(a, b, p=p, compute_mode="donot_use_mm_for_euclid_dist")


def nms_points(points: torch.Tensor, scores: torch.Tensor, radius: float) -> torch.Tensor:
    """ALIKE's point NMS: among points closer than ``radius``, keep the highest score.

    Returns:
        (N,) bool mask of kept points.
    """
    close = pairwise_distance(points, points) < radius
    count = close.sum(1)
    for i in torch.where(count > 1)[0].tolist():
        if count[i] > 0:
            group = torch.where(close[i])[0]
            best = scores[group].argmax()
            suppressed = torch.ones(len(group), dtype=torch.bool, device=points.device)
            suppressed[best] = False
            count[group[suppressed]] = 0
    return count > 0


class ALIKEDModel(LocalFeatureModel):
    """ALIKED with ALIKE-style training and the paper's sparse losses.

    Args:
        model_name: aliked-t16 / aliked-n16 / aliked-n32.
        train_top_k: Detections per image for the losses (ALIKE 400).
        gt_threshold: Ground-truth match distance (px, 5).
        score_threshold: Score threshold of the peak / reprojection losses (ALIKE 0.1).
        weights: (reprojection, peak, descriptor, reliability).
        descriptor_temperature / reliability_temperature: 0.1 / 1.
        backbone / pretrained_backbone: See ``ALIKEDNetwork`` (default: the
            shared light backbone, since ALIKED is a light method).
    """

    def __init__(self, model_name: str = "aliked-n16", train_top_k: int = 400, gt_threshold: float = 5.0,
                 score_threshold: float = 0.1, weights: tuple = (1.0, 0.5, 5.0, 1.0),
                 descriptor_temperature: float = 0.1, reliability_temperature: float = 1.0,
                 backbone: str = LIGHT, pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.network = ALIKEDNetwork(model_name, backbone, pretrained_backbone)
        self.dkd = DKD()
        self.train_top_k, self.gt_threshold, self.score_threshold = train_top_k, gt_threshold, score_threshold
        self.weights = weights
        self.t_des, self.t_rel = descriptor_temperature, reliability_temperature

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """Top-k DKD keypoints (threshold 0) and SDDH descriptors."""
        features, scores = self.network(image)
        h, w = scores.shape[-2:]
        indices = self.dkd.candidates(scores, max_keypoints)[0]
        keypoints, values, _ = self.dkd.refine(scores, indices)
        descriptors = self.network.desc_head(features, [keypoints])[0]
        pixels = (keypoints + 1) / 2 * keypoints.new_tensor([w - 1, h - 1])
        return {"keypoints": pixels, "descriptors": descriptors, "keypoint_scores": values}

    def view_points(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Top-k detections + equally many random points, point-NMS (ALIKE ``compute_correspondence``).

        Args:
            scores: (1, 1, H, W).

        Returns:
            normalised keypoints (N, 2), their scores (N,), dispersity of the kept detections, number of kept detections.
        """
        h, w = scores.shape[-2:]
        detected, _, dispersity = self.dkd.refine(scores, self.dkd.candidates(scores, self.train_top_k, alike_border=True)[0])
        points = torch.cat([detected, torch.rand_like(detected) * 2 - 1])
        values = F.grid_sample(scores, points.view(1, 1, -1, 2), mode="bilinear", align_corners=True)[0, 0, 0]
        pixels = (points / 2 + 0.5) * points.new_tensor([w - 1, h - 1])
        keep = nms_points(pixels.detach(), values.detach(), self.dkd.radius)
        n_detected = len(detected)
        return points[keep], values[keep], dispersity[keep[:n_detected]], int(keep[:n_detected].sum())

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """Weighted sum of the four losses, averaged as in ALIKE (sum over items / count)."""
        images = batch["images"]
        b, _, _, h, w = images.shape
        wh = images.new_tensor([w - 1, h - 1])
        h01 = relative_homography(batch["homographies"], 0, 1)
        h10 = relative_homography(batch["homographies"], 1, 0)
        outputs = [self.network(images[:, v]) for v in range(2)]
        sums = {k: images.new_zeros(()) for k in ("rp", "pk", "ds", "re")}
        counts = {k: 0 for k in sums}
        matches_total = 0
        for i in range(b):
            views = []
            for v in range(2):
                features, scores = outputs[v][0][i:i + 1], outputs[v][1][i:i + 1]
                points, values, dispersity, _ = self.view_points(scores)
                descriptors = self.network.desc_head(features, [points])[0]
                views.append((points, values, dispersity, descriptors))
            # Peak loss on detections with score > threshold.
            for points, values, dispersity, _ in views:
                valid = values[: len(dispersity)] > self.score_threshold
                sums["pk"] = sums["pk"] + dispersity[valid].sum()
                counts["pk"] += int(valid.sum())
            (p0, s0, _, d0), (p1, s1, _, d1) = views
            px0, px1 = (p0 / 2 + 0.5) * wh, (p1 / 2 + 0.5) * wh
            w01 = warp_points(px0[None], h01[i:i + 1])[0]
            w10 = warp_points(px1[None], h10[i:i + 1])[0]
            in0, in1 = inside(w01, (w, h)), inside(w10, (w, h))
            ids0, ids1 = torch.where(in0)[0], torch.where(in1)[0]
            if len(ids0) == 0 or len(ids1) == 0:
                continue
            # Symmetric distance between valid keypoints (ALIKE: (|p0 - w10| + |p1 - w01|^T) / 2).
            dist = (pairwise_distance(px0[ids0], w10[ids1]) + pairwise_distance(px1[ids1], w01[ids0]).t()) / 2
            dist_l1 = (pairwise_distance(px0[ids0], w10[ids1], p=1) + pairwise_distance(px1[ids1], w01[ids0], p=1).t()) / 2
            row = dist.argmin(1)
            col = dist.argmin(0)
            mutual = col[row] == torch.arange(len(row), device=row.device)
            a = torch.where(mutual)[0]
            a = a[dist[a, row[a]].detach() < self.gt_threshold]
            m0, m1 = ids0[a], ids1[row[a]]  # matched keypoint indices in view 0 / view 1
            matches_total += len(a)
            if len(a) == 0:
                continue
            # Reprojection loss (L1) where both scores exceed the threshold.
            valid = (s0[m0].detach() > self.score_threshold) & (s1[m1].detach() > self.score_threshold)
            sums["rp"] = sums["rp"] + dist_l1[a, row[a]][valid].sum()
            counts["rp"] += int(valid.sum())
            # Sparse NRE (both directions) and reliability.
            for da, db, ma, mb, sa in ((d0, d1, m0, m1, s0), (d1, d0, m1, m0, s1)):
                similarity = da[ma] @ db.t()  # (K, N_B)
                log_q = F.log_softmax((similarity - 1) / self.t_des, dim=1)
                sums["ds"] = sums["ds"] - log_q[torch.arange(len(ma)), mb].sum()
                counts["ds"] += len(ma)
                r = F.softmax(similarity.detach() / self.t_rel, dim=1)[torch.arange(len(ma)), mb]
                score = sa[ma]
                if float(score.sum()) > 0:
                    sums["re"] = sums["re"] + ((1 - r) * score * len(score) / score.sum()).sum()
                    counts["re"] += len(score)
        losses = {k: sums[k] / max(counts[k], 1) for k in sums}
        w_rp, w_pk, w_ds, w_re = self.weights
        loss = w_rp * losses["rp"] + w_pk * losses["pk"] + w_ds * losses["ds"] + w_re * losses["re"]
        logs = {f"loss_{k}": float(v) for k, v in losses.items()}
        logs["matches_per_pair"] = matches_total / b
        return loss, logs
