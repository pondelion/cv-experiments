"""P4 SiLK (Gleize et al., ICCV 2023), own implementation following facebookresearch/silk.

Network (official "silk-vgg" with "silk-pvgg-4" backbone): grey input, four
VGG layers of two [3x3 conv (no padding), ReLU, BatchNorm] (64, 64, 128, 128
channels, no pooling), a detector head [3x3 conv 128, ReLU, BN, 1x1 conv 1,
BN] and a descriptor head [3x3 conv 128, ReLU, BN, 1x1 conv 128, BN]. All
convolutions are unpadded, so output pixel (i, j) is input pixel
(i + 9, j + 9). Descriptors are L2-normalised and scaled by sqrt(2).

Loss (``silk.losses.info_nce``): every output pixel of view 0 is warped into
view 1; it has a true correspondence if the nearest output pixel is inside
and the correspondence is mutual (view 1 -> view 0 gives it back).
- Descriptor: cross-entropy of the true match in the softmax over all pixels
  of the other view, both directions (similarities / temperature 0.1).
- Keypoint: binary cross-entropy of the score logit, target 1 where the
  pixel's mutual nearest neighbour (by descriptor) is its true match;
  averaged over pixels that have a true correspondence ("train recall").

Shapes: B = batch, h x w = output map, P = h * w pixels, D = 128.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..data import relative_homography
from ..geometry import warp_points
from .backbones import DINOV3, Pyramid
from .base import LocalFeatureModel, to_gray, top_keypoints

BORDER = 9  # pixels lost on each side by the 9 unpadded 3x3 convolutions


class BlockLogSumExp(torch.autograd.Function):
    """Row-wise logsumexp and argmax of ``a @ b.T`` without storing the (P0, P1) matrix.

    Official ``total_loss`` with ``block_size`` (silk-default 5400): the similarity
    matrix is built block by block of rows (``_scan_reduce``) and recomputed in the
    backward pass (``delayed_vjp``). Only (block, P1) is in memory at a time.
    """

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
        """a: (P0, D), b: (P1, D) -> lse (P0,), argmax (P0,) long."""
        lse, best = [], []
        for start in range(0, len(a), block):
            similarity = a[start:start + block] @ b.T  # (block, P1)
            lse.append(similarity.logsumexp(1))
            best.append(similarity.argmax(1))
        lse, best = torch.cat(lse), torch.cat(best)
        ctx.save_for_backward(a, b, lse)
        ctx.block = block
        ctx.mark_non_differentiable(best)
        return lse, best

    @staticmethod
    def backward(ctx, grad_lse: torch.Tensor, _grad_best):
        """d lse_i / d s_ij = softmax_ij, so grad a = (g * softmax) @ b and grad b = (g * softmax).T @ a."""
        a, b, lse = ctx.saved_tensors
        grad_a, grad_b = torch.zeros_like(a), torch.zeros_like(b)
        for start in range(0, len(a), ctx.block):
            rows = slice(start, start + ctx.block)
            weight = (a[rows] @ b.T - lse[rows, None]).exp() * grad_lse[rows, None]  # (block, P1)
            grad_a[rows] = weight @ b
            grad_b += weight.T @ a[rows]
        return grad_a, grad_b, None


def vgg_block(c_in: int, c_out: int, kernel: int = 3, padding: int = 0) -> nn.Sequential:
    """Conv (official: no padding) -> ReLU -> BatchNorm (SiLK order)."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, padding=padding), nn.ReLU(inplace=True),
                         nn.BatchNorm2d(c_out))


class SiLKNetwork(nn.Module):
    """Backbone + detector head + descriptor head (official parameter names in comments).

    Args:
        backbone: "official" (unpadded VGG, output 9 px smaller on each side)
            or a timm model name: the grey image copied to 3 channels gives a
            full-resolution map (channels[-1]) via ``backbones.Pyramid``, and
            the heads are padded, so the output has the image size (border 0).
        pretrained_backbone: Load the timm weights.
    """

    def __init__(self, channels: tuple[int, ...] = (64, 64, 128, 128), dim: int = 128, backbone: str = "official",
                 pretrained_backbone: bool = True) -> None:
        super().__init__()
        c = (1,) + tuple(channels)
        self.official = backbone == "official"
        if self.official:
            self.layers = nn.ModuleList([nn.Sequential(vgg_block(c[i], c[i + 1]), vgg_block(c[i + 1], c[i + 1]))
                                         for i in range(len(channels))])
        else:
            self.pyramid = Pyramid(backbone, (1,), (c[-1],), pretrained_backbone)
        self.border = BORDER if self.official else 0
        pad = 0 if self.official else 1
        self.detector = nn.Sequential(vgg_block(c[-1], 128, padding=pad), nn.Conv2d(128, 1, 1), nn.BatchNorm2d(1))
        self.descriptor = nn.Sequential(vgg_block(c[-1], dim, padding=pad), nn.Conv2d(dim, dim, 1),
                                        nn.BatchNorm2d(dim))

    def forward(self, gray: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 1, H, W) -> logits (B, 1, H - 2 border, W - 2 border), raw descriptors (B, D, same)."""
        if self.official:
            x = gray
            for layer in self.layers:
                x = layer(x)
        else:
            x = self.pyramid(gray.expand(-1, 3, -1, -1))[0]
        return self.detector(x), self.descriptor(x)


class SiLKModel(LocalFeatureModel):
    """SiLK.

    Args:
        temperature: InfoNCE temperature (official 0.1).
        descriptor_scale: Factor after L2 normalisation (official sqrt(2)).
        nms_radius / border: Extraction settings (official 0 / 0).
        block_size: Rows of the similarity matrix built at a time in the loss (official 5400).
        backbone / pretrained_backbone: See ``SiLKNetwork`` (default: shared DINOv3 ConvNeXt-T).
    """

    grayscale = True

    def __init__(self, temperature: float = 0.1, descriptor_scale: float = math.sqrt(2), nms_radius: int = 0,
                 border: int = 0, backbone: str = DINOV3, pretrained_backbone: bool = True,
                 block_size: int = 5400) -> None:
        super().__init__()
        self.network = SiLKNetwork(backbone=backbone, pretrained_backbone=pretrained_backbone)
        self.temperature, self.descriptor_scale, self.block_size = temperature, descriptor_scale, block_size
        self.nms_radius, self.border = nms_radius, border

    def dense(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, H, W) -> logits (B, h, w), descriptors (B, D, h, w) normalised and scaled."""
        logits, raw = self.network(to_gray(image))
        return logits[:, 0], self.descriptor_scale * F.normalize(raw, dim=1)

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """Top-k of sigmoid(logits) (official: NMS 0, border 0); output pixel + 9 = image pixel."""
        logits, descriptors = self.dense(image)
        cells, scores = top_keypoints(logits.sigmoid()[:, None], max_keypoints, self.nms_radius, self.border)
        index = cells[:, 1].long() * logits.shape[-1] + cells[:, 0].long()
        flat = rearrange(descriptors[0], "d h w -> (h w) d")
        return {"keypoints": cells + self.network.border, "descriptors": F.normalize(flat[index], dim=-1),
                "keypoint_scores": scores}

    def correspondences(self, homography: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Output pixel index in the other view for every output pixel, -1 if outside.

        Args:
            homography: (B, 3, 3) image pixels view a -> view b.

        Returns:
            (B, h * w) long.
        """
        border = self.network.border
        ys, xs = torch.meshgrid(torch.arange(h, device=homography.device), torch.arange(w, device=homography.device),
                                indexing="ij")
        pixels = torch.stack([xs, ys], -1).reshape(1, -1, 2).float() + border  # output -> image pixels
        warped = warp_points(pixels.expand(homography.shape[0], -1, -1), homography) - border
        cell = torch.round(warped).long()  # nearest output pixel (official: floor of corner-convention positions)
        good = (cell[..., 0] >= 0) & (cell[..., 0] < w) & (cell[..., 1] >= 0) & (cell[..., 1] < h)
        return torch.where(good, cell[..., 1] * w + cell[..., 0], torch.full_like(cell[..., 0], -1))

    @staticmethod
    def keep_mutual(corr0: torch.Tensor, corr1: torch.Tensor) -> torch.Tensor:
        """Keep corr0[i] = j only if corr1[j] = i (both (P,) long, -1 = none)."""
        index = torch.arange(len(corr0), device=corr0.device)
        back = corr1[corr0.clamp_min(0)]
        return torch.where((corr0 >= 0) & (back == index), corr0, torch.full_like(corr0, -1))

    def pair_loss(self, d0, d1, corr0, corr1, logits0, logits1) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        """Official ``total_loss`` for one pair.

        Args:
            d0 / d1: (P, D) scaled descriptors.
            corr0 / corr1: (P,) mutual true correspondences (-1 = none).
            logits0 / logits1: (P,).

        Returns:
            descriptor loss, keypoint loss, precision, recall.
        """
        scale = 1.0 / math.sqrt(self.temperature)
        x0, x1 = d0 * scale, d1 * scale
        # Softmax over all pixels of the other view, without the full (P0, P1) similarity matrix
        lse0, best0 = BlockLogSumExp.apply(x0, x1, self.block_size)
        lse1, best1 = BlockLogSumExp.apply(x1, x0, self.block_size)

        def cross_entropy(lse, corr, xa, xb):
            valid = corr >= 0
            positive = (xa[valid] * xb[corr[valid]]).sum(-1)
            return -(positive - lse[valid]).mean()

        loss_desc = cross_entropy(lse0, corr0, x0, x1) + cross_entropy(lse1, corr1, x1, x0)
        best0, best1 = self.keep_mutual(best0, best1), self.keep_mutual(best1, best0)
        correct0, correct1 = (corr0 == best0) & (corr0 >= 0), (corr1 == best1) & (corr1 >= 0)
        gt0, gt1 = corr0 >= 0, corr1 >= 0
        tp0 = gt0 & (best0 >= 0)
        # Official: target = (corr == best) over pixels with a true correspondence (or a true positive).
        bce0 = torch.where(correct0, F.softplus(-logits0), F.softplus(logits0))
        bce1 = torch.where(correct1, F.softplus(-logits1), F.softplus(logits1))
        m0, m1 = tp0 | gt0, (gt1 & (best1 >= 0)) | gt1
        loss_kp = (bce0[m0].sum() + bce1[m1].sum()) / (m0.sum() + m1.sum()).clamp_min(1)
        precision = float(tp0.sum() / (best0 >= 0).sum().clamp_min(1))
        recall = float(tp0.sum() / gt0.sum().clamp_min(1))
        return loss_desc, loss_kp, precision, recall

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """Descriptor + keypoint loss, averaged over the batch."""
        images = batch["images"]
        b = images.shape[0]
        logits, descriptors = self.dense(rearrange(images, "b v c h w -> (b v) c h w"))
        h, w = logits.shape[-2:]
        logits = rearrange(logits, "(b v) h w -> b v (h w)", v=2)
        descriptors = rearrange(descriptors, "(b v) d h w -> b v (h w) d", v=2)
        forward = self.correspondences(relative_homography(batch["homographies"], 0, 1), h, w)
        backward = self.correspondences(relative_homography(batch["homographies"], 1, 0), h, w)
        totals = torch.zeros(2, device=images.device)
        precision = recall = 0.0
        for i in range(b):
            corr0 = self.keep_mutual(forward[i], backward[i])
            corr1 = self.keep_mutual(backward[i], forward[i])
            loss_desc, loss_kp, p, r = self.pair_loss(descriptors[i, 0], descriptors[i, 1], corr0, corr1,
                                                      logits[i, 0], logits[i, 1])
            totals = totals + torch.stack([loss_desc, loss_kp]) / b
            precision, recall = precision + p / b, recall + r / b
        return totals.sum(), {"loss_descriptor": float(totals[0]), "loss_keypoint": float(totals[1]),
                              "precision": precision, "recall": recall}
