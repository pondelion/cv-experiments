"""SuperPoint (DeTone et al., CVPR-W 2018) with its full self-supervised training.

Own implementation following the TensorFlow re-implementation by Rémi Pautrat
(rpautrat/SuperPoint, MIT) and its PyTorch port (``superpoint_pytorch.py``,
same parameter names here so its released weights load for the test).

Training has four stages (one config each, see exp04004):
    1. MagicPoint (detector only) on Synthetic Shapes, whose corners are known.
    2. Homographic adaptation (HA) export: MagicPoint is run on ~100 random
       homographies of every COCO training image; the warped-back probabilities
       are averaged and NMS-ed into pseudo ground-truth keypoints.
    3. MagicPoint re-trained on COCO with these labels, then exported again.
    4. SuperPoint (detector + descriptor) on COCO pairs with the stage-3 labels:
       65-way cell classification for both views + a hinge loss over all pairs
       of 1/8 cells (positive if the cell centres are within 7.5 px after the
       homography).

Shapes: B = batch, N = points, H x W = image, h x w = H/8 x W/8, D = 256.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..geometry import warp_points
from .backbones import DINOV3, Pyramid
from .base import LocalFeatureModel, simple_nms, to_gray


# ---------------------------------------------------------------- network

class VGGBlock(nn.Sequential):
    """Conv -> ReLU (optional) -> BatchNorm (TF order; TF BatchNorm momentum 0.99 = PyTorch 0.01, eps 1e-3)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, relu: bool = True) -> None:
        super().__init__(OrderedDict([
            ("conv", nn.Conv2d(c_in, c_out, kernel, padding=(kernel - 1) // 2)),
            ("activation", nn.ReLU(inplace=True) if relu else nn.Identity()),
            ("bn", nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.01)),
        ]))


class SuperPointNetwork(nn.Module):
    """VGG encoder (3 max-pools -> 1/8) with a 65-way detector head and a 256-d descriptor head."""

    def __init__(self, channels=(64, 64, 128, 128, 256), descriptor_dim: int = 256, backbone: str = "official",
                 pretrained_backbone: bool = True) -> None:
        """
        Args:
            backbone: "official" (the VGG encoder) or a timm model name; the
                timm backbone gets the grey image copied to 3 channels and
                gives the same 1/8 map (channels[3]) via ``backbones.Pyramid``.
            pretrained_backbone: Load the timm weights.
        """
        super().__init__()
        c = (1,) + tuple(channels[:-1])
        if backbone == "official":
            stages = []
            for i in range(1, len(c)):
                layers = [VGGBlock(c[i - 1], c[i], 3), VGGBlock(c[i], c[i], 3)]
                if i < len(c) - 1:
                    layers.append(nn.MaxPool2d(2, 2))
                stages.append(nn.Sequential(*layers))
            self.backbone = nn.Sequential(*stages)
        else:
            self.backbone = Pyramid(backbone, (8,), (c[-1],), pretrained_backbone)
        self.official = backbone == "official"
        self.detector = nn.Sequential(VGGBlock(c[-1], channels[-1], 3), VGGBlock(channels[-1], 65, 1, relu=False))
        self.descriptor = nn.Sequential(VGGBlock(c[-1], channels[-1], 3),
                                        VGGBlock(channels[-1], descriptor_dim, 1, relu=False))

    def forward(self, gray: torch.Tensor, descriptors: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, 1, H, W) -> detector logits (B, 65, h, w), raw descriptors (B, D, h, w) or None (h = floor(H / 8))."""
        if self.official:
            features = self.backbone(gray)
        else:
            h, w = gray.shape[-2] // 8, gray.shape[-1] // 8               # floor, as the 3 official max-pools
            features = self.backbone(gray.expand(-1, 3, -1, -1))[0][..., :h, :w]
        return self.detector(features), (self.descriptor(features) if descriptors else None)


def probability_map(logits: torch.Tensor) -> torch.Tensor:
    """(B, 65, h, w) logits -> (B, H, W) keypoint probability (softmax, drop "no keypoint", 64 -> 8 x 8 pixels)."""
    return rearrange(F.softmax(logits, 1)[:, :64], "b (y x) h w -> b (h y) (w x)", y=8, x=8)


# ---------------------------------------------------------------- homographies and labels

def truncated_normal(rng, mean: float, std: float, size: int | None = None):
    """Normal samples redrawn until within 2 std (``tf.truncated_normal``)."""
    values = np.atleast_1d(rng.normal(mean, std, size or 1))
    while std > 0 and np.any(bad := np.abs(values - mean) > 2 * std):
        values[bad] = rng.normal(mean, std, int(bad.sum()))
    return values if size else float(values[0])


def sample_homography(size: tuple[int, int], rng, perspective: bool = True, scaling: bool = True,
                      rotation: bool = True, translation: bool = True, n_scales: int = 5, n_angles: int = 25,
                      scaling_amplitude: float = 0.1, perspective_amplitude_x: float = 0.1,
                      perspective_amplitude_y: float = 0.1, patch_ratio: float = 0.5, max_angle: float = math.pi / 2,
                      allow_artifacts: bool = False, translation_overflow: float = 0.0) -> np.ndarray:
    """SuperPoint's random homography (official ``sample_homography``).

    A centred square patch (``patch_ratio`` of the image) is distorted by
    perspective, scaling, translation and rotation; the warped image shows
    the distorted quadrilateral of the source in place of the patch.

    Args:
        size: (W, H).
        rng: ``np.random.RandomState`` or ``Generator``.

    Returns:
        (3, 3) homography source pixels -> warped pixels (``cv2.warpPerspective`` convention).
    """
    margin = (1 - patch_ratio) / 2
    patch = margin + np.array([[0, 0], [0, patch_ratio], [patch_ratio, patch_ratio], [patch_ratio, 0]])
    quad = patch.copy()
    if perspective:
        if not allow_artifacts:
            perspective_amplitude_x = min(perspective_amplitude_x, margin)
            perspective_amplitude_y = min(perspective_amplitude_y, margin)
        dy = truncated_normal(rng, 0.0, perspective_amplitude_y / 2)
        left, right = (truncated_normal(rng, 0.0, perspective_amplitude_x / 2) for _ in range(2))
        quad = quad + np.array([[left, dy], [left, -dy], [right, dy], [right, -dy]])
    if scaling:
        scales = np.concatenate([[1.0], truncated_normal(rng, 1.0, scaling_amplitude / 2, n_scales)])
        center = quad.mean(0, keepdims=True)
        scaled = (quad - center)[None] * scales[:, None, None] + center
        valid = (np.arange(1, n_scales + 1) if allow_artifacts
                 else np.flatnonzero(np.all((scaled >= 0) & (scaled <= 1), axis=(1, 2))))
        quad = scaled[valid[int(rng.uniform() * len(valid))]]
    if translation:
        t_min, t_max = quad.min(0), (1 - quad).min(0)
        if allow_artifacts:
            t_min, t_max = t_min + translation_overflow, t_max + translation_overflow
        quad = quad + np.array([rng.uniform(-t_min[0], t_max[0]), rng.uniform(-t_min[1], t_max[1])])[None]
    if rotation:
        angles = np.concatenate([[0.0], np.linspace(-max_angle, max_angle, n_angles)])
        center = quad.mean(0, keepdims=True)
        rotations = np.stack([np.cos(angles), -np.sin(angles), np.sin(angles), np.cos(angles)], 1).reshape(-1, 2, 2)
        rotated = (quad - center)[None] @ rotations + center
        valid = (np.arange(1, n_angles + 1) if allow_artifacts
                 else np.flatnonzero(np.all((rotated >= 0) & (rotated <= 1), axis=(1, 2))))
        quad = rotated[valid[int(rng.uniform() * len(valid))]]
    scale = np.array(size, dtype=np.float64)
    # Official H maps warped-image points (patch) to source points (quad); we return its inverse.
    return cv2.getPerspectiveTransform((quad * scale).astype(np.float32), (patch * scale).astype(np.float32))


def warp_with_mask(image: np.ndarray, homography: np.ndarray, erosion: int) -> tuple[np.ndarray, np.ndarray]:
    """Warp an (H, W) image and return the mask of pixels that come from inside the source, eroded.

    Returns:
        warped (H, W) float32, valid (H, W) float32 in {0, 1}.
    """
    h, w = image.shape
    warped = cv2.warpPerspective(image, homography, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones((h, w), np.float32), homography, (w, h), flags=cv2.INTER_NEAREST)
    if erosion > 0:
        valid = cv2.erode(valid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion, 2 * erosion)))
    return warped.astype(np.float32), valid.astype(np.float32)


def keypoint_map(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Binary (H, W) map of the rounded points inside the image (official ``add_keypoint_map``)."""
    w, h = size
    result = np.zeros((h, w), np.float32)
    if len(points):
        keep = (points[:, 0] >= 0) & (points[:, 0] <= w - 1) & (points[:, 1] >= 0) & (points[:, 1] <= h - 1)
        cells = np.round(points[keep]).astype(int)
        result[np.minimum(cells[:, 1], h - 1), np.minimum(cells[:, 0], w - 1)] = 1.0
    return result


def box_nms(probability: torch.Tensor, size: int, threshold: float, iou: float = 0.1) -> torch.Tensor:
    """Official ``box_nms``: size x size boxes around pixels above ``threshold``, IoU-NMS.

    Args:
        probability: (H, W).

    Returns:
        (N, 2) kept pixels (x, y), sorted by probability.
    """
    from torchvision.ops import nms
    ys, xs = torch.nonzero(probability >= threshold, as_tuple=True)
    scores = probability[ys, xs]
    points = torch.stack([xs, ys], -1).float()
    boxes = torch.cat([points - size / 2, points + size / 2], -1)
    keep = nms(boxes, scores, iou)
    return points[keep]


# ---------------------------------------------------------------- losses

def detector_loss(logits: torch.Tensor, keypoints: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """65-way cell classification (official ``detector_loss``).

    The label of a cell is one of its keypoint pixels (random among several),
    or "no keypoint"; cells with any invalid pixel are ignored.

    Args:
        logits: (B, 65, h, w).
        keypoints / valid: (B, H, W) binary maps.
    """
    cells = rearrange(keypoints, "b (h y) (w x) -> b (y x) h w", y=8, x=8)
    scores = torch.cat([2 * cells, torch.ones_like(cells[:, :1])], 1)
    labels = (scores + 0.1 * torch.rand_like(scores)).argmax(1)                   # (B, h, w)
    weight = rearrange(valid, "b (h y) (w x) -> b (y x) h w", y=8, x=8).prod(1)   # all pixels valid
    loss = F.cross_entropy(logits, labels, reduction="none")
    return (loss * weight).sum() / (weight > 0).sum().clamp_min(1)              # TF: mean over non-zero weights


def descriptor_loss(desc0: torch.Tensor, desc1: torch.Tensor, homography: torch.Tensor, valid1: torch.Tensor,
                    positive_margin: float = 1.0, negative_margin: float = 0.2, lambda_d: float = 0.05) -> torch.Tensor:
    """Hinge loss over all pairs of 1/8 cells (official ``descriptor_loss``).

    Args:
        desc0 / desc1: (B, D, h, w) raw descriptors of view 0 / 1.
        homography: (B, 3, 3) view 0 -> view 1 pixels.
        valid1: (B, H, W) valid pixels of view 1.
    """
    b, _, h, w = desc0.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=desc0.device), torch.arange(w, device=desc0.device), indexing="ij")
    centres = rearrange(torch.stack([xs, ys], -1).float() * 8 + 4, "h w two -> (h w) two")       # (hw, 2)
    warped = warp_points(centres[None].expand(b, -1, -1), homography)                               # (B, hw, 2)
    distance = torch.cdist(warped, centres[None].expand(b, -1, -1), compute_mode="donot_use_mm_for_euclid_dist")
    positive = (distance <= 7.5).float()                                                            # (B, hw0, hw1)
    d0 = F.normalize(rearrange(desc0, "b d h w -> b (h w) d"), dim=-1)
    d1 = F.normalize(rearrange(desc1, "b d h w -> b (h w) d"), dim=-1)
    dot = F.relu(d0 @ d1.transpose(1, 2))                                                           # (B, hw0, hw1)
    # The official code L2-normalises the similarity matrix over view-1 cells, then over view-0 cells.
    dot = F.normalize(F.normalize(dot, dim=2), dim=1)
    loss = lambda_d * positive * F.relu(positive_margin - dot) + (1 - positive) * F.relu(dot - negative_margin)
    weight = rearrange(valid1, "b (h y) (w x) -> b 1 (h w) (y x)", y=8, x=8).prod(-1)             # (B, 1, hw1)
    return (loss * weight).sum() / (weight.sum() * h * w)


# ---------------------------------------------------------------- model

class SuperPointModel(LocalFeatureModel):
    """SuperPoint / MagicPoint, one training stage per instance.

    Args:
        stage: "magicpoint_shapes", "magicpoint_coco" or "superpoint".
        labels_path: Exported pseudo labels (``.npz``) for the COCO stages.
        nms_radius / border: Extraction NMS radius and removed border (px, official 4 / 4).
        lambda_loss: Weight of the descriptor loss (official 10000).
        valid_border_margin: Erosion of the valid mask on COCO (px, official 3).
        descriptor_loss_args: positive_margin / negative_margin / lambda_d.
        backbone / pretrained_backbone: See ``SuperPointNetwork`` (default: shared DINOv3 ConvNeXt-T).
    """

    grayscale = True

    def __init__(self, stage: str = "superpoint", labels_path: str | None = None, nms_radius: int = 4,
                 border: int = 4, lambda_loss: float = 10000.0, valid_border_margin: int = 3,
                 descriptor_loss_args: dict | None = None, backbone: str = DINOV3,
                 pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.stage = stage
        self.n_views = 2 if stage == "superpoint" else 1
        self.network = SuperPointNetwork(backbone=backbone, pretrained_backbone=pretrained_backbone)
        self.nms_radius, self.border = nms_radius, border
        self.lambda_loss, self.valid_border_margin = lambda_loss, valid_border_margin
        self.descriptor_loss_args = descriptor_loss_args or {}
        self.labels = load_labels(labels_path) if labels_path else None

    def optim_parameters(self) -> list:
        """MagicPoint stages train only the encoder and the detector head."""
        if self.stage == "superpoint":
            return list(self.network.parameters())
        return list(self.network.backbone.parameters()) + list(self.network.detector.parameters())

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """PyTorch-port inference: NMS 4, border 4, threshold 0 (protocol), top-k, bilinear descriptors."""
        logits, raw = self.network(to_gray(image))
        scores = simple_nms(probability_map(logits)[:, None], self.nms_radius)[0, 0]     # (H, W)
        b = self.border
        scores[:b], scores[-b:], scores[:, :b], scores[:, -b:] = -1, -1, -1, -1
        ys, xs = torch.nonzero(scores > 0, as_tuple=True)
        values = scores[ys, xs]
        if len(values) > max_keypoints:
            values, order = torch.topk(values, max_keypoints)
            ys, xs = ys[order], xs[order]
        keypoints = torch.stack([xs, ys], -1).float()
        h, w = raw.shape[-2:]
        grid = (keypoints + 0.5) / keypoints.new_tensor([w * 8, h * 8]) * 2 - 1
        # As the official port: normalise the dense map, interpolate, normalise again.
        sampled = F.grid_sample(F.normalize(raw, dim=1), grid.view(1, 1, -1, 2), mode="bilinear", align_corners=False)
        descriptors = F.normalize(rearrange(sampled, "1 d 1 n -> n d"), dim=-1)
        return {"keypoints": keypoints, "descriptors": descriptors, "keypoint_scores": values}

    @torch.no_grad()
    def view_labels(self, batch: dict, view: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pseudo-label map and valid mask of one view (labels are in source-image pixels).

        Returns:
            keypoint map (B, H, W), valid mask (B, H, W).
        """
        images = batch["images"]
        b, _, _, h, w = images.shape
        homography = batch["homographies"][:, view].float()
        maps = []
        for i, name in enumerate(batch["name"]):
            points = self.labels[name].to(images.device)
            moved = warp_points(points[None], homography[i:i + 1])[0]
            maps.append(torch.from_numpy(keypoint_map(moved.cpu().numpy(), (w, h))))
        # Valid: view pixels whose source location lies inside the source image, eroded by the margin.
        ys, xs = torch.meshgrid(torch.arange(h, device=images.device), torch.arange(w, device=images.device),
                                indexing="ij")
        pixels = rearrange(torch.stack([xs, ys], -1).float(), "h w two -> 1 (h w) two").expand(b, -1, -1)
        source = warp_points(pixels, torch.linalg.inv(homography))
        size = batch["source_size"].to(images.device).float()[:, None]                  # (B, 1, 2)
        valid = ((source > -0.5) & (source < size - 0.5)).all(-1).float().view(b, 1, h, w)
        if self.valid_border_margin:
            r = self.valid_border_margin
            kernel = torch.from_numpy(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r, 2 * r))).float()
            # Even kernel anchored at its centre index r (as cv2.erode): r pixels before, r - 1 after.
            padded = F.pad(1 - valid, (r, r - 1, r, r - 1))
            hits = F.conv2d(padded, kernel.to(valid.device)[None, None])
            valid = (hits == 0).float()  # erosion: no invalid pixel under the structuring element
        return torch.stack(maps).to(images.device), valid[:, 0]

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        images = batch["images"]
        if self.stage == "magicpoint_shapes":
            logits, _ = self.network(to_gray(images[:, 0]), descriptors=False)
            loss = detector_loss(logits, batch["keypoint_map"][:, 0], batch["valid_mask"][:, 0])
            return loss, {"detector": loss.item()}
        if self.stage == "magicpoint_coco":
            keypoints, valid = self.view_labels(batch, 0)
            logits, _ = self.network(to_gray(images[:, 0]), descriptors=False)
            loss = detector_loss(logits, keypoints, valid)
            return loss, {"detector": loss.item()}
        (k0, v0), (k1, v1) = self.view_labels(batch, 0), self.view_labels(batch, 1)
        (l0, d0), (l1, d1) = (self.network(to_gray(images[:, v])) for v in range(2))
        h01 = (batch["homographies"][:, 1] @ torch.linalg.inv(batch["homographies"][:, 0])).float()
        det = detector_loss(l0, k0, v0) + detector_loss(l1, k1, v1)
        desc = descriptor_loss(d0, d1, h01, v1, **self.descriptor_loss_args)
        return det + self.lambda_loss * desc, {"detector": det.item(), "descriptor": desc.item()}


def load_labels(path: str) -> dict[str, torch.Tensor]:
    """Exported labels: name -> (N, 2) source-image pixels."""
    # Read each array once (every data[key] access decompresses the whole array again).
    with np.load(Path(path)) as data:
        names, points, lengths = data["names"], data["points"], data["lengths"]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    return {str(name): torch.from_numpy(points[offsets[i]:offsets[i + 1]]).float() for i, name in enumerate(names)}


# ---------------------------------------------------------------- homographic adaptation

@torch.no_grad()
def homographic_adaptation(network: SuperPointNetwork, gray: torch.Tensor, rng, num: int = 100,
                           homography: dict | None = None, border_margin: int = 3, chunk: int = 25) -> torch.Tensor:
    """Average MagicPoint probability over random homographies (official ``homography_adaptation``, 'sum').

    Args:
        gray: (1, 1, H, W) image in [0, 1].
        num: Number of views including the unwarped image (official 100).
        homography: ``sample_homography`` arguments (official export config by default).

    Returns:
        (H, W) aggregated probability.
    """
    import kornia
    homography = homography or dict(scaling_amplitude=0.2, perspective_amplitude_x=0.2, perspective_amplitude_y=0.2,
                                    allow_artifacts=True, patch_ratio=0.85, max_angle=math.pi)
    _, _, h, w = gray.shape
    device = gray.device
    kernel = torch.from_numpy(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * border_margin,) * 2)).float().to(device)
    total = probability_map(network(gray, descriptors=False)[0])[0]
    counts = torch.ones_like(total)
    matrices = torch.from_numpy(np.stack([sample_homography((w, h), rng, **homography) for _ in range(num - 1)])
                                ).float().to(device)                                    # (num - 1, 3, 3)
    for start in range(0, num - 1, chunk):
        m = matrices[start:start + chunk]
        n = len(m)
        inverse = torch.linalg.inv(m)
        ones = torch.ones(n, 1, h, w, device=device)
        warped = kornia.geometry.warp_perspective(gray.expand(n, -1, -1, -1), m, (h, w), mode="bilinear",
                                                  align_corners=True)
        # Visible area in the warped view (mask) and in the source frame (count), eroded by the margin.
        mask = kornia.morphology.erosion(kornia.geometry.warp_perspective(ones, m, (h, w), mode="nearest",
                                                                         align_corners=True), kernel)
        count = kornia.morphology.erosion(kornia.geometry.warp_perspective(ones, inverse, (h, w), mode="nearest",
                                                                          align_corners=True), kernel)
        probability = probability_map(network(warped, descriptors=False)[0])[:, None] * mask
        back = kornia.geometry.warp_perspective(probability, inverse, (h, w), mode="bilinear", align_corners=True)
        total = total + (back * count).sum((0, 1))
        counts = counts + count.sum((0, 1))
    return total / counts
