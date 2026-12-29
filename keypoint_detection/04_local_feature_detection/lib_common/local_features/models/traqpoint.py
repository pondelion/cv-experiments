"""P7 TraqPoint (CVPR 2026), own implementation following xiaomi-research/traqpoint (Apache-2.0).

TraqPoint reuses the RDD design (``rdd.py``) and changes:
    * Descriptor backbone: DINOv3 ConvNeXt-B (timm ``convnext_base.dinov3_lvd1689m``;
      exp04004 uses the shared ConvNeXt-T of ``backbones``, see ``backbone``),
      run without gradients (official: inside ``torch.no_grad``). Its 4 stage
      outputs (1/4 ... 1/32; the last one through the final LayerNorm, as
      DINOv3's ``get_intermediate_layers``) feed a 4-level deformable encoder
      (ReLU FFN; RDD has 5 levels and GELU). Levels are summed with
      align_corners=True upsampling.
    * Descriptor stage: RDD's losses; a batch is skipped if any pair has < 30
      correspondences.
    * Detector: RDD's light CNN without input normalisation; its logits define
      a policy. Stage 2 trains it with REINFORCE on 5-view sequences
      ("track" reward), descriptors frozen:
        - Sampling on view 0: one pixel per 40x40 cell (softmax over the cell's
          logits) + 112 pixels from the whole image; the log-probability is
          read from the softmax over the whole image.
        - Reward of a point, per other view where it lands inside: 0 unless the
          descriptors at both ends have cosine > 0.5; then rank score (how many
          logits of the 60x60 cell around the projection are below the
          projection's logit) + ratio score (distance to the true point vs. to
          the nearest other projected point). Averaged over views and over
          points -> one reward per sequence (no baseline).
        - Loss: -reward * sum(log-probabilities) - lambda * spatial entropy of
          the policy (16x16 cells), lambda 0.015 -> 0.005; first 10 % of steps
          add a decaying MSE to a FAST keypoint heatmap (weight 10 -> 0) while
          the policy term ramps 0.1 -> 1.
    * Inference: sigmoid of the logits -> NMS + soft-argmax (DKD, radius 2),
      descriptors sampled bicubically (align_corners=True).

Changes for the 04xxx setting: sequences are 5 homography views of one COCO
image (official: MegaDepth sequences with depth / pose); a point is visible in
a view if its projection is inside that view and the point lies on the source
image in view 0 (official: inside the image). The official depth-consistency
check (relative depth error < 0.2, else no reward) has no counterpart: the
homography correspondences are exact.
Keypoint pixels use (x + 1) / 2 * (W - 1) (official ``to_pixel_coords``
multiplies by W, a W / (W - 1) scale error).

Shapes: B = batch, V = views, N = points, H x W = image, h x w = H/4 x W/4, C = 256.
"""

from __future__ import annotations

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torchvision.models import resnet

from ..data import relative_homography
from ..geometry import warp_points
from .rdd import (IMAGENET_MEAN, IMAGENET_STD, BasicLayer, ConvBlock, DeformableTransformer, RDDModel, ResBlock,
                  sine_position)
from .backbones import DINOV3


# ---------------------------------------------------------------- networks

class DINOv3ConvNeXt(nn.Module):
    """Frozen DINOv3 ConvNeXt -> 4 maps at 1/4 ... 1/32 (B: 128, 256, 512, 1024 channels; T: 96 ... 768).

    Args:
        pretrained: Load the timm weights.
        name: timm model name (official ConvNeXt-B; exp04004 uses the shared ConvNeXt-T).
    """

    def __init__(self, pretrained: bool, name: str = "convnext_base.dinov3_lvd1689m") -> None:
        super().__init__()
        self.model = timm.create_model(name, pretrained=pretrained)
        self.num_channels = tuple(stage.blocks[-1].conv_dw.out_channels for stage in self.model.stages)
        self.model.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """(B, 3, H, W) RGB in [0, 1], H and W multiples of 32."""
        h, w = image.shape[-2:]
        size = (-(-h // 16) * 16, -(-w // 16) * 16)  # official: bicubic resize to multiples of 16
        x = F.interpolate(image, size=size, mode="bicubic", align_corners=False) if size != (h, w) else image
        x = self.model.stem((x - self.mean) / self.std)
        features = []
        for stage in self.model.stages:
            x = stage(x)
            features.append(x)
        features[-1] = self.model.head.norm(features[-1])  # DINOv3 norms = (identity, identity, identity, final norm)
        return features


class TraqPointDescriptor(nn.Module):
    """DINOv3 ConvNeXt-B + 4-level deformable encoder -> (B, 256, H/4, W/4) descriptors and matchability."""

    def __init__(self, pretrained: bool = True, dim: int = 256, backbone: str = "official") -> None:
        """
        Args:
            pretrained: Load the timm weights.
            dim: Descriptor size.
            backbone: "official" (DINOv3 ConvNeXt-B) or another timm DINOv3 ConvNeXt name.
        """
        super().__init__()
        self.transformer = DeformableTransformer(d_model=dim, n_levels=4, activation="relu")
        self.matchibility_head = nn.Sequential(BasicLayer(dim, dim // 2), BasicLayer(dim // 2, dim // 4),
                                               nn.Conv2d(dim // 4, 1, 1), nn.Sigmoid())
        encoder = DINOv3ConvNeXt(pretrained) if backbone == "official" else DINOv3ConvNeXt(pretrained, backbone)
        self.input_proj = nn.ModuleList(nn.Sequential(nn.Conv2d(c, dim, 1), nn.GroupNorm(32, dim))
                                        for c in encoder.num_channels)
        self.backbone = nn.Sequential(encoder)
        for projection in self.input_proj:
            nn.init.xavier_uniform_(projection[0].weight, gain=1)
            nn.init.constant_(projection[0].bias, 0)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, H, W) RGB in [0, 1] -> descriptors (B, C, H/4, W/4), matchability (B, 1, H/4, W/4)."""
        srcs = [projection(f) for projection, f in zip(self.input_proj, self.backbone[0](image))]
        b = image.shape[0]
        positions = [sine_position(b, s.shape[-2], s.shape[-1], s.shape[1], image.device).to(s.dtype) for s in srcs]
        levels = self.transformer(srcs, positions)
        fused = levels[0]
        for level in levels[1:]:
            fused = fused + F.interpolate(level, size=fused.shape[-2:], mode="bilinear", align_corners=True)
        return fused, self.matchibility_head(fused)


class TraqPointDetector(nn.Module):
    """RDD's light CNN (block dims 8 / 16 / 32 / 64) on the raw image -> (B, 1, H, W) logits."""

    def __init__(self, dims=(8, 16, 32, 64)) -> None:
        super().__init__()
        hidden = dims[-1]
        self.block1 = ConvBlock(3, dims[0])
        self.block2, self.block3, self.block4 = (ResBlock(dims[i], dims[i + 1]) for i in range(3))
        self.conv1, self.conv2, self.conv3, self.conv4 = (resnet.conv1x1(d, hidden // 4) for d in dims)
        self.policy_head = resnet.conv1x1(hidden, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) RGB in [0, 1] (no normalisation, as official) -> logits."""
        x1 = self.block1(image)                                                # 1
        x2 = self.block2(F.max_pool2d(x1, 2))                                  # 1/2
        x3 = self.block3(F.max_pool2d(x2, 4))                                  # 1/8
        x4 = self.block4(F.max_pool2d(x3, 4))                                  # 1/32
        maps = [F.relu(conv(x)) for conv, x in zip((self.conv1, self.conv2, self.conv3, self.conv4), (x1, x2, x3, x4))]
        maps = [maps[0]] + [F.interpolate(m, scale_factor=s, mode="bilinear", align_corners=True)
                            for m, s in zip(maps[1:], (2, 8, 32))]
        return self.policy_head(torch.cat(maps, 1))


# ---------------------------------------------------------------- stage 2: policy, reward, loss

def cells_view(x: torch.Tensor, cell: int) -> torch.Tensor:
    """(B, 1, H, W) -> (B, cells, cell * cell); cells row-major, pixels row-major inside a cell."""
    return rearrange(x[:, 0], "b (gh i) (gw j) -> b (gh gw) (i j)", i=cell, j=cell)


def sample_points(logits: torch.Tensor, log_policy: torch.Tensor, cell: int = 40,
                  global_samples: int = 112) -> tuple[torch.Tensor, torch.Tensor]:
    """One pixel per cell (softmax of the cell's logits) + ``global_samples`` from the whole image.

    Args:
        logits: (B, 1, H, W); log_policy: (B, 1, H, W) log-softmax over the whole image.

    Returns:
        (B, N, 2) pixel (x, y) float and (B, N) log-probabilities from ``log_policy``.
    """
    b, _, height, width = logits.shape
    grid_w = width // cell
    local = torch.distributions.Categorical(logits=cells_view(logits, cell)).sample()       # (B, cells)
    cells = torch.arange(local.shape[1], device=logits.device)
    rows = (cells // grid_w) * cell + local // cell
    cols = (cells % grid_w) * cell + local % cell
    indices = [rows * width + cols]
    if global_samples:
        indices.append(torch.distributions.Categorical(logits=logits.view(b, -1)).sample((global_samples,)).t())
    indices = torch.cat(indices, 1)
    points = torch.stack([indices % width, indices // width], -1).float()
    return points, log_policy.view(b, -1).gather(1, indices)


def track_reward(points: torch.Tensor, descriptors: torch.Tensor, logits: torch.Tensor, homographies: torch.Tensor,
                 on_source: torch.Tensor, cell: int = 60, match_threshold: float = 0.5) -> torch.Tensor:
    """Reward of each sequence for the points sampled on view 0.

    Args:
        points: (B, N, 2) pixels of view 0.
        descriptors: (B, V, C, h, w) raw descriptor maps.
        logits: (B, V, 1, H, W) detector logits.
        homographies: (B, V - 1, 3, 3) view 0 -> view j pixels.
        on_source: (B, N) the point lies on the source image (else never visible).

    Returns:
        (B,) mean over visible points of the per-view average score.
    """
    b, v = descriptors.shape[:2]
    height, width = logits.shape[-2:]
    scale = points.new_tensor([width - 1, height - 1])

    def sample(maps: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w) at (B, N, 2) image pixels -> (B, N, C), bilinear, zeros outside."""
        grid = (2 * pixels / scale - 1)[:, None]
        return rearrange(F.grid_sample(maps, grid, mode="bilinear", align_corners=True), "b c 1 n -> b n c")

    reference = F.normalize(sample(descriptors[:, 0], points), dim=-1)
    total = torch.zeros(points.shape[:2], device=points.device)
    visible_count = torch.zeros_like(total)
    for j in range(1, v):
        projected = warp_points(points, homographies[:, j - 1])
        visible = (projected[..., 0] >= 0) & (projected[..., 0] < width) & (projected[..., 1] >= 0) & (
            projected[..., 1] < height) & on_source
        visible_count += visible.float()
        target = F.normalize(sample(descriptors[:, j], projected), dim=-1)
        checked = visible & ((reference * target).sum(-1) > match_threshold)
        # rank of the projection's logit inside its 60x60 cell
        logit_at = sample(logits[:, j], projected)[..., 0]
        clamped = torch.stack([projected[..., 0].clamp(0, width - 1), projected[..., 1].clamp(0, height - 1)], -1)
        cell_index = (clamped[..., 1] // cell).long() * (width // cell) + (clamped[..., 0] // cell).long()
        cell_logits = cells_view(logits[:, j], cell).gather(1, cell_index[..., None].expand(-1, -1, cell * cell))
        rank = (cell_logits < logit_at[..., None]).sum(-1).float() / (cell * cell)
        rank_score = torch.where(rank >= 0.2, ((rank - 0.2) / 0.8).clamp(0, 1), torch.zeros_like(rank))
        # ratio of the distance to the true point vs. the nearest other projected point
        distances = torch.cdist(reference, target, compute_mode="donot_use_mm_for_euclid_dist")
        true_distance = distances.diagonal(dim1=-2, dim2=-1)
        others = distances + torch.diag_embed(torch.full_like(true_distance, float("inf")))
        ratio = true_distance / (others.min(-1).values + 1e-8)
        ratio_score = torch.where(ratio < 0.85, ((0.85 - ratio) / 0.85).clamp(0, 1), torch.zeros_like(ratio))
        total += torch.where(checked, rank_score + ratio_score, torch.zeros_like(total))
    per_point = total / visible_count.clamp(min=1)
    seen = visible_count > 0
    return (per_point * seen).sum(1) / seen.sum(1).clamp(min=1)


def spatial_entropy(policy: torch.Tensor, grid: int = 16) -> torch.Tensor:
    """Mean entropy of the policy renormalised inside each of grid x grid cells. policy: (B, 1, H, W)."""
    cells = rearrange(policy[:, 0], "b (gh i) (gw j) -> b (gh gw) (i j)", gh=grid, gw=grid)
    cells = cells / (cells.sum(-1, keepdim=True) + 1e-8)
    return (-(cells * torch.log(cells + 1e-8)).sum(-1)).mean()


def fast_heatmap(images: torch.Tensor, threshold: int = 20, sigma: float = 2.0) -> torch.Tensor:
    """FAST corners (with NMS) of each grey image as a Gaussian-blurred map scaled to max 1. images (B, 3, H, W)."""
    fast = cv2.FastFeatureDetector_create(threshold=threshold, nonmaxSuppression=True)
    kernel = int(6 * sigma + 1) | 1
    maps = []
    for image in images:
        grey = cv2.cvtColor((image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8),
                            cv2.COLOR_RGB2GRAY)
        heat = np.zeros(grey.shape, np.float32)
        corners = fast.detect(grey, None)
        if corners:
            xy = np.array([[int(k.pt[0]), int(k.pt[1])] for k in corners])
            heat[xy[:, 1], xy[:, 0]] = 1.0
            heat = cv2.GaussianBlur(heat, (kernel, kernel), sigma)
            if heat.max() > 0:
                heat /= heat.max()
        maps.append(torch.from_numpy(heat))
    return torch.stack(maps)[:, None].to(images.device)


class TraqPointModel(RDDModel):
    """TraqPoint, one training stage per instance (see module docstring).

    Args:
        stage: "descriptor" (RDD losses) or "detector" (REINFORCE track reward).
        descriptor_checkpoint / keypoint_checkpoint / pretrained_backbone: As ``RDDModel``.
        backbone: Frozen DINOv3 ConvNeXt (default: the shared ConvNeXt-T; "official" = ConvNeXt-B).
        schedule_steps: Optimizer steps of the detector stage (official 55000); entropy
            weight and FAST warm-up follow this length.
        grid_cell / global_samples: Sampling on view 0 (official 40 / 112 at 480 x 480).
        reward_cell / match_threshold: Rank cell (60) and descriptor cosine threshold (0.5).
        supervision_weight / supervision_fraction: FAST warm-up weight (10) and length (10 %).
    """

    descriptor_class = TraqPointDescriptor
    detector_class = TraqPointDetector
    skip_batch_if_any_short = True

    def __init__(self, stage: str = "descriptor", descriptor_checkpoint: str | None = None,
                 keypoint_checkpoint: str | None = None, pretrained_backbone: bool = True,
                 schedule_steps: int = 55000, grid_cell: int = 40, global_samples: int = 112, reward_cell: int = 60,
                 match_threshold: float = 0.5, supervision_weight: float = 10.0,
                 supervision_fraction: float = 0.1, backbone: str = DINOV3) -> None:
        super().__init__(stage, descriptor_checkpoint, keypoint_checkpoint, pretrained_backbone, backbone=backbone)
        self.n_views = 5 if stage == "detector" else 2
        self.schedule_steps = schedule_steps
        self.grid_cell, self.global_samples = grid_cell, global_samples
        self.reward_cell, self.match_threshold = reward_cell, match_threshold
        self.supervision_weight, self.supervision_fraction = supervision_weight, supervision_fraction

    def train(self, mode: bool = True) -> "TraqPointModel":
        """Whole model in train mode, frozen part included (official: dropout of the frozen
        descriptor stays active when it computes the reward)."""
        return nn.Module.train(self, mode)

    @torch.no_grad()
    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """Resize to multiples of 32, DKD on sigmoid(logits), bicubic descriptors (align_corners=True)."""
        h, w = image.shape[-2:]
        h32, w32 = h // 32 * 32, w // 32 * 32
        resized = F.interpolate(image, (h32, w32), mode="bilinear", align_corners=False)
        descriptors, _ = self.descriptor(resized)
        if self.keypoint_model is not None:  # descriptor stage (official ``extract_3rd_party``)
            found = self.keypoint_model.to(image.device).extract(resized, max_keypoints)
            pixels, values = found["keypoints"], found["keypoint_scores"]
        else:
            scores = torch.sigmoid(self.detector(resized))
            indices = self.dkd.candidates(scores, max_keypoints, alike_border=True)[0]
            keypoints, values, _ = self.dkd.refine(scores, indices)
            pixels = (keypoints + 1) / 2 * keypoints.new_tensor([w32 - 1, h32 - 1])
        return {"keypoints": pixels * pixels.new_tensor([w / w32, h / h32]),
                "descriptors": self.sample_descriptors(descriptors, pixels, (h32, w32)),
                "keypoint_scores": values}

    @staticmethod
    def sample_descriptors(descriptors: torch.Tensor, pixels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """(1, C, h, w) map, (N, 2) pixels of the (H, W) image -> (N, C) L2-normalised (official interpolator)."""
        grid = 2 * pixels / pixels.new_tensor([size[1] - 1, size[0] - 1]) - 1
        sampled = F.grid_sample(F.normalize(descriptors, dim=1), grid.view(1, 1, -1, 2), mode="bicubic",
                                align_corners=True)
        return F.normalize(rearrange(sampled, "1 c 1 n -> n c"), dim=-1)

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        if self.stage == "descriptor":
            return self.descriptor_loss(batch)
        return self.track_loss(batch, step)

    def track_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """REINFORCE on the track reward - entropy bonus (+ FAST warm-up)."""
        images = batch["images"]
        b, v, _, height, width = images.shape
        flat = rearrange(images, "b v c h w -> (b v) c h w")
        with torch.no_grad():
            descriptors = rearrange(self.descriptor(flat)[0], "(b v) c h w -> b v c h w", v=v)
        logits = rearrange(self.detector(flat), "(b v) 1 h w -> b v 1 h w", v=v)
        reference = logits[:, 0]
        log_policy = F.log_softmax(reference.flatten(1), dim=1).view_as(reference)
        points, log_probs = sample_points(reference, log_policy, self.grid_cell, self.global_samples)
        homographies = batch["homographies"]
        relative = torch.stack([relative_homography(homographies, 0, j) for j in range(1, v)], 1)
        with torch.no_grad():
            source = warp_points(points, torch.linalg.inv(homographies[:, 0]).float())
            on_source = ((source >= 0) & (source <= (batch["source_size"][:, None] - 1).to(source))).all(-1)
            reward = track_reward(points, descriptors, logits.detach(), relative, on_source, self.reward_cell,
                                  self.match_threshold)
        progress = min(1.0, step / self.schedule_steps)
        entropy = spatial_entropy(log_policy.exp())
        policy_loss = -(reward * log_probs.sum(1)).mean()
        rl_loss = policy_loss - (0.015 - 0.01 * progress) * entropy
        cutoff = self.schedule_steps * self.supervision_fraction
        logs = {"reward": float(reward.mean()), "policy": float(policy_loss), "entropy": float(entropy),
                "supervision": 0.0}
        if step < cutoff:  # FAST warm-up
            supervision = F.mse_loss(torch.sigmoid(reference), fast_heatmap(images[:, 0]))
            logs["supervision"] = float(supervision)
            loss = (0.1 + 0.9 * step / cutoff) * rl_loss + self.supervision_weight * (1 - step / cutoff) * supervision
            return loss, logs
        return rl_loss, logs
