"""P6 RIPE (Künzel et al., ICCV 2025), own implementation following fraunhoferhhi/RIPE.

Network (official ``vgg_hyper``): ImageNet-normalised RGB -> VGG19-BN
(``features[:40]``); the maps before each of the 4 max-pools (64, 128, 256,
512 channels at 1, 1/2, 1/4, 1/8 resolution) are kept. A U-Net decoder of 4
"refiners" (1x1 conv block + 8 depth-wise 5x5 blocks, residual) runs from 1/8
up to full resolution; each refiner outputs 1 heatmap logit channel (summed
over the levels after upsampling) and a context passed to the next level.
Descriptors are "hypercolumns": the 4 encoder maps are sampled at the
keypoint (bilinear), concatenated (960 values) and reduced to 256 by a 1x1
convolution, then L2-normalised.

Training (``ripe/train.py``, REINFORCE): the heatmap is split into 8x8 cells.
In each cell one pixel is drawn from the softmax over its 64 logits and kept
with probability sigmoid(logit); the log-probability of both draws is the
policy. Kept points of the two images are matched (mutual nearest neighbour)
and a geometric model is fitted with RANSAC. For an image pair of the same
place every inlier match is rewarded with +1, for a pair of different places
with -1; all other cell pairs get a small penalty (schedule alpha). The policy
loss is -mean(reward_ij * (logp_i + logp_j)) over all pairs of cells inside
the image; a keypoint penalty pushes up the log-probability of kept points.
Descriptors get a contrastive loss on the RANSAC inliers (same place: margin
vs. the hardest second-nearest neighbour; different places: push apart).

Changes for the 04xxx setting (exp04003): same-place pairs are two homography
views of one COCO image, different-place pairs take the second view from
another image of the batch (odd batch items); RANSAC fits a homography
(poselib, 1 px) instead of a fundamental matrix; cells are "inside the
image" when all their pixels map into the source image (official: outside
the resize padding).

Shapes: B = batch, h x w = cells (H/8 x W/8), N = h * w, M = matches,
D = 256.
"""

from __future__ import annotations

import numpy as np
import poselib
import torch
import torch.nn.functional as F
import torchvision.models as tvm
from einops import rearrange
from torch import nn

from .backbones import DINOV3, Pyramid
from .base import LocalFeatureModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
WINDOW = 8          # cell size of the keypoint sampler
TRAIN_BORDER = 16   # kept points closer than this to the image border are dropped in training


class Refiner(nn.Module):
    """One decoder level: 1x1 block, depth-wise 5x5 blocks, residual average, 1x1 output.

    Every block is conv -> BatchNorm -> ReLU -> 1x1 conv (official ``ConvRefiner``).
    """

    def __init__(self, c_in: int, hidden: int, c_out: int, n_blocks: int = 8, kernel: int = 5) -> None:
        super().__init__()

        def block(a: int, b: int, k: int, depthwise: bool) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(a, b, k, padding=k // 2, groups=a if depthwise else 1),
                                 nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.Conv2d(b, b, 1))

        self.block1 = block(c_in, hidden, 1, depthwise=False)
        self.hidden_blocks = nn.Sequential(*[block(hidden, hidden, kernel, depthwise=True) for _ in range(n_blocks)])
        self.out_conv = nn.Conv2d(hidden, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, c_in, h, w) -> (B, c_out, h, w)."""
        x0 = self.block1(x)
        return self.out_conv((self.hidden_blocks(x0) + x0) / 1.4)


class Encoder(nn.Module):
    """VGG19-BN up to the 4th max-pool; returns the map before every max-pool."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        vgg = tvm.vgg19_bn(weights=tvm.VGG19_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        self.layers = nn.ModuleList(vgg.features[:40])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """(B, 3, H, W) -> [(B, 64, H, W), (B, 128, H/2, W/2), (B, 256, H/4, W/4), (B, 512, H/8, W/8)]."""
        features = []
        for layer in self.layers:
            if isinstance(layer, nn.MaxPool2d):
                features.append(x)
            x = layer(x)
        return features


class Decoder(nn.Module):
    """Refiners for the 1/8, 1/4, 1/2 and 1/1 levels (keys = downsampling factor)."""

    def __init__(self) -> None:
        super().__init__()
        # in = encoder channels + context of the coarser level; out = 1 heatmap logit + context
        self.layers = nn.ModuleDict({"8": Refiner(512, 512, 256 + 1), "4": Refiner(256 + 256, 256, 128 + 1),
                                     "2": Refiner(128 + 128, 128, 64 + 1), "1": Refiner(64 + 64, 64, 1 + 1)})


class RIPENetwork(nn.Module):
    """Encoder + decoder (official ``VGG`` backbone in "dect" mode)."""

    def __init__(self, pretrained: bool, backbone: str = "official") -> None:
        """
        Args:
            pretrained: Pretrained backbone weights.
            backbone: "official" (VGG19-BN) or a timm model name giving the
                same 4 maps (1, 1/2, 1/4, 1/8; 64, 128, 256, 512 channels) via
                ``backbones.Pyramid``.
        """
        super().__init__()
        self.encoder = (Encoder(pretrained) if backbone == "official"
                        else Pyramid(backbone, (1, 2, 4, 8), (64, 128, 256, 512), pretrained))
        self.decoder = Decoder()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """(B, 3, H, W) RGB in [0, 1] -> heatmap logits (B, 1, H, W) and the 4 encoder maps (finest first).

        The VGG gets the ImageNet-normalised image; ``Pyramid`` normalises inside.
        """
        if isinstance(self.encoder, Encoder):
            features = self.encoder((image - self.mean) / self.std)
        else:
            features = self.encoder(image)
        heatmap, context = 0, None
        for i, (scale, feature) in enumerate(zip(("8", "4", "2", "1"), reversed(features))):
            inputs = feature if context is None else torch.cat([feature, context], 1)
            out = self.decoder.layers[scale](inputs)
            heatmap, context = heatmap + out[:, :1], out[:, 1:]
            if i < 3:  # upsample both to the next finer level
                size = features[-(i + 2)].shape[-2:]
                heatmap = F.interpolate(heatmap, size=size, mode="bilinear", align_corners=False)
                context = F.interpolate(context, size=size, mode="bilinear", align_corners=False)
        return heatmap, features


def sample_cells(heatmap: torch.Tensor) -> dict:
    """Draw one candidate pixel per 8x8 cell and decide whether to keep it.

    Args:
        heatmap: (B, 1, H, W) logits, H and W multiples of 8.

    Returns:
        keypoints (B, N, 2) pixel (x, y) of each cell's candidate, log_probs
        (B, N) of both draws, accepted (B, N) bool.
    """
    cells = rearrange(heatmap[:, 0], "b (h i) (w j) -> b h w (i j)", i=WINDOW, j=WINDOW)
    choose = torch.distributions.Categorical(logits=cells)
    choice = choose.sample()                                     # (B, h, w) index inside the cell
    chosen_logit = cells.gather(-1, choice[..., None])[..., 0]
    keep = torch.distributions.Bernoulli(logits=chosen_logit)
    accepted = keep.sample()
    log_probs = choose.log_prob(choice) + keep.log_prob(accepted)
    h, w = choice.shape[1:]
    rows = torch.arange(h, device=heatmap.device)[:, None] * WINDOW + choice // WINDOW
    cols = torch.arange(w, device=heatmap.device)[None, :] * WINDOW + choice % WINDOW
    keypoints = torch.stack([cols, rows], -1).float()            # (B, h, w, 2) as (x, y)
    return {"keypoints": rearrange(keypoints, "b h w c -> b (h w) c"),
            "log_probs": rearrange(log_probs, "b h w -> b (h w)"),
            "accepted": rearrange(accepted > 0, "b h w -> b (h w)")}


def inside_cells(homography: torch.Tensor, source_size: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Cells whose 64 pixels all come from inside the source image.

    Args:
        homography: (3, 3) source -> view (cv2 pixel convention).
        source_size: (2,) source (W, H).
        size: (H, W) of the view.

    Returns:
        (N,) bool.
    """
    height, width = size
    ys, xs = torch.meshgrid(torch.arange(height, device=homography.device, dtype=torch.float64),
                            torch.arange(width, device=homography.device, dtype=torch.float64), indexing="ij")
    points = torch.stack([xs, ys, torch.ones_like(xs)], -1) @ torch.linalg.inv(homography.double()).T
    points = points[..., :2] / points[..., 2:]
    limit = source_size.to(points) - 1
    inside = ((points >= 0) & (points <= limit)).all(-1).float()  # (H, W)
    cells = rearrange(inside, "(h i) (w j) -> (h w) (i j)", i=WINDOW, j=WINDOW)
    return cells.amin(-1) > 0


def mutual_nearest(desc0: torch.Tensor, desc1: torch.Tensor) -> torch.Tensor:
    """(M, 2) index pairs that are each other's nearest neighbour (Euclidean)."""
    dist = torch.cdist(desc0, desc1, compute_mode="donot_use_mm_for_euclid_dist")
    nn01, nn10 = dist.argmin(1), dist.argmin(0)
    ids0 = torch.arange(len(desc0), device=desc0.device)
    mutual = nn10[nn01] == ids0
    return torch.stack([ids0[mutual], nn01[mutual]], 1)


def ransac_inliers(points0: torch.Tensor, points1: torch.Tensor, threshold: float, min_matches: int) -> torch.Tensor:
    """Inlier mask of a RANSAC homography (poselib); all False below ``min_matches`` or on failure."""
    if len(points0) < min_matches:
        return torch.zeros(len(points0), dtype=torch.bool, device=points0.device)
    homography, info = poselib.estimate_homography(points0.detach().cpu().double().numpy(),
                                                   points1.detach().cpu().double().numpy(),
                                                   {"max_reproj_error": threshold})
    if homography is None:
        return torch.zeros(len(points0), dtype=torch.bool, device=points0.device)
    return torch.as_tensor(np.asarray(info["inliers"], dtype=bool), device=points0.device)


def contrastive_loss(desc0: torch.Tensor, desc1: torch.Tensor, matches: torch.Tensor, inliers: torch.Tensor,
                     same_place: bool, pos_margin: float, neg_margin: float) -> torch.Tensor:
    """Descriptor loss on the RANSAC inliers (all matches if fewer than 8 inliers).

    Args:
        desc0, desc1: (N0, D), (N1, D) descriptors of all cells.
        matches: (M, 2) indices into desc0 / desc1.
        inliers: (M,) bool.

    Same place: hinge of pos_margin + d(match) - d(hardest negative), where the
    hardest negative is the smaller of the two second-nearest distances (from
    each matched descriptor to all descriptors of the other image). Different
    places: hinge of neg_margin - d(match).
    """
    if inliers.sum() < 8:
        inliers = torch.ones_like(inliers)
    a, b = desc0[matches[inliers, 0]], desc1[matches[inliers, 1]]
    positive = F.pairwise_distance(a, b)
    if not same_place:
        return torch.clamp(neg_margin - positive, min=0).sum() / (len(a) + 1e-8)

    def second_nearest(x: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(x, others, compute_mode="donot_use_mm_for_euclid_dist")
        return dist.topk(2, dim=1, largest=False).values[:, 1]

    hardest = torch.minimum(second_nearest(a, desc1), second_nearest(b, desc0))
    return torch.clamp(pos_margin + positive - hardest, min=0).sum() / (len(a) + 1e-8)


def pair_terms(log_probs0: torch.Tensor, log_probs1: torch.Tensor, selected0: torch.Tensor, selected1: torch.Tensor,
               inside0: torch.Tensor, inside1: torch.Tensor, matches: torch.Tensor, inliers: torch.Tensor,
               same_place: bool, fp_penalty: float, kp_penalty: float) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Policy-gradient terms of one image pair.

    The reward of a pair of cells (i, j), both inside the image, is +1 (same
    place) / -1 (different places) if (i, j) is a RANSAC inlier match and
    ``fp_penalty`` (sign flipped for different places) otherwise. The official
    code builds the dense (N0, N1) reward matrix; the sum of reward_ij *
    (logp_i + logp_j) is computed here without it:
    sum = p * (n1 * sum_i logp_i + n0 * sum_j logp_j) + sum_inliers (r - p) * (logp_i + logp_j).

    Args:
        log_probs0, log_probs1: (N0,), (N1,) of all cells.
        selected0, selected1: (N,) kept and inside (the points that were matched).
        inside0, inside1: (N,) cells inside the image.
        matches: (M, 2) indices over all cells; inliers (M,) bool.

    Returns:
        Sum of reward * log-probability over the dense matrix, its number of
        entries, and the keypoint-penalty term.
    """
    reward = 1.0 if same_place else -1.0
    penalty = fp_penalty if same_place else -fp_penalty
    lp0, lp1 = log_probs0[inside0], log_probs1[inside1]
    n0, n1 = len(lp0), len(lp1)
    total = penalty * (n1 * lp0.sum() + n0 * lp1.sum())
    pairs = matches[inliers]
    total = total + (reward - penalty) * (log_probs0[pairs[:, 0]] + log_probs1[pairs[:, 1]]).sum()
    keypoint = (log_probs0[selected0] * kp_penalty).mean() + (log_probs1[selected1] * kp_penalty).mean()
    return total, n0 * n1, keypoint


class RIPEModel(LocalFeatureModel):
    """RIPE network, REINFORCE training on same / different place pairs.

    Args:
        pretrained_backbone: Pretrained backbone weights (official True).
        backbone: See ``RIPENetwork`` (default: the shared DINOv3 ConvNeXt-T; "official" = VGG19-BN).
        schedule_steps: Optimizer steps of the run; the penalties ramp up over the first third.
        fp_penalty, kp_penalty: Official -1e-7 / -7e-7.
        descriptor_weight: Contrastive loss weight (official 5).
        pos_margin, neg_margin: Contrastive margins (official 0.2).
        inlier_threshold: RANSAC reprojection threshold in pixels (official 1.0).
        min_matches: Below this, no RANSAC (official 8).
        nms_radius: Local-maximum window radius at inference (official 3x3).
    """

    def __init__(self, pretrained_backbone: bool = True, schedule_steps: int = 20000, fp_penalty: float = -1e-7,
                 kp_penalty: float = -7e-7, descriptor_weight: float = 5.0, pos_margin: float = 0.2,
                 neg_margin: float = 0.2, inlier_threshold: float = 1.0, min_matches: int = 8,
                 nms_radius: int = 1, backbone: str = DINOV3) -> None:
        super().__init__()
        self.net = RIPENetwork(pretrained_backbone, backbone)
        self.conv_dim_reduction_coarse_desc = nn.Conv1d(64 + 128 + 256 + 512, 256, 1)
        self.schedule_steps = schedule_steps
        self.fp_penalty, self.kp_penalty = fp_penalty, kp_penalty
        self.descriptor_weight = descriptor_weight
        self.pos_margin, self.neg_margin = pos_margin, neg_margin
        self.inlier_threshold, self.min_matches = inlier_threshold, min_matches
        self.nms_radius = nms_radius

    def describe(self, features: list[torch.Tensor], keypoints: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Hypercolumn descriptors.

        Args:
            features: Encoder maps (finest first).
            keypoints: (B, N, 2) pixel (x, y) in the (H, W) image.
            size: (H, W).

        Returns:
            (B, N, 256) L2-normalised.
        """
        height, width = size
        grid = 2 * keypoints / keypoints.new_tensor([width - 1, height - 1]) - 1
        grid = grid[:, :, None]                                   # (B, N, 1, 2)
        columns = [F.grid_sample(f.float(), grid, mode="bilinear", align_corners=True)[..., 0] for f in features]
        descriptors = self.conv_dim_reduction_coarse_desc(torch.cat(columns, 1))  # (B, 960, N) -> (B, 256, N)
        # float32 after the (possibly bf16-autocast) 1x1 conv, for matching and the contrastive loss
        return F.normalize(rearrange(descriptors.float(), "b d n -> b n d"), dim=-1)

    @torch.no_grad()
    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """3x3 local maxima of the heatmap, top scores, hypercolumn descriptors."""
        heatmap, features = self.net(image)
        logits = heatmap[0, 0]
        k = 2 * self.nms_radius + 1
        peaks = logits == F.max_pool2d(logits[None, None], k, stride=1, padding=self.nms_radius)[0, 0]
        ys, xs = torch.nonzero(peaks, as_tuple=True)
        scores = logits[ys, xs]
        order = scores.argsort(descending=True)[:max_keypoints]
        keypoints = torch.stack([xs, ys], -1)[order].float()
        descriptors = self.describe(features, keypoints[None], logits.shape)[0]
        return {"keypoints": keypoints, "descriptors": descriptors, "keypoint_scores": torch.sigmoid(scores[order])}

    def alpha(self, step: int) -> float:
        """Penalty scale: 0 -> 1 over the first third of the run, then 1 (official LinearWithPlateaus)."""
        return min(1.0, step / (self.schedule_steps / 3))

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """REINFORCE + keypoint penalty + contrastive descriptor loss.

        Item i pairs view 0 of image i with view 1 of image i (same place, even
        i) or of image i - 1 (different place, odd i; a batch of 1 has only the
        same-place pair).
        """
        images, homographies, source_size = batch["images"], batch["homographies"], batch["source_size"]
        b, height, width = images.shape[0], images.shape[-2], images.shape[-1]
        same_place = [i % 2 == 0 or b == 1 for i in range(b)]
        partner = [i if same_place[i] else i - 1 for i in range(b)]
        first, second = images[:, 0], images[partner, 1]
        alpha = self.alpha(step)
        # the two image sets go through the network separately (BatchNorm statistics as official)
        outputs = []
        for view, items in ((first, [(i, 0) for i in range(b)]), (second, [(j, 1) for j in partner])):
            heatmap, features = self.net(view)
            drawn = sample_cells(heatmap.float())  # probabilities in float32 under bf16 autocast
            x, y = drawn["keypoints"].unbind(-1)
            drawn["accepted"] &= (x >= TRAIN_BORDER) & (y >= TRAIN_BORDER) & (x < width - TRAIN_BORDER) & (
                y < height - TRAIN_BORDER)
            drawn["inside"] = torch.stack([inside_cells(homographies[i, v], source_size[i], (height, width))
                                           for i, v in items])
            drawn["descriptors"] = self.describe(features, drawn["keypoints"], (height, width))
            outputs.append(drawn)
        out0, out1 = outputs
        policy_sum, policy_count, keypoint_terms, descriptor_terms = 0.0, 0, [], []
        n_inliers, n_kept = 0.0, 0.0
        for i in range(b):
            selected0 = out0["accepted"][i] & out0["inside"][i]
            selected1 = out1["accepted"][i] & out1["inside"][i]
            n_kept += float(selected0.sum() + selected1.sum()) / (2 * b)
            if selected0.sum() < 16 or selected1.sum() < 16:
                continue  # official: item skipped
            ids0, ids1 = torch.nonzero(selected0)[:, 0], torch.nonzero(selected1)[:, 0]
            with torch.no_grad():
                relative = mutual_nearest(out0["descriptors"][i, ids0], out1["descriptors"][i, ids1])
            matches = torch.stack([ids0[relative[:, 0]], ids1[relative[:, 1]]], 1)
            inliers = ransac_inliers(out0["keypoints"][i, matches[:, 0]], out1["keypoints"][i, matches[:, 1]],
                                     self.inlier_threshold, self.min_matches)
            total, count, keypoint = pair_terms(out0["log_probs"][i], out1["log_probs"][i], selected0, selected1,
                                                out0["inside"][i], out1["inside"][i], matches, inliers,
                                                same_place[i], self.fp_penalty * alpha, self.kp_penalty * alpha)
            policy_sum, policy_count = policy_sum + total, policy_count + count
            keypoint_terms.append(keypoint)
            descriptor_terms.append(contrastive_loss(out0["descriptors"][i], out1["descriptors"][i], matches, inliers,
                                                     same_place[i], self.pos_margin, self.neg_margin))
            if same_place[i]:
                n_inliers += float(inliers.sum()) / sum(same_place)
        if not keypoint_terms:  # every item skipped (official would fail); zero loss keeps the graph
            zero = out0["log_probs"].sum() * 0
            return zero, {"loss_policy": 0.0, "loss_keypoint": 0.0, "loss_descriptor": 0.0, "kept": n_kept,
                          "inliers_same_place": 0.0}
        policy = policy_sum / policy_count
        keypoint = torch.stack(keypoint_terms).mean()
        descriptor = torch.stack(descriptor_terms).mean()
        loss = -(policy + keypoint) + self.descriptor_weight * descriptor
        return loss, {"loss_policy": float(-policy), "loss_keypoint": float(-keypoint),
                      "loss_descriptor": float(descriptor), "kept": n_kept, "inliers_same_place": n_inliers}
