"""XFeat (Potje et al., CVPR 2024): a light CNN with keypoints at 1/8 resolution.

Own implementation following the official code (verlab/accelerated_features).
The network keeps the official layer names, so the official weights load into
it (used by the test against the official code).

How XFeat works:
    * Features: a small CNN on the grey image; maps at 1/8, 1/16 and 1/32 are
      summed at 1/8 into 64-d dense descriptors.
    * Keypoints: each 8 x 8 pixel cell gets 65 logits (64 positions inside the
      cell + "no keypoint"), computed straight from the raw pixels of the cell.
    * Reliability: a sigmoid map at 1/8 telling how well a descriptor matches.
    * Score of a keypoint = (in-cell softmax probability) x (reliability).

Training (official ``xfeat_synthetic`` scheme, homography pairs only):
    * dual-softmax loss on dense 1/8 correspondences (temperature 0.2),
    * fine position: an MLP on the two matched descriptors classifies which of
      the 64 pixels of the cell is the exact match, weighted by match confidence,
    * reliability: L1 between the reliability map and the match confidence,
    * keypoints: 65-way classification against a teacher's keypoints.
  Official teacher = public ALIKE-t; here the teacher is our COCO-trained P2
  ALIKED (``teacher_checkpoint``), so that no externally trained weight enters.

Shapes: B = batch, N = points, C = channels, H x W = image, h x w = H/8 x W/8.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..data import relative_homography
from ..geometry import warp_points
from .backbones import LIGHT, Pyramid
from .base import LocalFeatureModel


class BasicLayer(nn.Module):
    """Conv -> BatchNorm (no affine) -> ReLU."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.layer = nn.Sequential(nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=padding, bias=False),
                                   nn.BatchNorm2d(c_out, affine=False), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def mlp_layer(c_in: int, c_out: int) -> list[nn.Module]:
    """Linear -> BatchNorm1d (no affine) -> ReLU."""
    return [nn.Linear(c_in, c_out), nn.BatchNorm1d(c_out, affine=False), nn.ReLU(inplace=True)]


class XFeatNetwork(nn.Module):
    """The official XFeat CNN (same parameter names as ``XFeatModel`` in modules/model.py)."""

    def __init__(self, backbone: str = "official", pretrained_backbone: bool = True) -> None:
        """
        Args:
            backbone: "official" (block1..block5 on the normalised grey image)
                or a timm model name giving the same 1/8, 1/16, 1/32 maps (64
                channels each) from the grey image copied to 3 channels, via
                ``backbones.Pyramid``. The keypoint head always reads the 8 x 8
                pixel cells of the normalised grey image.
            pretrained_backbone: Load the timm weights.
        """
        super().__init__()
        self.norm = nn.InstanceNorm2d(1)
        if backbone == "official":
            # Shortcut from the raw image to 1/4 resolution.
            self.skip1 = nn.Sequential(nn.AvgPool2d(4, stride=4), nn.Conv2d(1, 24, 1))
            self.block1 = nn.Sequential(BasicLayer(1, 4), BasicLayer(4, 8, stride=2), BasicLayer(8, 8),
                                        BasicLayer(8, 24, stride=2))                         # -> 1/4
            self.block2 = nn.Sequential(BasicLayer(24, 24), BasicLayer(24, 24))
            self.block3 = nn.Sequential(BasicLayer(24, 64, stride=2), BasicLayer(64, 64),
                                        BasicLayer(64, 64, 1, padding=0))                    # -> 1/8
            self.block4 = nn.Sequential(BasicLayer(64, 64, stride=2), BasicLayer(64, 64), BasicLayer(64, 64))
            self.block5 = nn.Sequential(BasicLayer(64, 128, stride=2), BasicLayer(128, 128), BasicLayer(128, 128),
                                        BasicLayer(128, 64, 1, padding=0))                   # -> 1/32
            self.pyramid = None
        else:
            self.pyramid = Pyramid(backbone, (8, 16, 32), (64, 64, 64), pretrained_backbone)
        self.block_fusion = nn.Sequential(BasicLayer(64, 64), BasicLayer(64, 64), nn.Conv2d(64, 64, 1))
        self.heatmap_head = nn.Sequential(BasicLayer(64, 64, 1, padding=0), BasicLayer(64, 64, 1, padding=0),
                                          nn.Conv2d(64, 1, 1), nn.Sigmoid())
        self.keypoint_head = nn.Sequential(BasicLayer(64, 64, 1, padding=0), BasicLayer(64, 64, 1, padding=0),
                                           BasicLayer(64, 64, 1, padding=0), nn.Conv2d(64, 65, 1))
        # Fine matcher: two 64-d descriptors -> 64 logits over the pixels of the 8 x 8 cell.
        self.fine_matcher = nn.Sequential(*mlp_layer(128, 512), *mlp_layer(512, 512), *mlp_layer(512, 512),
                                          *mlp_layer(512, 512), nn.Linear(512, 64))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            image: (B, C, H, W), H and W multiples of 32 (any C: channels are averaged).

        Returns:
            descriptors (B, 64, h, w) unnormalised, keypoint logits (B, 65, h, w),
            reliability (B, 1, h, w) in [0, 1].
        """
        with torch.no_grad():
            gray = image.mean(1, keepdim=True)                             # (B, 1, H, W)
            x = self.norm(gray)
        if self.pyramid is None:
            x2 = self.block2(self.block1(x) + self.skip1(x))               # (B, 24, H/4, W/4)
            x3 = self.block3(x2)                                           # (B, 64, h, w)
            x4 = self.block4(x3)                                           # (B, 64, h/2, w/2)
            x5 = self.block5(x4)                                           # (B, 64, h/4, w/4)
        else:
            x3, x4, x5 = self.pyramid(gray.expand(-1, 3, -1, -1))          # same shapes
        size = x3.shape[-2:]
        fused = x3 + F.interpolate(x4, size, mode="bilinear") + F.interpolate(x5, size, mode="bilinear")
        descriptors = self.block_fusion(fused)
        # Each 8 x 8 pixel cell as 64 channels (channel = row-major position inside the cell).
        cells = rearrange(x, "b 1 (h y) (w x) -> b (y x) h w", y=8, x=8)   # (B, 64, h, w)
        return descriptors, self.keypoint_head(cells), self.heatmap_head(descriptors)


def cell_heatmap(logits: torch.Tensor) -> torch.Tensor:
    """65-way softmax per cell, drop "no keypoint", lay the 64 values out as pixels.

    Args:
        logits: (B, 65, h, w).

    Returns:
        (B, 1, 8h, 8w) keypoint probability per pixel.
    """
    probability = F.softmax(logits, 1)[:, :64]
    return rearrange(probability, "b (y x) h w -> b 1 (h y) (w x)", y=8, x=8)


def sample_official(feature_map: torch.Tensor, points: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
    """Read a map at pixels the way the official ``InterpolateSparse2d`` does.

    The official code divides by (W - 1, H - 1) but samples with
    align_corners=False; we keep that (it shifts reads by < 0.5 map cell).

    Args:
        feature_map: (B, C, h', w') covering an image of ``size`` = (W, H).
        points: (B, N, 2) pixels.

    Returns:
        (B, N, C).
    """
    w, h = size
    grid = 2 * points / points.new_tensor([w - 1, h - 1]) - 1
    sampled = F.grid_sample(feature_map, rearrange(grid, "b n two -> b n 1 two").to(feature_map.dtype),
                            mode=mode, align_corners=False)                # (B, C, N, 1)
    return rearrange(sampled, "b c n 1 -> b n c")


def dual_softmax_loss(desc0: torch.Tensor, desc1: torch.Tensor, temperature: float = 0.2
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy of the true partner in both row and column softmax.

    Args:
        desc0, desc1: (N, C), row i of both is a true match.

    Returns:
        loss, and per-match confidence (N,) = product of the two max probabilities (no gradient).
    """
    similarity = desc0 @ desc1.t() * temperature                            # (N, N)
    log01, log10 = F.log_softmax(similarity, 1), F.log_softmax(similarity.t(), 1)
    target = torch.arange(len(desc0), device=desc0.device)
    with torch.no_grad():
        confidence = log01.exp().max(1).values * log10.exp().max(1).values
    return F.nll_loss(log01, target) + F.nll_loss(log10, target), confidence


def fine_position_loss(fine_logits: torch.Tensor, points0: torch.Tensor, confidence: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Classify which of the 64 pixels of the view-0 cell is the exact match, weighted by confidence.

    Args:
        fine_logits: (N, 64) fine-matcher output.
        points0: (N, 2) fractional 1/8 coordinates in view 0.
        confidence: (N,) dual-softmax confidence.

    Returns:
        loss (x2 as official) and accuracy over matches with confidence > 0.1.
    """
    offset = ((points0 - points0.long()) * 8).long()                       # pixel inside the cell
    labels = offset[:, 0] + 8 * offset[:, 1]
    loss = F.cross_entropy(fine_logits, labels, reduction="none")
    correct = (fine_logits.argmax(1) == labels)[confidence > 0.1]
    return 2.0 * (loss * confidence / confidence.sum()).sum(), correct.float().mean()


def cell_labels(pixels: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """65-way cell labels from keypoints (64 = no keypoint; later keypoints overwrite earlier ones).

    Args:
        pixels: (N, 2) sub-pixel keypoints of an H x W image.
        h, w: 1/8 map size.

    Returns:
        (h * w,) labels.
    """
    cells = (pixels / 8).long()
    offsets = ((pixels / 8 - cells) * 8).long()
    labels = torch.full((h, w), 64, dtype=torch.long, device=pixels.device)
    labels[cells[:, 1], cells[:, 0]] = offsets[:, 0] + 8 * offsets[:, 1]
    return labels.flatten()


def distillation_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CE on all keypoint cells plus 1/32 as many random empty cells (official ``alike_distill_loss``).

    Args:
        logits: (65, h, w) of one image.
        labels: (h * w,).
    """
    logits = rearrange(logits, "c h w -> (h w) c")
    positive = (labels < 64).nonzero()[:, 0]
    negative = (labels == 64).nonzero()[:, 0]
    negative = negative[torch.randperm(len(negative)).to(labels.device)[:len(positive) // 32]]
    chosen = torch.cat([positive, negative])
    accuracy = (logits[chosen].argmax(1) == labels[chosen]).float().mean()
    return F.cross_entropy(logits[chosen], labels[chosen]), accuracy


class XFeatModel(LocalFeatureModel):
    """XFeat with the official synthetic-pair training.

    Args:
        teacher_checkpoint: best.pt of a P2 ALIKED run (keypoint teacher); None
            = untrained ALIKED (smoke runs only).
        teacher_model: ALIKED size of the teacher.
        teacher_top_k: Teacher keypoints per image (official 4096).
        min_correspondences: A pair with fewer 1/8 correspondences skips the whole batch (official 30).
        border_cells: Correspondences closer than this to the 1/8 border are dropped (official 2).
        backbone / pretrained_backbone: See ``XFeatNetwork`` (default: the shared
            light backbone, since XFeat is a light method).
        teacher_backbone: Backbone of the P2 run in ``teacher_checkpoint``.
    """

    def __init__(self, teacher_checkpoint: str | None = None, teacher_model: str = "aliked-n16",
                 teacher_top_k: int = 4096, min_correspondences: int = 30, border_cells: int = 2,
                 backbone: str = LIGHT, pretrained_backbone: bool = True, teacher_backbone: str = LIGHT) -> None:
        super().__init__()
        from .aliked import ALIKEDModel
        self.network = XFeatNetwork(backbone, pretrained_backbone)
        # teacher weights come from the P2 checkpoint (its backbone must match that run)
        self.teacher = ALIKEDModel(teacher_model, backbone=teacher_backbone, pretrained_backbone=False)
        if teacher_checkpoint is not None:
            state = torch.load(Path(teacher_checkpoint), map_location="cpu", weights_only=True)["model"]
            self.teacher.load_state_dict(state)
        self.teacher.requires_grad_(False).eval()
        self.teacher_top_k, self.min_correspondences, self.border_cells = teacher_top_k, min_correspondences, border_cells

    def train(self, mode: bool = True) -> "XFeatModel":
        """The teacher always stays in eval mode."""
        super().train(mode)
        self.teacher.eval()
        return self

    def optim_parameters(self) -> list:
        return list(self.network.parameters())

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """Official ``detectAndCompute`` with detection threshold 0 (protocol)."""
        h, w = image.shape[-2:]
        h32, w32 = h // 32 * 32, w // 32 * 32
        resized = F.interpolate(image, (h32, w32), mode="bilinear", align_corners=False)
        descriptors, logits, reliability = self.network(resized)
        descriptors = F.normalize(descriptors, dim=1)
        heatmap = cell_heatmap(logits)                                     # (1, 1, h32, w32)
        # Local maxima (5 x 5) of the per-pixel probability; integer pixels (x, y).
        peaks = (heatmap == F.max_pool2d(heatmap, 5, stride=1, padding=2)) & (heatmap > 0)
        points = peaks[0, 0].nonzero().flip(-1)[None].float()             # (1, N, 2)
        size = (w32, h32)
        scores = (sample_official(heatmap, points, size, "nearest")
                  * sample_official(reliability, points, size, "bilinear"))[0, :, 0]  # (N,)
        # The official code uses (0, 0) as padding and gives it score -1, so it never survives.
        scores = torch.where((points[0] == 0).all(-1), torch.full_like(scores, -1), scores)
        order = torch.argsort(-scores)[:max_keypoints]
        points, scores = points[:, order], scores[order]
        sampled = sample_official(descriptors, points, size, "bicubic")[0]
        keep = scores > 0
        pixels = points[0] * points.new_tensor([w / w32, h / h32])
        return {"keypoints": pixels[keep], "descriptors": F.normalize(sampled, dim=-1)[keep],
                "keypoint_scores": scores[keep]}

    def coarse_correspondences(self, homography: torch.Tensor, size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Dense 1/8 correspondences of one pair (official ``get_corresponding_pts``).

        Every cell corner (8x, 8y) of view 1 is mapped into view 0; at most one
        correspondence is kept per view-0 cell.

        Args:
            homography: (3, 3) view 1 -> view 0 pixels.
            size: (W, H) of both views.

        Returns:
            points0 (N, 2) fractional 1/8 coordinates in view 0, points1 (N, 2)
            integer 1/8 coordinates in view 1.
        """
        w, h = size
        ys, xs = torch.meshgrid(torch.arange(h // 8, device=homography.device),
                                torch.arange(w // 8, device=homography.device), indexing="ij")
        cells1 = rearrange(torch.stack([xs, ys], -1).float(), "h w two -> (h w) two")
        pixels0 = warp_points(cells1[None] * 8, homography[None])[0]
        good = (pixels0[:, 0] >= 0) & (pixels0[:, 1] >= 0) & (pixels0[:, 0] < w) & (pixels0[:, 1] < h)
        cells0, cells1 = pixels0[good] / 8, cells1[good]
        pad = self.border_cells
        limit = cells0.new_tensor([w // 8 - pad, h // 8 - pad])
        good = ((cells0 >= pad) & (cells0 < limit)).all(-1) & ((cells1 >= pad) & (cells1 < limit)).all(-1)
        cells0, cells1 = cells0[good], cells1[good]
        # One correspondence per view-0 cell (the official lookup table keeps one writer per cell).
        cell_index = cells0[:, 1].long() * (w // 8) + cells0[:, 0].long()
        first = torch.full((h // 8 * (w // 8),), len(cell_index), device=cell_index.device)
        first = first.scatter_reduce(0, cell_index, torch.arange(len(cell_index), device=cell_index.device), "amin")
        keep = first[first < len(cell_index)]
        return cells0[keep], cells1[keep]

    @torch.no_grad()
    def teacher_labels(self, gray: torch.Tensor) -> torch.Tensor:
        """65-way cell labels from the teacher's keypoints (64 = no keypoint).

        Args:
            gray: (1, 1, H, W) grey image in [0, 1] (the official teacher also sees the grey image).

        Returns:
            (h * w,) labels.
        """
        _, _, h, w = gray.shape
        image = gray.expand(-1, 3, -1, -1)
        _, scores = self.teacher.network(image)
        indices = self.teacher.dkd.candidates(scores, self.teacher_top_k)[0]
        keypoints, _, _ = self.teacher.dkd.refine(scores, indices)
        pixels = (keypoints + 1) / 2 * keypoints.new_tensor([w - 1, h - 1])  # (N, 2) sub-pixel
        return cell_labels(pixels, h // 8, w // 8)

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """Four losses per pair, averaged over pairs and losses (official ``loss = cat(items).mean()``)."""
        images = batch["images"]
        b, _, _, h, w = images.shape
        gray = [images[:, v].mean(1, keepdim=True) for v in range(2)]      # official: channel mean
        outputs = [self.network(g) for g in gray]
        h10 = relative_homography(batch["homographies"], 1, 0)
        items, logs = [], {"ds": 0.0, "fine": 0.0, "kp": 0.0, "reliability": 0.0, "fine_acc": 0.0,
                           "kp_acc": 0.0, "matches": 0.0}
        pairs = [self.coarse_correspondences(h10[i], (w, h)) for i in range(b)]
        if any(len(points0) < self.min_correspondences for points0, _ in pairs):
            # official: one short pair skips the whole batch; zero loss keeps the step harmless
            return sum(o[0].sum() for o in outputs) * 0.0, {"skipped": 1.0}
        for i, (points0, points1) in enumerate(pairs):
            (d0, k0, r0), (d1, k1, r1) = [(o[0][i], o[1][i], o[2][i, 0]) for o in outputs]
            x0, y0 = points0[:, 0].long(), points0[:, 1].long()
            x1, y1 = points1[:, 0].long(), points1[:, 1].long()
            m0, m1 = d0[:, y0, x0].t(), d1[:, y1, x1].t()                   # (N, 64)
            loss_ds, confidence = dual_softmax_loss(m0, m1)
            # Fine position: which pixel of the view-0 cell is the exact match.
            fine_logits = self.network.fine_matcher(torch.cat([m0, m1], -1))  # (N, 64)
            loss_fine, fine_acc = fine_position_loss(fine_logits, points0, confidence)
            loss_kp, acc_kp = [], []
            for v, logits in enumerate((k0, k1)):
                loss, accuracy = distillation_loss(logits, self.teacher_labels(gray[v][i:i + 1]))
                loss_kp.append(loss)
                acc_kp.append(accuracy)
            loss_kp = 2.0 * (loss_kp[0] + loss_kp[1])
            loss_rel = 3.0 * (F.l1_loss(r0[y0, x0], confidence) + F.l1_loss(r1[y1, x1], confidence))
            items += [loss_ds, loss_fine, loss_rel, loss_kp]
            for key, value in (("ds", loss_ds), ("fine", loss_fine), ("kp", loss_kp), ("reliability", loss_rel)):
                logs[key] += value.item()
            logs["fine_acc"] += fine_acc.nan_to_num(0.0).item()
            logs["kp_acc"] += (sum(acc_kp) / 2).item()
            logs["matches"] += len(points0)
        return torch.stack(items).mean(), {k: v / b for k, v in logs.items()}
