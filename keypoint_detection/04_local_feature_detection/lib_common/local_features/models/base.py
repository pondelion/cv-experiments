"""Interface of every 04xxx method, and shared detection helpers.

A method turns one image into keypoints, scores and L2-normalised
descriptors (``extract``) and, if it learns, gives a loss on a training batch
(``training_loss``). The evaluation (exp04002) only calls ``extract``, so rule
based and learned methods are scored the same way.

Shapes: B = batch, V = views, N = keypoints, D = descriptor size,
H x W = image size, h x w = map size.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LocalFeatureModel(nn.Module):
    """Base class.

    Attributes:
        trainable: False for rule-based methods (no training run, test only).
        grayscale: The method works on grey images (converted inside ``extract``).
        n_views: Views per training item the method needs (2 = image pairs).
    """

    trainable = True
    grayscale = False
    n_views = 2

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """Keypoints of one image.

        Args:
            image: (1, 3, H, W) RGB in [0, 1].
            max_keypoints: Budget (top scores, detection threshold 0).

        Returns:
            keypoints (N, 2) pixels (centre = integer), descriptors (N, D)
            L2-normalised, keypoint_scores (N,).
        """
        raise NotImplementedError

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """Loss on a batch from ``CocoHomographyTrain``.

        Args:
            batch: images (B, V, 3, H, W), homographies (B, V, 3, 3).
            step: Optimizer step (for schedules inside the loss).

        Returns:
            Scalar loss and a dict of floats to log.
        """
        raise NotImplementedError

    def optim_parameters(self) -> list:
        """Parameter groups for the optimizer (default: all trainable parameters)."""
        return [p for p in self.parameters() if p.requires_grad]


def to_gray(image: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) RGB -> (B, 1, H, W) grey (ITU-R 601 weights, as kornia / OpenCV)."""
    weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (image * weights).sum(1, keepdim=True)


def simple_nms(scores: torch.Tensor, radius: int) -> torch.Tensor:
    """SuperPoint's fast NMS (also in ALIKE / ALIKED): local maxima plus two rounds of
    maxima among the points not suppressed by an earlier maximum; others set to 0.

    Args:
        scores: (B, 1, H, W).
    """
    def max_pool(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, 2 * radius + 1, stride=1, padding=radius)

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        suppressed = max_pool(max_mask.float()) > 0
        remaining = torch.where(suppressed, zeros, scores)
        max_mask = max_mask | ((remaining == max_pool(remaining)) & ~suppressed)
    return torch.where(max_mask, scores, zeros)


def top_keypoints(scores: torch.Tensor, max_keypoints: int, nms_radius: int, border: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Highest local maxima of a full-resolution score map.

    Args:
        scores: (1, 1, H, W).
        max_keypoints: Budget.
        nms_radius: NMS window radius (px).
        border: Pixels removed at the image border.

    Returns:
        keypoints (N, 2) integer pixel centres as float, scores (N,).
    """
    suppressed = simple_nms(scores, nms_radius) if nms_radius > 0 else scores.clone()
    if border > 0:
        suppressed[..., :border, :] = 0
        suppressed[..., -border:, :] = 0
        suppressed[..., :, :border] = 0
        suppressed[..., :, -border:] = 0
    flat = suppressed.flatten()
    count = min(max_keypoints, int((flat > 0).sum()))
    values, indices = flat.topk(count)
    width = scores.shape[-1]
    keypoints = torch.stack([indices % width, indices // width], -1).float()
    return keypoints, values


def l2_normalize(descriptors: torch.Tensor) -> torch.Tensor:
    """Unit-length rows."""
    return F.normalize(descriptors, dim=-1)
