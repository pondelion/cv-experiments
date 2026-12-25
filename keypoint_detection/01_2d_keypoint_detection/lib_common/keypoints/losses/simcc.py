"""Public SimCC Gaussian encoding and KLDiscretLoss reduction."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .common import point_targets


class CoordinateClassificationLoss(KeypointCriterion):
    """Use normalized plain SimCC labels or RTMPose's label-softmax setting."""

    def __init__(
        self,
        input_size: tuple[int, int],
        rtmcc: bool = False,
    ) -> None:
        """Select parameters from the public COCO Res50/RTMPose configs.

        Args:
            input_size: Network input height and width.
            rtmcc: Use sigma (4.9, 5.66), beta 10 and label softmax.
        """
        super().__init__()
        self.input_size = input_size
        self.sigma = (4.9, 5.66) if rtmcc else (6.0, 6.0)
        self.beta = 10.0 if rtmcc else 1.0
        self.label_softmax = rtmcc

    def forward(
        self,
        output: KeypointOutput,
        batch: PointTargets,
    ) -> dict[str, torch.Tensor]:
        """Encode rounded input-coordinate bins and apply the public KL mean.

        Args:
            output: x_logits/y_logits.
            batch: Ground-truth coordinates and valid masks.

        Returns:
            Axis losses and their sum with the public reduction.
        """
        coordinates, valid = point_targets(batch)
        height, width = self.input_size
        input_xy = coordinates * coordinates.new_tensor([width, height]) - 0.5
        centers = torch.round(input_xy * 2)
        losses = {}
        for axis, name in enumerate(("x", "y")):
            logits = output[f"{name}_logits"].float()
            bins = logits.shape[-1]
            grid = torch.arange(bins, device=logits.device).float()
            sigma = self.sigma[axis]
            target = (
                -0.5 * ((grid - centers[..., axis, None]) / sigma).square()
            ).exp()
            eligible = valid & (centers[..., axis] - sigma * 3 < bins)
            eligible &= centers[..., axis] + sigma * 3 + 1 >= 0
            if self.label_softmax:
                target = (target * 10).softmax(-1)
            else:
                target = target / (sigma * math.sqrt(2 * math.pi))
            kl = F.kl_div(
                (logits * self.beta).log_softmax(-1), target, reduction="none"
            ).mean(-1)
            losses[name] = (kl * eligible).sum() / logits.shape[1]
        return {**losses, "total": losses["x"] + losses["y"]}
