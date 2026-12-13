"""Mutual students with historical EMA reviewers and multi-level heads."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .blocks.coordinates import spatial_peak
from .heatmap import HeatmapModel


class MultiLevelModel(HeatmapModel):
    """Supervise the decoder and a separate penultimate-stage spatial head."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
    ) -> None:
        """Add a second spatial prediction level.

        Args:
            backbone: Common feature extractor.
            channels: Feature widths.
            num_keypoints: Arbitrary point count.
            width: Decoder width.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        self.auxiliary = nn.Conv2d(channels[-2], num_keypoints, 1)

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict the main and penultimate-stage maps.

        Args:
            images: Normalized images.
            masks: Unused optional masks.

        Returns:
            Common predictions and auxiliary spatial supervision.
        """
        features = self.backbone(images)
        heatmaps = self.head(self.decoder(features))
        auxiliary = F.interpolate(
            self.auxiliary(features[-2]),
            size=heatmaps.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        coordinates, confidence = spatial_peak(heatmaps)
        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "heatmaps": heatmaps,
            "auxiliary_heatmaps": auxiliary,
        }


def keypoint_mix(images: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Occlude point-centered regions with patches from another image.

    Args:
        images: Normalized Bx3xHxW images.
        points: Detached normalized teacher point estimates.

    Returns:
        Strong views preserving the original coordinate system.
    """
    result = images.clone()
    h, w = images.shape[-2:]
    radius = max(1, min(h, w) // 16)
    for i in range(len(images)):
        # At batch size one, zero-fill instead of copying the same image.
        donor = (
            images[(i + 1) % len(images)]
            if len(images) > 1
            else torch.zeros_like(images[i])
        )
        for x, y in points[i, ::2].clamp(0, 1).tolist():
            x0, y0 = max(0, int(x * w) - radius), max(0, int(y * h) - radius)
            x1, y1 = min(w, int(x * w) + radius), min(h, int(y * h) + radius)
            result[i, :, y0:y1, x0:x1] = donor[:, y0:y1, x0:x1]
    return result * (0.8 + 0.4 * torch.rand((), device=images.device))


class TeacherReviewerModel(KeypointModel):
    """Train two students and two frozen historical reviewer copies."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        decay: float = 0.99,
    ) -> None:
        """Build independent students and initialize their EMA reviewers.

        Args:
            backbone: First student's feature extractor.
            channels: Feature channel metadata.
            num_keypoints: Number of labels.
            width: Decoder width.
            decay: Reviewer exponential moving-average coefficient.
        """
        super().__init__()
        self.students = nn.ModuleList(
            [
                MultiLevelModel(backbone, channels, num_keypoints, width),
                MultiLevelModel(
                    copy.deepcopy(backbone), channels, num_keypoints, width
                ),
            ]
        )
        self.reviewers = copy.deepcopy(self.students).requires_grad_(False)
        self.reviewers.eval()
        self.decay = decay

    def train(self, mode: bool = True) -> TeacherReviewerModel:
        """Keep reviewers in inference mode during student training.

        Args:
            mode: Requested student mode.

        Returns:
            This model.
        """
        super().train(mode)
        self.reviewers.eval()
        return self

    @torch.no_grad()
    def update_state(self) -> None:
        """Update reviewer parameters after a successful optimizer step."""
        for student, reviewer in zip(self.students, self.reviewers):
            for source, target in zip(
                student.parameters(), reviewer.parameters()
            ):
                target.lerp_(source, 1 - self.decay)
            for source, target in zip(student.buffers(), reviewer.buffers()):
                if target.is_floating_point():
                    target.lerp_(source, 1 - self.decay)
                else:
                    target.copy_(source)

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Use mutual weak-view targets for two strong-view students.

        Args:
            images: Weak views; strong views retain their coordinate system.
            masks: Unused optional masks.

        Returns:
            Primary predictions plus mutual and reviewer training tensors.
        """
        if not self.training:
            return self.students[0](images)
        with torch.no_grad():
            # Detach teacher targets, and avoid updating student BN twice.
            weak = []
            for student in self.students:
                student.eval()
                weak.append(student(images))
                student.train()
            historical = [reviewer(images) for reviewer in self.reviewers]
        strong = keypoint_mix(images, weak[0]["coordinates"])
        outputs = [student(strong) for student in self.students]
        result = outputs[0]
        result["peer_heatmaps"] = outputs[1]["heatmaps"]
        result["peer_auxiliary"] = outputs[1]["auxiliary_heatmaps"]
        result["teacher_heatmaps"] = torch.stack([o["heatmaps"] for o in weak])
        result["reviewer_heatmaps"] = torch.stack(
            [o["heatmaps"] for o in historical]
        )
        return result
