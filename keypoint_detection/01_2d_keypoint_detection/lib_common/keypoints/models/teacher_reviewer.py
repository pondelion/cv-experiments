"""Paper implementation of Teacher-Reviewer-Student (arXiv:2501.09565).

No matching public implementation was located. Settings the paper leaves
open are listed in the exp01004 README (P14a/P14b).
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from ..interfaces import KeypointOutput
from .base import KeypointModel
from .simple_baseline import SimpleBaselineModel


class MultiLevelModel(SimpleBaselineModel):
    """Predict heatmaps independently from the last two backbone stages."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 256,
    ) -> None:
        """Add the paper's penultimate-stage upsampling supervision.

        Args:
            backbone: Common timm feature extractor.
            channels: Feature widths ordered fine to coarse.
            num_keypoints: Dataset-specific point count.
            width: SimpleBaseline deconvolution width.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        # Stride16 needs two 2x stages, while stride32 uses three.
        # The paper specifies multi-level upsampling but no exact auxiliary
        # layer definition: mirror its stated SimpleBaseline head.
        layers = []
        incoming = channels[-2]
        for _ in range(2):
            layers.extend(
                [
                    nn.ConvTranspose2d(incoming, width, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                ]
            )
            incoming = width
        layers.append(nn.Conv2d(width, num_keypoints, 1))
        self.auxiliary = nn.Sequential(*layers)
        for module in self.auxiliary.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(module.weight, std=0.001)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Estimate both levels from their own source features.

        Args:
            images: Normalized Bx3xHxW images.
            masks: Unused optional masks.

        Returns:
            Main predictions and penultimate-stage auxiliary heatmaps.
        """
        features = self.backbone(images)
        maps = self.head(self.decoder(features[-1]))
        result = self.decode_maps(maps, images.shape[-2:])
        result["auxiliary_heatmaps"] = self.auxiliary(features[-2])
        return result


def keypoint_mix(
    images: torch.Tensor,
    points: torch.Tensor,
    count: int = 5,
    patch_size: int = 16,
) -> torch.Tensor:
    """Average patches around randomly selected points within each image.

    Args:
        images: Bx3xHxW images in a common coordinate system.
        points: Detached BxKx2 normalized teacher predictions.
        count: Number of selected points; five in the paper's best ablation.
        patch_size: Square patch width, unspecified in the paper.

    Returns:
        Hard views with the mean patch pasted at every selected position.
    """
    result = images.clone()
    height, width = images.shape[-2:]
    size = min(patch_size, height, width)
    for i, image in enumerate(images):
        selected = torch.randperm(points.shape[1], device=points.device)[
            : min(count, points.shape[1])
        ]
        positions = points[i, selected].clamp(0, 1).detach().tolist()
        corners = [
            (
                min(width - size, max(0, int(x * width) - size // 2)),
                min(height - size, max(0, int(y * height) - size // 2)),
            )
            for x, y in positions
        ]
        patches = torch.stack(
            [image[:, y : y + size, x : x + size] for x, y in corners]
        )
        blended = patches.mean(0)
        for x, y in corners:
            result[i, :, y : y + size, x : x + size] = blended
    return result


class TeacherReviewerModel(KeypointModel):
    """Implement both teacher/student directions and supervised reviewers."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 256,
        decay: float = 0.99,
    ) -> None:
        """Build independent networks and EMA-initialized reviewers.

        Args:
            backbone: First model's ImageNet feature extractor.
            channels: Common feature widths.
            num_keypoints: Dataset-specific label count.
            width: Both-level decoder width.
            decay: Reviewer EMA momentum, unspecified in the paper.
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
        # Algorithm1 and Eq9 optimize reviewers on labeled data as well;
        # Eq7 then applies EMA. They are not frozen pure EMA teachers.
        self.reviewers = copy.deepcopy(self.students)
        self.decay = decay

    @torch.no_grad()
    def update_state(self) -> None:
        """Apply Eq7 after the joint Algorithm1 gradient update."""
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
        """Evaluate both role directions before the joint loss/EMA update.

        Args:
            images: Shared easy geometry, also retained by hard patch mixing.
            masks: Unused optional masks.

        Returns:
            G predictions plus supervised and strong-view training branches.
        """
        if not self.training:
            return self.students[0](images)
        # Weak predictions have gradients for supervised Eq9. Consistency
        # targets detach them in the criterion, so teacher roles cannot learn
        # from their own pseudo labels.
        weak = [student(images) for student in self.students]
        history = [reviewer(images) for reviewer in self.reviewers]
        strong = [
            self.students[i](keypoint_mix(images, weak[1 - i]["coordinates"]))
            for i in range(2)
        ]
        result = dict(weak[0])
        result["peer_heatmaps"] = weak[1]["heatmaps"]
        result["peer_auxiliary"] = weak[1]["auxiliary_heatmaps"]
        result["teacher_heatmaps"] = torch.stack(
            [o["heatmaps"].detach() for o in weak]
        )
        result["reviewer_heatmaps"] = torch.stack(
            [o["heatmaps"].detach() for o in history]
        )
        result["reference_outputs"] = {
            "supervised": [*weak, *history],
            "strong": strong,
        }
        return result
