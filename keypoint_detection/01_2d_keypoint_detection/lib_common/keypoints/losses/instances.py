"""Permutation-invariant object and point-box set supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion


def box_corners(boxes: torch.Tensor) -> torch.Tensor:
    """Convert center/size boxes to corner coordinates.

    Args:
        boxes: Any leading dimensions followed by cx, cy, width, height.

    Returns:
        Matching x0, y0, x1, y1 boxes.
    """
    return torch.cat(
        (
            boxes[..., :2] - boxes[..., 2:] / 2,
            boxes[..., :2] + boxes[..., 2:] / 2,
        ),
        -1,
    )


def generalized_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute all pairwise generalized box overlaps.

    Args:
        a: Nx4 corner boxes.
        b: Mx4 corner boxes.

    Returns:
        NxM generalized IoU matrix.
    """
    intersection = (
        (
            torch.minimum(a[:, None, 2:], b[None, :, 2:])
            - torch.maximum(a[:, None, :2], b[None, :, :2])
        )
        .clamp_min(0)
        .prod(-1)
    )
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    union = area_a[:, None] + area_b[None] - intersection
    cover = (
        (
            torch.maximum(a[:, None, 2:], b[None, :, 2:])
            - torch.minimum(a[:, None, :2], b[None, :, :2])
        )
        .clamp_min(0)
        .prod(-1)
    )
    return intersection / union.clamp_min(1e-8) - (
        cover - union
    ) / cover.clamp_min(1e-8)


class InstanceSetLoss(KeypointCriterion):
    """Match objects with Hungarian assignment and supervise matched points."""

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Evaluate objectness, boxes, point locations, and point boxes.

        Args:
            output: Query-based predictions.
            batch: Padded instance targets with an instance-validity mask.

        Returns:
            Named matching losses and their differentiable weighted sum.

        Raises:
            ValueError: More ground-truth objects exist than output queries.
        """
        from scipy.optimize import linear_sum_assignment

        zero = output["coordinates"].sum() * 0
        losses = {
            name: zero
            for name in (
                "box",
                "giou",
                "point",
                "risk",
                "point_box",
                "visibility",
            )
        }
        object_target = torch.zeros_like(output["object_logits"])
        matched = 0
        for i in range(len(object_target)):
            valid_instances = batch["instance_valid"][i]
            target_boxes = batch["boxes"][i][valid_instances]
            target_points = batch["coordinates"][i][valid_instances]
            known = batch["known"][i][valid_instances]
            inside = batch["inside"][i][valid_instances]
            eligible = known & inside
            target_points = torch.where(known[..., None], target_points, 0)
            if len(target_boxes) == 0:
                continue
            if len(target_boxes) > object_target.shape[1]:
                raise ValueError("Increase num_queries to cover all objects")
            prediction = output["coordinates"][i]
            error = (prediction[:, None] - target_points[None]).abs().sum(-1)
            point_cost = (error * eligible[None]).sum(-1) / eligible.sum(
                -1
            ).clamp_min(1)[None]
            overlaps = generalized_iou(
                box_corners(output["boxes"][i]), box_corners(target_boxes)
            )
            cost = (
                5 * torch.cdist(output["boxes"][i], target_boxes, p=1)
                - 2 * overlaps
                + 5 * point_cost
                - output["object_logits"][i].sigmoid()[:, None]
            )
            rows, columns = linear_sum_assignment(cost.detach().cpu().numpy())
            rows = torch.as_tensor(rows, device=prediction.device)
            columns = torch.as_tensor(columns, device=prediction.device)
            matched += len(rows)
            object_target[i, rows] = 1
            losses["box"] = losses["box"] + F.l1_loss(
                output["boxes"][i, rows],
                target_boxes[columns],
                reduction="sum",
            )
            losses["giou"] = (
                losses["giou"] + (1 - overlaps[rows, columns]).sum()
            )
            mask = eligible[columns]
            delta = prediction[rows] - target_points[columns]
            count = mask.sum(-1).clamp_min(1)
            losses["point"] = (
                losses["point"]
                + (
                    torch.where(mask, delta.abs().sum(-1), 0).sum(-1) / count
                ).sum()
            )
            tolerance = batch["tolerance"][i][valid_instances][
                columns
            ].clamp_min(1e-6)
            risk = 1 - (-0.5 * (delta / tolerance).square().sum(-1)).exp()
            losses["risk"] = (
                losses["risk"]
                + (torch.where(mask, risk, 0).sum(-1) / count).sum()
            )
            target_size = (
                target_boxes[columns, None, 2:].expand(-1, mask.shape[-1], -1)
                * 0.1
            )
            target_point_box = torch.cat(
                (target_points[columns], target_size), -1
            )
            box_error = (
                (output["point_boxes"][i, rows] - target_point_box)
                .abs()
                .sum(-1)
            )
            losses["point_box"] = (
                losses["point_box"]
                + (torch.where(mask, box_error, 0).sum(-1) / count).sum()
            )
            visibility = batch["visible"][i][valid_instances][columns].float()
            value = F.binary_cross_entropy_with_logits(
                output["visibility_logits"][i, rows],
                visibility,
                reduction="none",
            )
            losses["visibility"] = (
                losses["visibility"]
                + (
                    torch.where(known[columns], value, 0).sum(-1)
                    / known[columns].sum(-1).clamp_min(1)
                ).sum()
            )
        losses = {
            name: value / max(matched, 1) for name, value in losses.items()
        }
        losses["object"] = F.binary_cross_entropy_with_logits(
            output["object_logits"], object_target
        )
        losses["total"] = (
            losses["object"]
            + 5 * losses["box"]
            + 2 * losses["giou"]
            + 5 * losses["point"]
            + losses["risk"]
            + losses["point_box"]
            + losses["visibility"]
        )
        return losses
