"""Task-aligned dual-head detection and keypoint losses for self YOLO."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..interfaces import KeypointOutput, PointTargets
from .base import KeypointCriterion
from .instances import box_corners, generalized_iou
from .rle import ResidualFlow


def pairwise_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute box IoU for task-aligned candidate ranking.

    Args:
        a: Nx4 corner boxes.
        b: Mx4 corner boxes.

    Returns:
        NxM IoU matrix in [0, 1].
    """
    lower = torch.maximum(a[:, None, :2], b[None, :, :2])
    upper = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    union = area_a[:, None] + area_b[None] - intersection
    return intersection / union.clamp_min(1e-8)


def task_aligned_assignment(
    output: KeypointOutput,
    target_boxes: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select TAL candidates with a small-target geometric surrogate.

    Args:
        output: Single-image dense boxes, scores, and shared anchor metadata.
        target_boxes: Mx4 ground-truth center/size boxes.
        topk: Candidate count per target before resolving anchor conflicts.

    Returns:
        Positive anchor indices and their matched target indices.
    """
    boxes, anchors = output["boxes"].detach(), output["anchors"]
    if len(target_boxes) == 0:
        empty = torch.empty(0, dtype=torch.long, device=boxes.device)
        return empty, empty
    overlap = pairwise_iou(box_corners(boxes), box_corners(target_boxes))
    smallest = output["anchor_strides"].amin(0)
    reference = smallest * 2
    surrogate_size = torch.where(
        target_boxes[:, 2:] < smallest, reference, target_boxes[:, 2:]
    )
    inside = (
        (anchors[:, None] - target_boxes[None, :, :2]).abs()
        <= surrogate_size[None] / 2
    ).all(-1)
    # Guarantee a geometric candidate even with unusual feature reductions.
    nearest = torch.cdist(anchors, target_boxes[:, :2]).argmin(0)
    inside[nearest, torch.arange(len(target_boxes), device=boxes.device)] = (
        True
    )
    alignment = output["object_logits"].detach().sigmoid()[
        :, None
    ].sqrt() * overlap.pow(6)
    # Tiny positive tie-breaker keeps valid candidates selectable at init.
    ranked = (alignment + 1e-12).masked_fill(~inside, -1)
    indices = ranked.topk(min(topk, len(boxes)), dim=0).indices
    selected = torch.zeros_like(inside)
    selected.scatter_(0, indices, True)
    selected &= inside
    eligible = selected.any(-1)
    rows = eligible.nonzero().flatten()
    matched = overlap.masked_fill(~selected, -1).argmax(-1)[rows]
    return rows, matched


class YoloPoseLoss(KeypointCriterion):
    """Combine dual TAL supervision, box regression, OKS-like risk, and RLE."""

    def __init__(self) -> None:
        """Create the shared train-time residual density and progress state."""
        super().__init__()
        self.flow = ResidualFlow()
        self.progress = 0.0

    def set_progress(self, progress: float) -> None:
        """Shift supervision from one-to-many toward the inference head.

        Args:
            progress: Fraction of the configured training schedule completed.
        """
        self.progress = min(1.0, max(0.0, progress))

    def branch_loss(
        self,
        output: KeypointOutput,
        batch: PointTargets,
        topk: int,
    ) -> dict[str, torch.Tensor]:
        """Evaluate one dense branch using only its own TAL assignment.

        Args:
            output: One dense branch's predictions.
            batch: Padded object and point targets.
            topk: TAL positives per target.

        Returns:
            Named scalar losses and their weighted total.
        """
        zero = output["coordinates"].sum() * 0
        losses = {name: zero for name in ("box", "point", "rle", "visibility")}
        targets = torch.zeros_like(output["object_logits"])
        positive_count = 0
        for i in range(len(targets)):
            valid = batch["instance_valid"][i]
            target_boxes = batch["boxes"][i][valid]
            single = {
                "boxes": output["boxes"][i],
                "object_logits": output["object_logits"][i],
                "anchors": output["anchors"],
                "anchor_strides": output["anchor_strides"],
            }
            rows, columns = task_aligned_assignment(single, target_boxes, topk)
            if not len(rows):
                continue
            positive_count += len(rows)
            overlap = generalized_iou(
                box_corners(output["boxes"][i, rows]),
                box_corners(target_boxes[columns]),
            ).diagonal()
            targets[i, rows] = overlap.detach().clamp(0.05, 1)
            losses["box"] = losses["box"] + (1 - overlap).sum()
            known = batch["known"][i][valid][columns]
            eligible = known & batch["inside"][i][valid][columns]
            coordinate = torch.where(
                known[..., None], batch["coordinates"][i][valid][columns], 0
            )
            delta = output["coordinates"][i, rows] - coordinate
            tolerance = batch["tolerance"][i][valid][columns].clamp_min(1e-6)
            risk = 1 - (-0.5 * (delta / tolerance).square().sum(-1)).exp()
            count = eligible.sum(-1).clamp_min(1)
            losses["point"] = (
                losses["point"]
                + (torch.where(eligible, risk, 0).sum(-1) / count).sum()
            )
            scales = output["scales"][i, rows].clamp_min(1e-4)
            residual = delta / scales
            likelihood = (
                scales.log().sum(-1)
                - self.flow.log_prob(residual)
                + residual.abs().sum(-1)
            )
            losses["rle"] = (
                losses["rle"]
                + (torch.where(eligible, likelihood, 0).sum(-1) / count).sum()
            )
            visibility = F.binary_cross_entropy_with_logits(
                output["visibility_logits"][i, rows],
                batch["visible"][i][valid][columns].float(),
                reduction="none",
            )
            losses["visibility"] = (
                losses["visibility"]
                + (
                    torch.where(known, visibility, 0).sum(-1)
                    / known.sum(-1).clamp_min(1)
                ).sum()
            )
        losses = {
            name: value / max(positive_count, 1)
            for name, value in losses.items()
        }
        losses["object"] = F.binary_cross_entropy_with_logits(
            output["object_logits"], targets, reduction="sum"
        ) / max(positive_count, 1)
        losses["total"] = (
            7.5 * losses["box"]
            + 24 * losses["point"]
            + losses["rle"]
            + losses["visibility"]
            + 0.5 * losses["object"]
        )
        return losses

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Combine top-10 and top-1 losses using progressive branch weights.

        Args:
            output: One-to-one output plus one-to-many training tensors.
            batch: Whole-image padded labels.

        Returns:
            Per-branch components and a differentiable total.
        """
        many = self.branch_loss(output["one_to_many"], batch, 10)
        one = self.branch_loss(output, batch, 1)
        weight_many = 1 - 0.9 * self.progress
        weight_one = 0.1 + 0.9 * self.progress
        result = {
            f"many_{name}": value
            for name, value in many.items()
            if name != "total"
        }
        result.update(
            {
                f"one_{name}": value
                for name, value in one.items()
                if name != "total"
            }
        )
        result["total"] = (
            weight_many * many["total"] + weight_one * one["total"]
        )
        return result
