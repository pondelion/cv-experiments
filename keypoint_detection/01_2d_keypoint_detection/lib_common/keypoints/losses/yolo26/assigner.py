"""Task-aligned assignment of anchors to people for the YOLO26 pose loss.

For every (person, anchor) pair whose anchor center lies in the person's box,
an alignment score ``score ** alpha * quality ** beta`` is computed, where
``score`` is the predicted person probability and ``quality`` is an
OKS-like keypoint similarity (box complete IoU for people without labeled
points). Each person takes its ``topk`` best anchors; an anchor claimed by
several people goes to the one with the highest quality; optionally each
person then keeps only its ``topk2`` best anchors (one-to-one branch).
The soft target of a positive anchor is its alignment score rescaled so that
each person's best anchor gets that person's best quality.

Candidate anchors are further limited by pyramid level: a person whose
sqrt(box area) is s pixels uses levels with 2 * stride <= s <= 12 * stride
(the finest/coarsest level has no lower/upper limit), falling back to all
levels if that leaves no anchor in the box.

Shapes: B = batch, M = people per image (padded), A = anchors, K = points.
All positions are in pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ...models.yolo26.geometry import center_to_corners, complete_iou, corners_to_center

EPS = 1e-9


@dataclass
class Assignment:
    """Result of :func:`assign`.

    Attributes:
        foreground: (B, A) bool, anchor is positive.
        person: (B, A) index of the assigned person (meaningful where positive).
        boxes: (B, A, 4) assigned person boxes (corner form, pixels).
        scores: (B, A) soft score targets (0 for background).
    """

    foreground: torch.Tensor
    person: torch.Tensor
    boxes: torch.Tensor
    scores: torch.Tensor


def candidate_mask(
    anchors: torch.Tensor,
    anchor_strides: torch.Tensor,
    boxes: torch.Tensor,
    valid: torch.Tensor,
    min_size: float,
) -> torch.Tensor:
    """Anchors strictly inside each person's box, limited by pyramid level.

    Boxes smaller than ``min_size`` on a side are widened to ``min_size``
    around their center for the inside test.

    Args:
        anchors: (A, 2) anchor centers.
        anchor_strides: (A,) stride of each anchor.
        boxes: (B, M, 4) person boxes.
        valid: (B, M) real (not padded) people.
        min_size: Minimum side used for the inside test.

    Returns:
        (B, M, A) bool.
    """
    widened = corners_to_center(boxes)
    sides = widened[..., 2:]
    widened[..., 2:] = torch.where((sides < min_size) & valid[..., None], sides.new_tensor(min_size), sides)
    widened = center_to_corners(widened)[:, :, None]  # (B, M, 1, 4)
    inside = ((anchors - widened[..., :2]) > EPS).all(-1) & ((widened[..., 2:] - anchors) > EPS).all(-1)  # (B, M, A)
    size = (boxes[..., 2:] - boxes[..., :2]).prod(-1, keepdim=True).clamp(min=0).sqrt()  # (B, M, 1)
    level_ok = ((size >= 2 * anchor_strides) | (anchor_strides == anchor_strides.min())) & (
        (size <= 12 * anchor_strides) | (anchor_strides == anchor_strides.max())
    )
    limited = inside & level_ok
    return torch.where(limited.any(-1, keepdim=True), limited, inside)


def pair_quality(
    pred_boxes: torch.Tensor,
    pred_points: torch.Tensor,
    boxes: torch.Tensor,
    points: torch.Tensor,
    known: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """Keypoint similarity of paired predictions and people (box CIoU if no point is labeled).

    Similarity per point is exp(-d^2 / (2 * (2 sigma)^2 * 0.53 * box area)),
    averaged over labeled points.

    Args:
        pred_boxes: (N, 4) predicted boxes.
        pred_points: (N, K, 2) predicted points.
        boxes: (N, 4) person boxes.
        points: (N, K, 2) labeled points.
        known: (N, K) labeled-point mask.
        sigmas: (K,) per-point tolerance.

    Returns:
        (N,) quality in [0, 1].
    """
    iou = complete_iou(boxes, pred_boxes).clamp(0)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(-1, keepdim=True) * 0.53
    distance = (pred_points - points).square().sum(-1)
    similarity = (-distance / ((2 * sigmas).square() * (area + EPS) * 2)).exp() * known
    oks = similarity.sum(-1) / known.sum(-1).clamp(min=1)
    return torch.where(known.any(-1), oks, iou)


@torch.no_grad()
def assign(
    pred_scores: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_points: torch.Tensor,
    anchors: torch.Tensor,
    anchor_strides: torch.Tensor,
    boxes: torch.Tensor,
    points: torch.Tensor,
    known: torch.Tensor,
    valid: torch.Tensor,
    sigmas: torch.Tensor,
    topk: int,
    topk2: int | None = None,
    alpha: float = 0.5,
    beta: float = 6.0,
) -> Assignment:
    """Assign anchors to people.

    Args:
        pred_scores: (B, A) predicted person probabilities.
        pred_boxes: (B, A, 4) predicted boxes.
        pred_points: (B, A, K, 2) predicted points.
        anchors: (A, 2) anchor centers.
        anchor_strides: (A,) stride of each anchor.
        boxes: (B, M, 4) person boxes.
        points: (B, M, K, 2) labeled points.
        known: (B, M, K) labeled-point mask.
        valid: (B, M) real (not padded) people.
        sigmas: (K,) per-point tolerance.
        topk: Anchors taken per person.
        topk2: Anchors kept per person after resolving conflicts (None = topk).
        alpha: Exponent of the predicted score.
        beta: Exponent of the quality.

    Returns:
        The assignment.
    """
    batch, num_anchors = pred_scores.shape
    num_people = boxes.shape[1]
    if num_people == 0:
        zeros = pred_scores.new_zeros(batch, num_anchors)
        return Assignment(zeros.bool(), zeros.long(), pred_boxes.new_zeros(batch, num_anchors, 4), zeros)

    # Alignment and quality of every eligible (person, anchor) pair; zero elsewhere.
    # The minimum box side for the inside test is the second pyramid stride (16 px).
    eligible = candidate_mask(anchors, anchor_strides, boxes, valid, min_size=16.0) & valid[..., None]  # (B, M, A)
    image, person, anchor = eligible.nonzero(as_tuple=True)
    pair = pair_quality(
        pred_boxes[image, anchor], pred_points[image, anchor].float(),
        boxes[image, person], points[image, person], known[image, person], sigmas,
    )
    quality = torch.zeros(eligible.shape, dtype=pair.dtype, device=pair.device)
    quality[image, person, anchor] = pair
    alignment = torch.zeros_like(quality)
    alignment[image, person, anchor] = pred_scores[image, anchor].pow(alpha) * pair.pow(beta)

    # Top-k anchors per person (may include zero-alignment anchors in the box).
    chosen = torch.zeros_like(eligible).scatter_(-1, alignment.topk(topk, dim=-1).indices, True)
    positive = chosen & eligible

    # An anchor claimed by several people goes to the person with the highest quality.
    best_person = torch.zeros_like(eligible).scatter_(1, quality.argmax(1, keepdim=True), True)
    positive = torch.where(positive.sum(1, keepdim=True) > 1, best_person, positive)
    if topk2 is not None and topk2 != topk:
        kept = (alignment * positive).topk(topk2, dim=-1).indices
        positive &= torch.zeros_like(positive).scatter_(-1, kept, True)

    foreground, assigned = positive.max(1)  # (B, A)
    assigned_boxes = boxes.gather(1, assigned[..., None].expand(-1, -1, 4))

    # Soft targets: alignment rescaled so each person's best anchor gets its best quality.
    alignment, quality = alignment * positive, quality * positive
    scale = quality.amax(-1, keepdim=True) / (alignment.amax(-1, keepdim=True) + EPS)
    targets = (alignment * scale).amax(1) * foreground
    return Assignment(foreground, assigned, assigned_boxes, targets)
