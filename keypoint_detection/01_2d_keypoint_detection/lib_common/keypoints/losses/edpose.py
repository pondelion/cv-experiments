"""ED-Pose loss: one-to-one Hungarian matching per stage, then focal, box, and keypoint terms.

Every decoder layer, the encoder proposals (``_interm``), and the denoising
queries are supervised:

- Matching cost per (prediction, person): focal score cost (2) + box L1 (5) +
  box GIoU (2) while a stage has no keypoints; once keypoints exist the box
  costs are replaced by keypoint L1 (10) + 1 - OKS (4).
- Terms (weights): focal score loss (2), box L1 (5), box GIoU (2), keypoint L1
  on labeled points (10), 1 - OKS (4); denoising: focal (0.3), box L1 (2.5),
  GIoU (1). Layers before the keypoint expansion and the encoder proposals
  have no keypoint terms; the encoder proposals have no denoising terms.
  Sums are divided by the number of people in the batch (at least 1);
  denoising sums by the number of denoising queries.

Shapes: B = batch, Q = predictions, n = matched pairs, K = keypoints.
"""

from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torch.utils._pytree import tree_map

from ..interfaces import KeypointOutput, PointTargets
from ..models.edpose.layers import center_to_corners, generalized_iou
from ..models.edpose.model import instance_targets
from .base import KeypointCriterion

ALPHA = 0.25
MATCH_COSTS = {"class": 2.0, "bbox": 5.0, "giou": 2.0, "keypoints": 10.0, "oks": 4.0}
WEIGHTS = {"loss_ce": 2.0, "loss_bbox": 5.0, "loss_giou": 2.0, "loss_keypoints": 10.0, "loss_oks": 4.0}
DN_WEIGHTS = {"dn_loss_ce": 0.3, "dn_loss_bbox": 5.0 * 0.5, "dn_loss_giou": 2.0 * 0.5}


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, normalizer: float) -> torch.Tensor:
    """Sigmoid focal loss (alpha 0.25, gamma 2), mean over queries, summed, divided by ``normalizer``.

    Args:
        logits: (B, Q, 1).
        targets: (B, Q, 1) 0/1 targets.
        normalizer: Divisor.

    Returns:
        Scalar.
    """
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_true = p * targets + (1 - p) * (1 - targets)
    balance = ALPHA * targets + (1 - ALPHA) * (1 - targets)
    return (balance * ce * (1 - p_true) ** 2).mean(1).sum() / normalizer


def keypoint_similarity(
    pred: torch.Tensor, target: torch.Tensor, known: torch.Tensor, area: torch.Tensor, sigmas: torch.Tensor
) -> torch.Tensor:
    """OKS of predicted versus labeled keypoints (pairs broadcast over leading axes).

    Args:
        pred: (..., K, 2) predicted points.
        target: (..., K, 2) labeled points.
        known: (..., K) labeled-point flags.
        area: (...) person areas.
        sigmas: (K,) tolerances.

    Returns:
        (...) mean of exp(-d^2 / (2 * area * (2 sigma)^2)) over labeled points.
    """
    distance = (pred - target).square().sum(-1)
    similarity = torch.exp(-distance / (area[..., None] * (2 * sigmas).square() * 2)) * known
    return similarity.sum(-1) / (known.sum(-1) + 1e-6)


@torch.no_grad()
def match(stage: dict, targets: list[dict], sigmas: torch.Tensor) -> tuple[list, dict]:
    """Hungarian matching of one stage's predictions to the people of each image.

    Args:
        stage: ``pred_logits`` (B, Q, 1), ``pred_boxes`` (B, Q, 4), ``pred_keypoints`` (B, Q, 3 K).
        targets: Per-image targets.
        sigmas: (K,) OKS tolerances.

    Returns:
        Per image (prediction indices, person indices), and the mean of each cost.
    """
    batch, queries = stage["pred_logits"].shape[:2]
    p = stage["pred_logits"].flatten(0, 1).sigmoid()[:, 0]  # (B Q,)
    boxes, points = stage["pred_boxes"].flatten(0, 1), stage["pred_keypoints"].flatten(0, 1)
    target_boxes = torch.cat([t["boxes"] for t in targets])
    target_points = torch.cat([t["keypoints"] for t in targets])
    area = torch.cat([t["area"] for t in targets])
    k = len(sigmas)
    positive = ALPHA * (1 - p) ** 2 * -(p + 1e-8).log()
    negative = (1 - ALPHA) * p**2 * -(1 - p + 1e-8).log()
    costs = {"class": (positive - negative)[:, None].expand(-1, len(target_boxes))}
    if points[:, : 2 * k].sum() > 0:  # stages with keypoints: keypoint costs replace box costs
        known = target_points[:, 2 * k :]
        costs["keypoints"] = ((points[:, None, : 2 * k] - target_points[None, :, : 2 * k]).abs()
                              * known.repeat_interleave(2, dim=1)[None]).sum(-1)
        pair = lambda x: x[..., : 2 * k].reshape(*x.shape[:-1], k, 2)
        oks = keypoint_similarity(pair(points)[:, None], pair(target_points)[None], known[None], area[None], sigmas)
        costs["oks"] = 1 - oks.clamp(min=1e-6)
        costs["bbox"] = costs["giou"] = torch.zeros_like(costs["keypoints"])
    else:
        costs["bbox"] = torch.cdist(boxes, target_boxes, p=1)
        costs["giou"] = -generalized_iou(center_to_corners(boxes), center_to_corners(target_boxes))
        costs["keypoints"] = costs["oks"] = torch.zeros_like(costs["bbox"])
    total = sum(MATCH_COSTS[name] * costs[name] for name in MATCH_COSTS).reshape(batch, queries, -1).cpu()
    pairs = []
    for image, image_costs in enumerate(total.split([len(t["boxes"]) for t in targets], dim=-1)):
        rows, columns = linear_sum_assignment(image_costs[image])
        pairs.append((torch.as_tensor(rows, dtype=torch.int64), torch.as_tensor(columns, dtype=torch.int64)))
    means = {f"set_{name}": costs[name].mean() if len(target_boxes) else costs[name].new_zeros(()).mean()
             for name in ("class", "bbox", "giou", "keypoints")}
    return pairs, means


def box_terms(pred: torch.Tensor, target: torch.Tensor, normalizer: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed L1 and 1 - GIoU of paired boxes, divided by ``normalizer``.

    Args:
        pred: (n, 4) predicted boxes.
        target: (n, 4) paired boxes.
        normalizer: Divisor.

    Returns:
        L1 term and GIoU term.
    """
    giou = generalized_iou(center_to_corners(pred), center_to_corners(target)).diagonal()
    return (pred - target).abs().sum() / normalizer, (1 - giou).sum() / normalizer


def stage_losses(
    stage: dict, targets: list[dict], pairs: list, normalizer: float, sigmas: torch.Tensor, keypoints: bool
) -> dict[str, torch.Tensor]:
    """Score, box, and (optionally) keypoint terms of one matched stage.

    Args:
        stage: Stage predictions.
        targets: Per-image targets.
        pairs: Matching from :func:`match`.
        normalizer: Number of people in the batch (at least 1).
        sigmas: (K,) OKS tolerances.
        keypoints: Include the keypoint L1 and OKS terms.

    Returns:
        Named unweighted terms.
    """
    logits = stage["pred_logits"]
    image = torch.cat([torch.full_like(rows, i) for i, (rows, _) in enumerate(pairs)])
    query = torch.cat([rows for rows, _ in pairs])
    matched = lambda key: torch.cat([t[key][columns] for t, (_, columns) in zip(targets, pairs)])
    score_targets = torch.zeros_like(logits)
    score_targets[image, query] = 1.0
    terms = {"loss_ce": focal_loss(logits, score_targets, normalizer) * logits.shape[1]}
    terms["loss_bbox"], terms["loss_giou"] = box_terms(stage["pred_boxes"][image, query], matched("boxes"), normalizer)
    if keypoints:
        pred = stage["pred_keypoints"][image, query]
        if len(pred) == 0:
            zero = pred.sum() * 0
            return {**terms, "loss_keypoints": zero, "loss_oks": zero}
        target, area = matched("keypoints"), matched("area")
        k = len(sigmas)
        known = target[:, 2 * k :]
        pair = lambda x: x[:, : 2 * k].reshape(-1, k, 2)
        oks = keypoint_similarity(pair(pred), pair(target), known, area, sigmas).clamp(min=1e-6)
        terms["loss_keypoints"] = ((pred[:, : 2 * k] - target[:, : 2 * k]).abs()
                                   * known.repeat_interleave(2, dim=1)).sum() / normalizer
        terms["loss_oks"] = (1 - oks).sum() / normalizer
    return terms


def denoising_losses(stage: dict) -> dict[str, torch.Tensor]:
    """Terms of the denoising predictions against their clean boxes and labels.

    Args:
        stage: Stage with ``dn_*`` entries and ``num_tgt``.

    Returns:
        Named unweighted terms.
    """
    logits, count = stage["dn_class_pred"], stage["num_tgt"]
    # Label 1 (no person, used for images without people) becomes an all-zero target.
    targets = F.one_hot(stage["dn_class_input"], logits.shape[-1] + 1)[..., :-1].to(logits.dtype)
    l1, giou = box_terms(stage["dn_bbox_pred"].flatten(0, 1), stage["dn_bbox_input"].flatten(0, 1), count)
    return {"dn_loss_ce": focal_loss(logits, targets, count) * logits.shape[1], "dn_loss_bbox": l1, "dn_loss_giou": giou}


class EDPoseLoss(KeypointCriterion):
    """Loss of :class:`~keypoints.models.edpose.model.EDPoseKeypointModel`."""

    def __init__(self, input_size: tuple[int, int], sigmas: tuple[float, ...] | None = None):
        """Store settings.

        Args:
            input_size: Network input (height, width).
            sigmas: Per-keypoint OKS tolerances (default 0.05 each).
        """
        super().__init__()
        self.input_size = input_size
        self.sigmas = sigmas

    def forward(self, output: KeypointOutput, batch: PointTargets) -> dict[str, torch.Tensor]:
        """Match and score every stage.

        Args:
            output: Model output with ``reference_outputs``.
            batch: Common targets.

        Returns:
            All named terms (suffix ``_i`` for layer i, ``_interm`` for the
            encoder proposals), matching-cost means (``set_*``), ``point``
            (final keypoint L1), and the weighted ``total``.
        """
        raw = tree_map(lambda x: x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x,
                       output["reference_outputs"])
        raw["pred_logits"] = output["object_logits"][..., None].float()
        targets = instance_targets(batch, self.input_size)
        k = output["coordinates"].shape[-2]
        sigmas = torch.tensor(self.sigmas or (0.05,) * k, dtype=torch.float32, device=raw["pred_logits"].device)
        normalizer = max(float(sum(len(t["boxes"]) for t in targets)), 1.0)
        box_layers = 2  # layers without keypoints (aux stages 0 and 1)
        stages = [(raw, "", True)]
        stages += [(stage, f"_{i}", i >= box_layers) for i, stage in enumerate(raw["aux_outputs"])]
        stages.append((raw["interm_outputs"], "_interm", False))
        losses, weights = {}, {}
        zero = raw["pred_logits"].new_zeros(())
        for stage, suffix, keypoints in stages:
            pairs, costs = match(stage, targets, sigmas)
            terms = stage_losses(stage, targets, pairs, normalizer, sigmas, keypoints)
            if suffix != "_interm":  # denoising terms on every decoder layer (zero at inference)
                terms.update(denoising_losses(stage) if "num_tgt" in stage else dict.fromkeys(DN_WEIGHTS, zero))
            if suffix == "":
                # Top-1 class error of matched predictions (one class: 0, or 100 without any person).
                terms["class_error"] = zero + (0.0 if len(torch.cat([r for r, _ in pairs])) else 100.0)
            losses.update({name + suffix: value for name, value in terms.items()})
            losses.update({name + suffix: value for name, value in costs.items()})
            weights.update({name + suffix: w for name, w in {**WEIGHTS, **DN_WEIGHTS}.items()})
        total = sum(value * weights[name] for name, value in losses.items() if name in weights)
        return {**losses, "point": losses["loss_keypoints"], "total": total}
