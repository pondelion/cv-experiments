"""YOLO26 pose loss: task-aligned assignment + box, score, point, and likelihood terms.

Each head branch is assigned and scored separately (see :mod:`.yolo26.assigner`):

- one-to-many branch: 10 anchors per person; one-to-one branch: 7 candidates,
  then 1 anchor per person.
- Terms (weights): box complete IoU (7.5), score BCE against the soft
  assignment targets (0.5), L1 on side distances normalized by image size
  (1.5), OKS-style point loss (12), point visibility BCE (1), residual
  log-likelihood of point errors under the shared flow (1).
- Each branch's terms are multiplied by the batch size and the branches are
  mixed as ``w * dense + (1 - w) * unique`` with ``w`` decaying linearly from
  0.8 to 0.1 over training.

Box and point terms are computed in cell units of each anchor's level.

Shapes: B = batch, M = people per image (padded), A = anchors, K = points,
n = positive anchors, m = labeled points of positive anchors.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ..interfaces import KeypointOutput, PointTargets
from ..models.yolo26.geometry import boxes_to_distances, center_to_corners, complete_iou, distances_to_boxes
from .base import KeypointCriterion
from .yolo26.assigner import assign

WEIGHTS = {"box": 7.5, "cls": 0.5, "l1": 1.5, "pose": 12.0, "kobj": 1.0, "rle": 1.0}
TERMS = ("box", "pose", "kobj", "cls", "l1", "rle")


def pack_people(batch: PointTargets, image_size: tuple[float, float]) -> dict[str, torch.Tensor]:
    """Move each image's valid people to the front and convert to pixels.

    Args:
        batch: Common targets with (B, M, ...) instance tensors.
        image_size: (height, width) in pixels.

    Returns:
        boxes (B, M', 4) corners, points (B, M', K, 2) pixel positions,
        known (B, M', K) usable labels, valid (B, M'), with M' the largest
        number of valid people in an image.
    """
    height, width = image_size
    keep = batch["instance_valid"]
    order = torch.argsort((~keep).to(torch.uint8), dim=1, stable=True)
    count = int(keep.sum(1).max()) if keep.numel() else 0
    order = order[:, :count]
    take = lambda x: x.gather(1, order.reshape(*order.shape, *[1] * (x.ndim - 2)).expand(-1, -1, *x.shape[2:]))
    present = take(keep)
    known = take(batch["known"] & batch["inside"]) & present[..., None]
    size = batch["coordinates"].new_tensor([width, height])
    # Labels use the pixel-center convention; the head predicts pixel indices.
    points = torch.where(known[..., None], take(batch["coordinates"]) * size - 0.5, 0.0)
    boxes = center_to_corners(take(batch["boxes"]) * size.repeat(2)) * present[..., None]
    return {"boxes": boxes, "points": points, "known": known, "valid": boxes.sum(-1) > 0}


class YoloPoseLoss(KeypointCriterion):
    """Loss of :class:`~keypoints.models.yolo.YoloKeypointModel`."""

    def __init__(
        self,
        input_size: tuple[int, int] = (256, 256),
        sigmas: tuple[float, ...] | None = None,
        rle_weights: tuple[float, ...] | None = None,
    ):
        """Store the per-point constants.

        Args:
            input_size: Network input (height, width); kept for the common interface.
            sigmas: Per-point OKS tolerances (default 1 / K each).
            rle_weights: Per-point weights of the likelihood term (default 1).
        """
        super().__init__()
        self.input_size = input_size
        self.sigmas = sigmas
        self.rle_weights = rle_weights
        self.progress = 0.0

    def set_progress(self, progress: float) -> None:
        """Receive the training progress used for the branch mixing weight.

        Args:
            progress: epoch / (epochs - 1).
        """
        self.progress = progress

    def forward(self, output: KeypointOutput, batch: PointTargets) -> dict[str, torch.Tensor]:
        """Compute both branch losses and mix them.

        Args:
            output: Training output with ``reference_outputs`` from the model.
            batch: Common targets.

        Returns:
            Weighted terms of the one-to-one branch (``*_loss``), ``one_point``
            (its point term), and the differentiable ``total``.
        """
        head = output["reference_outputs"]
        people = pack_people(batch, head["image_size"])
        k = people["known"].shape[-1]
        device = people["points"].device
        sigmas = torch.tensor(self.sigmas or (1 / k,) * k, device=device, dtype=torch.float32)
        rle_weights = torch.tensor(self.rle_weights or (1.0,) * k, device=device, dtype=torch.float32)
        dense_weight = max(1 - self.progress, 0) * 0.7 + 0.1
        dense = self.branch_loss(head["one_to_many"], head, people, sigmas, rle_weights, topk=10)
        unique = self.branch_loss(head["one_to_one"], head, people, sigmas, rle_weights, topk=7, topk2=1)
        batch_size = people["points"].shape[0]
        total = (dense * dense_weight + unique * max(1 - dense_weight, 0)) * batch_size
        components = {f"{name}_loss": value for name, value in zip(TERMS, unique.detach())}
        return {**components, "one_point": components["pose_loss"], "total": total.sum()}

    @staticmethod
    def branch_loss(
        raw: dict[str, torch.Tensor],
        head: dict,
        people: dict[str, torch.Tensor],
        sigmas: torch.Tensor,
        rle_weights: torch.Tensor,
        topk: int,
        topk2: int | None = None,
    ) -> torch.Tensor:
        """Weighted terms of one branch, in the order of ``TERMS``.

        Args:
            raw: Raw branch outputs (see :class:`~keypoints.models.yolo26.head.PoseBranch`).
            head: Head output with anchors, strides, image size, and the flow.
            people: Output of :func:`pack_people`.
            sigmas: (K,) OKS tolerances.
            rle_weights: (K,) likelihood weights.
            topk: Anchors per person for the assignment.
            topk2: Anchors kept per person after conflicts (None = topk).

        Returns:
            (6,) weighted terms.
        """
        distances, logits = raw["boxes"].float(), raw["scores"].float()  # (B, A, 4), (B, A)
        point_logits, scale_logits = raw["points"].float(), raw["scales"].float()  # (B, A, K, 3), (B, A, K, 2)
        anchors, strides = head["points"], head["anchor_strides"]  # (A, 2), (A, 1) cell units / pixels
        height, width = head["image_size"]
        boxes = distances_to_boxes(distances, anchors)  # (B, A, 4) cells
        xy = point_logits[..., :2] + anchors[:, None]  # (B, A, K, 2) cells
        match = assign(
            logits.detach().sigmoid(), boxes.detach() * strides, xy.detach() * strides[:, None],
            anchors * strides, strides[:, 0], people["boxes"], people["points"], people["known"],
            people["valid"], sigmas, topk, topk2,
        )
        fg = match.foreground
        normalizer = match.scores.sum().clamp(min=1)
        weight = match.scores[fg]  # (n,)
        target_boxes = match.boxes / strides  # (B, A, 4) cells
        terms = dict.fromkeys(TERMS, 0.0)
        terms["cls"] = F.binary_cross_entropy_with_logits(logits, match.scores, reduction="none").sum() / normalizer
        terms["box"] = ((1 - complete_iou(boxes[fg], target_boxes[fg])) * weight).sum() / normalizer
        # Side distances in pixels, divided by image width (left/right) or height (top/bottom).
        scale = distances.new_tensor([width, height, width, height])
        target_distances = boxes_to_distances(target_boxes, anchors) * strides / scale
        l1 = (distances * strides / scale - target_distances).abs()[fg].mean(-1)
        terms["l1"] = (l1 * weight).sum() / normalizer

        flow = head["flow"]
        no_flow = sum(p[..., :0].sum() for p in flow.parameters())  # zero that keeps the flow in the graph
        if fg.any():
            image, anchor = fg.nonzero(as_tuple=True)
            person = match.person[fg]
            cell = strides[anchor]  # (n, 1)
            target_xy = people["points"][image, person] / cell[:, None]  # (n, K, 2) cells
            known = people["known"][image, person]  # (n, K)
            area = (target_boxes[fg][:, 2:] - target_boxes[fg][:, :2]).prod(-1, keepdim=True)  # (n, 1)
            # OKS-style term, rescaled so each person counts as if all points were labeled.
            distance = (xy[fg] - target_xy).square().sum(-1)  # (n, K)
            dissimilarity = 1 - torch.exp(-distance / ((2 * sigmas).square() * (area + 1e-9) * 2))
            per_person = known.shape[1] / (known.sum(1, keepdim=True) + 1e-9)
            terms["pose"] = (dissimilarity * known * per_person).mean()
            terms["kobj"] = F.binary_cross_entropy_with_logits(point_logits[fg][..., 2], known.float())
            terms["rle"] = YoloPoseLoss.likelihood_loss(
                xy[fg][known], target_xy[known], scale_logits[fg][known],
                rle_weights.expand_as(known)[known], flow, no_flow,
            ).clamp(min=0)
        else:
            terms["pose"] = point_logits[..., :0].sum()
            terms["rle"] = point_logits[..., :0].sum() + no_flow
        return torch.stack([torch.as_tensor(terms[name], device=logits.device) * WEIGHTS[name] for name in TERMS])

    @staticmethod
    def likelihood_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        scale_logits: torch.Tensor,
        weights: torch.Tensor,
        flow: torch.nn.Module,
        zero: torch.Tensor,
    ) -> torch.Tensor:
        """Residual log-likelihood of point errors (Laplace prior + learned flow correction).

        With per-axis scale s = sigmoid(logit) and normalized error r = (pred - target) / s,
        each point costs  log s - log q(r) + log(2 s) + |r|,  where q is the flow
        density; the mean over points is returned.

        Args:
            pred: (m, 2) predicted points (cells).
            target: (m, 2) labeled points (cells).
            scale_logits: (m, 2) scale logits.
            weights: (m,) per-point weights.
            flow: Residual flow with ``log_prob``.
            zero: Zero tensor connected to the flow (returned when no point is usable).

        Returns:
            Scalar loss.
        """
        scales = scale_logits.sigmoid().clamp_min(torch.finfo(scale_logits.dtype).tiny)
        residual = (pred - target) / (scales + 1e-9)
        finite = torch.isfinite(residual).all(-1)
        if not finite.any():
            return pred[..., :0].sum() + zero
        residual, scales, weights = residual[finite].clamp(-100, 100), scales[finite], weights[finite]
        cost = scales.log() - flow.log_prob(residual)[:, None] + (2 * scales).log() + residual.abs()
        return (cost * weights[:, None]).sum() / len(cost)
