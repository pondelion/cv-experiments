"""Ground truth from the known homography and the shared assignment loss.

Point matches (sparse matchers), as glue-factory's ``homography_matcher``:
a keypoint pair is a positive when each is the other's nearest neighbour
after projecting with the homography, with the larger of the two transfer
distances below ``positive`` px. A keypoint is unmatched (a negative) when
no keypoint of the other image comes within ``negative`` px of its
projection; the remaining keypoints are ignored by the loss.

Assignment loss (SuperGlue / LightGlue): the negative log-likelihood of an
(M+1) x (N+1) log assignment matrix whose last row / column is "unmatched",
averaged separately over positives and negatives and mixed half / half.

Shapes: B = batch, M / N = keypoints of image 0 / 1.
"""

from __future__ import annotations

import torch

IGNORE = -2
UNMATCHED = -1


def warp_points(points: torch.Tensor, homography: torch.Tensor) -> torch.Tensor:
    """(B, N, 2) px -> (B, N, 2) px with (B, 3, 3) homographies."""
    ones = torch.ones_like(points[..., :1])
    warped = torch.cat([points, ones], -1) @ homography.transpose(-1, -2)  # (B, N, 3)
    return warped[..., :2] / warped[..., 2:]


@torch.no_grad()
def point_matches_from_homography(keypoints0: torch.Tensor, keypoints1: torch.Tensor, homography: torch.Tensor,
                                  positive: float = 3.0, negative: float = 3.0) -> dict:
    """Positive / unmatched / ignored keypoints from the homography image 0 -> image 1.

    Returns:
        assignment (B, M, N) bool positives, matches0 (B, M) / matches1 (B, N) long:
        index of the match, -1 unmatched, -2 ignored.
    """
    projected0 = warp_points(keypoints0, homography)  # image 0 points in image 1
    projected1 = warp_points(keypoints1, torch.linalg.inv(homography))  # image 1 points in image 0
    distance0 = (projected0[:, :, None] - keypoints1[:, None]).pow(2).sum(-1)  # (B, M, N) squared, in image 1
    distance1 = (keypoints0[:, :, None] - projected1[:, None]).pow(2).sum(-1)  # (B, M, N) squared, in image 0
    distance = torch.maximum(distance0, distance1)
    nearest0 = distance.argmin(-1)  # (B, M)
    nearest1 = distance.argmin(-2)  # (B, N)
    is_nearest0 = torch.zeros_like(distance, dtype=torch.bool).scatter_(-1, nearest0[..., None], True)
    is_nearest1 = torch.zeros_like(distance, dtype=torch.bool).scatter_(-2, nearest1[:, None], True)
    assignment = is_nearest0 & is_nearest1 & (distance < positive ** 2)
    matches0 = torch.where(assignment.any(-1), nearest0, torch.full_like(nearest0, IGNORE))
    matches1 = torch.where(assignment.any(-2), nearest1, torch.full_like(nearest1, IGNORE))
    matches0 = torch.where(distance0.min(-1).values > negative ** 2, torch.full_like(matches0, UNMATCHED), matches0)
    matches1 = torch.where(distance1.min(-2).values > negative ** 2, torch.full_like(matches1, UNMATCHED), matches1)
    return {"assignment": assignment, "matches0": matches0, "matches1": matches1}


def assignment_nll(log_assignment: torch.Tensor, truth: dict, balancing: float = 0.5,
                   joint_negative_count: bool = False) -> tuple[torch.Tensor, dict]:
    """Negative log-likelihood of the (B, M+1, N+1) log assignment (last row / column = unmatched).

    Args:
        joint_negative_count: Divide the negative part by max(1, negatives of both images)
            (glue-factory's SuperGlue) instead of the sum of max(1, negatives) per image (LightGlue).

    Returns:
        Loss per pair (B,) and logs (positive / negative parts, counts; batch means).
    """
    m, n = log_assignment.shape[1] - 1, log_assignment.shape[2] - 1
    positive = truth["assignment"].float()
    negative0 = (truth["matches0"] == UNMATCHED).float()
    negative1 = (truth["matches1"] == UNMATCHED).float()
    count_pos = positive.sum((-1, -2)).clamp(min=1.0)
    if joint_negative_count:
        count_neg = (negative0.sum(-1) + negative1.sum(-1)).clamp(min=1.0)
    else:
        count_neg = negative0.sum(-1).clamp(min=1.0) + negative1.sum(-1).clamp(min=1.0)
    nll_pos = -(log_assignment[:, :m, :n] * positive).sum((-1, -2)) / count_pos
    nll_neg = -((log_assignment[:, :m, -1] * negative0).sum(-1)
                + (log_assignment[:, -1, :n] * negative1).sum(-1)) / count_neg
    loss = balancing * nll_pos + (1 - balancing) * nll_neg
    return loss, {"nll_pos": nll_pos.mean().item(), "nll_neg": nll_neg.mean().item(),
                  "num_matchable": positive.sum((-1, -2)).mean().item()}


@torch.no_grad()
def dense_flow_from_homography(height: int, width: int, stride: int, homography: torch.Tensor,
                               size1: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where the centres of the stride-``stride`` cells of image 0 land in image 1.

    Args:
        height / width: Image 0 size; size1 = (W, H) of image 1.

    Returns:
        points0 (h*w, 2) cell centres in image 0 px, points1 (B, h*w, 2) their image 1
        positions, inside (B, h*w) bool (lands inside image 1).
    """
    ys, xs = torch.meshgrid(torch.arange(height // stride), torch.arange(width // stride), indexing="ij")
    points0 = torch.stack([xs, ys], -1).reshape(-1, 2).to(homography) * stride + (stride - 1) / 2
    points1 = warp_points(points0[None].expand(len(homography), -1, -1), homography)
    w1, h1 = size1
    inside = (points1[..., 0] >= 0) & (points1[..., 0] <= w1 - 1) & (points1[..., 1] >= 0) & (points1[..., 1] <= h1 - 1)
    return points0, points1, inside
