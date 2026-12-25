"""Anchor grids and box arithmetic shared by the YOLO26 head and its loss.

Boxes are corner boxes (x1, y1, x2, y2) unless a name says center/size.
Distances are the four anchor-to-side distances (left, top, right, bottom).

Shapes: B = batch, A = anchors over all levels, N = any number of boxes.
"""

from __future__ import annotations

import math

import torch


def make_anchors(sizes: list[tuple[int, int]], strides: list[float], device: torch.device) -> tuple[torch.Tensor, ...]:
    """Cell centers of every level, row-major per level, levels concatenated (always float32).

    Args:
        sizes: (height, width) of each feature level.
        strides: Pixel stride of each level.
        device: Output device.

    Returns:
        points: (A, 2) cell centers (x, y) in units of the level's cells.
        anchor_strides: (A, 1) pixel stride of each anchor.
    """
    points, anchor_strides = [], []
    for (height, width), stride in zip(sizes, strides):
        y, x = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        points.append(torch.stack([x, y], dim=-1).reshape(-1, 2))  # (H, W, 2) -> (H W, 2)
        anchor_strides.append(torch.full((height * width, 1), float(stride), device=device))
    return torch.cat(points), torch.cat(anchor_strides)


def distances_to_boxes(distances: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Corner boxes from anchor points and side distances.

    Args:
        distances: (..., 4) left, top, right, bottom.
        points: (..., 2) anchor points, broadcastable.

    Returns:
        (..., 4) corner boxes.
    """
    return torch.cat([points - distances[..., :2], points + distances[..., 2:]], dim=-1)


def boxes_to_distances(boxes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`distances_to_boxes`.

    Args:
        boxes: (..., 4) corner boxes.
        points: (..., 2) anchor points, broadcastable.

    Returns:
        (..., 4) left, top, right, bottom distances.
    """
    return torch.cat([points - boxes[..., :2], boxes[..., 2:] - points], dim=-1)


def corners_to_center(boxes: torch.Tensor) -> torch.Tensor:
    """(x1, y1, x2, y2) -> (cx, cy, w, h)."""
    return torch.cat([(boxes[..., :2] + boxes[..., 2:]) / 2, boxes[..., 2:] - boxes[..., :2]], dim=-1)


def center_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) -> (x1, y1, x2, y2)."""
    half = boxes[..., 2:] / 2
    return torch.cat([boxes[..., :2] - half, boxes[..., :2] + half], dim=-1)


def complete_iou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Complete IoU of paired corner boxes: IoU - center distance term - aspect term.

    The center term is the squared center distance over the squared diagonal of
    the enclosing box; the aspect term compares arctan(w / h) and is weighted by a
    gradient-free factor. Heights get ``eps`` added before areas and ratios.

    Args:
        a: (N, 4) predicted boxes.
        b: (N, 4) target boxes.
        eps: Numerical guard.

    Returns:
        (N,) complete IoU.
    """
    w1, h1 = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1] + eps
    w2, h2 = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1] + eps
    sides = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp(0)  # (N, 2)
    intersection = sides[:, 0] * sides[:, 1]
    union = w1 * h1 + w2 * h2 - intersection + eps
    iou = intersection / union
    enclosing = torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])  # (N, 2)
    diagonal = enclosing.square().sum(-1) + eps
    center_distance = (b[:, :2] + b[:, 2:] - a[:, :2] - a[:, 2:]).square().sum(-1) / 4
    aspect = 4 / math.pi**2 * ((w2 / h2).atan() - (w1 / h1).atan()).square()
    with torch.no_grad():
        weight = aspect / (1 - iou + aspect + eps)
    return iou - (center_distance / diagonal + aspect * weight)
