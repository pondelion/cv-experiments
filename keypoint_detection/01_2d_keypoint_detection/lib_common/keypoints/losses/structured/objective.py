"""Author RwSa objective with radial margin and ten categorical samples."""

from __future__ import annotations

import torch

from ...interfaces import KeypointOutput, PointTargets
from ..base import KeypointCriterion
from ..common import masked_mean, point_targets
from .edges import contour_targets
from .smoothing import label_smooth_mask, make_grid, one_hot_2d


def task_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    edges: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Evaluate public TaskLoss's smooth-l1 configuration before weight50000.

    Args:
        scores: BxKxHxW unnormalized heatmap scores.
        labels: BxKx2 point coordinates in [-1, 1].
        edges: BxHxW annotation-derived contour maps.
        valid: BxK eligible labels, for the common unknown-point contract.

    Returns:
        Mean structured task loss over eligible points.
    """
    batch, points, height, width = scores.shape
    y, x = (v.to(labels) for v in make_grid(height, width))
    error = torch.stack(
        (labels[..., 0, None, None] - x, labels[..., 1, None, None] - y), -1
    )
    squared = error.square().sum(-1)
    # Public MySmoothL1Loss is radial, unlike element-wise SmoothL1(x)+y.
    margin = torch.where(
        squared < 0.01**2,
        0.5 / 0.01 * squared,
        squared.clamp_min(1e-6).sqrt() - 0.005,
    )
    density = label_smooth_mask(edges, labels) + 1e-12 * one_hot_2d(
        labels, (height, width)
    )
    distribution = torch.distributions.Categorical(
        density.reshape(batch * points, -1)
    )
    flat = scores.reshape(batch, points, -1)
    denominator = flat + margin.reshape_as(flat)
    maximum = denominator.max(-1, keepdim=True).values
    denominator = (
        maximum + (denominator - maximum).exp().sum(-1, keepdim=True).log()
    )
    losses = []
    # Preserve ten independent sample() calls and their RNG order.
    for _ in range(10):
        sample = distribution.sample().reshape(batch, points, 1).long()
        losses.append(denominator - flat.gather(-1, sample))
    values = torch.cat(losses, -1).mean(-1)
    return masked_mean(values, valid)


class StructuredHeatmapLoss(KeypointCriterion):
    """Use RwSa as a loss component on the common heatmap architecture."""

    def __init__(
        self,
        sigma_xy: tuple[float, float] = (0.01, 0.01),
        input_size: tuple[int, int] = (256, 192),
        edges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Retain public loss parameters and adapt only input labels/graph.

        Args:
            sigma_xy: Legacy spatial-loss argument, unused by public RwSa.
            input_size: Image height and width for contour rasterization.
            edges: Dataset-specific graph pairs.
        """
        super().__init__()
        self.input_size = input_size
        self.edges = edges

    def forward(
        self, output: KeypointOutput, batch: PointTargets
    ) -> dict[str, torch.Tensor]:
        """Apply edge-aware Monte Carlo smoothing and the public loss weight.

        Args:
            output: Unnormalized common heatmap scores.
            batch: Common point coordinates and known/inside masks.

        Returns:
            RwSa loss and the identical scalar total.
        """
        coordinates, valid = point_targets(batch)
        scores = output["heatmaps"].float()
        if not valid.any():
            value = scores.sum() * 0
        else:
            # Public dataset uses align_corners=False: its normalized label
            # formula (2*x+1)/size-1 equals 2*common_coordinate-1.
            labels = (coordinates * 2 - 1).clamp(-1, 1)
            contours = contour_targets(
                coordinates,
                valid,
                self.edges,
                self.input_size,
                scores.shape[-2:],
            )
            value = 50000 * task_loss(scores, labels, contours, valid)
        return {"structured": value, "total": value}
