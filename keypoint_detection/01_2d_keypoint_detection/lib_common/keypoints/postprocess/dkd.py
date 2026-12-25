"""Select response peaks and refine them with differentiable local moments."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def simple_nms(scores: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Suppress nonmaximal responses and recover isolated secondary peaks.

    Args:
        scores: Batch of single-channel spatial response maps.
        radius: Radius of the square local-maximum neighborhood.

    Returns:
        Response maps with rejected locations set to zero.
    """

    def neighborhood(values: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(values, 1 + radius * 2, stride=1, padding=radius)

    retained = scores.eq(neighborhood(scores))
    for _ in range(2):
        covered = neighborhood(retained.float()).gt(0)
        residual = scores.masked_fill(covered, 0)
        secondary = residual.eq(neighborhood(residual)) & ~covered
        retained = retained | secondary
    return scores.masked_fill(~retained, 0)


class DifferentiableKeypointDetector(nn.Module):
    """Extract discrete candidates and differentiate their local coordinates.
    """

    def __init__(
        self,
        radius: int = 2,
        top_k: int = 0,
        score_threshold: float = 0.2,
        max_points: int = 20000,
    ) -> None:
        """Configure candidate count and local soft-argmax windows.

        Args:
            radius: Radius of the local coordinate-refinement patch.
            top_k: Fixed peak count, or zero for response-threshold selection.
            score_threshold: Candidate threshold; nonpositive uses the mean.
            max_points: Maximum count in response-threshold mode.

        Raises:
            ValueError: Extraction settings are invalid.
        """
        super().__init__()
        valid = (
            type(radius) is int
            and radius > 0
            and type(top_k) is int
            and top_k >= 0
            and type(max_points) is int
            and max_points > 0
            and torch.isfinite(torch.tensor(score_threshold))
        )
        if not valid:
            raise ValueError("Invalid DKD extraction settings")
        self.radius = radius
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.max_points = max_points
        self.temperature = 0.1
        offsets = [
            [x, y]
            for y in range(-radius, radius + 1)
            for x in range(-radius, radius + 1)
        ]
        self.register_buffer(
            "offsets",
            torch.tensor(offsets, dtype=torch.float32),
            persistent=False,
        )

    def _candidates(self, scores: torch.Tensor) -> list[torch.Tensor]:
        """Find candidates without differentiating the discrete selection.

        Args:
            scores: Detached spatial response maps.

        Returns:
            Flat candidate indices for each batch item.
        """
        maxima = simple_nms(scores)
        radius = self.radius
        maxima[..., :radius, :] = maxima[..., -radius:, :] = 0
        maxima[..., :, :radius] = maxima[..., :, -radius:] = 0
        responses = maxima.flatten(1)
        if self.top_k:
            return list(responses.topk(self.top_k, dim=1).indices.unbind())
        valid = responses > self.score_threshold
        if self.score_threshold <= 0 or not valid.any():
            valid = responses > scores.flatten(1).mean(1, keepdim=True)
        selected = []
        for mask, original in zip(valid, scores.flatten(1)):
            indices = mask.nonzero().flatten()
            if indices.numel() > self.max_points:
                ranking = original[indices].sort(descending=True).indices
                indices = indices[ranking[: self.max_points]]
            selected.append(indices)
        return selected

    def forward(
        self,
        scores: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Refine selected peaks and sample their scores at subpixel positions.

        Args:
            scores: Batch-by-one-by-height-by-width floating response maps.

        Returns:
            Per-image normalized coordinates, sampled scores and dispersities.

        Raises:
            ValueError: Response dimensions cannot support the configured mode.
        """
        if scores.ndim != 4 or scores.shape[1] != 1:
            raise ValueError("DKD requires Bx1xHxW scores")
        batch, _, height, width = scores.shape
        if (
            min(height, width) <= 2 * self.radius
            or self.top_k > height * width
        ):
            raise ValueError("Map is too small for DKD radius/top_k")
        candidates = self._candidates(scores.detach())
        patches = F.unfold(scores, 2 * self.radius + 1, padding=self.radius)
        offsets = self.offsets.to(scores)
        coordinates, confidences, dispersities = [], [], []
        for image in range(batch):
            indices = candidates[image]
            neighborhoods = patches[image].transpose(0, 1)[indices]
            reference = neighborhoods.max(dim=1, keepdim=True).values.detach()
            weights = ((neighborhoods - reference) / self.temperature).exp()
            mass = weights.sum(dim=1)
            displacement = weights @ offsets / mass.unsqueeze(1)
            separation = (offsets[None] - displacement[:, None]) / self.radius
            squared_distance = separation.norm(dim=-1).square()
            spread = (weights * squared_distance).sum(dim=1) / mass
            pixels = torch.stack([indices % width, indices // width], dim=-1)
            pixels = pixels + displacement
            grid = (
                pixels / scores.new_tensor([width - 1, height - 1])
            ) * 2 - 1
            if indices.numel():
                confidence = F.grid_sample(
                    scores[image : image + 1],
                    grid.reshape(1, 1, -1, 2),
                    align_corners=True,
                )[0, 0, 0]
            else:
                confidence = scores.new_empty(0)
            coordinates.append(
                (pixels + 0.5) / scores.new_tensor([width, height])
            )
            confidences.append(confidence)
            dispersities.append(spread)
        return coordinates, confidences, dispersities
