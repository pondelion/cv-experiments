"""Dataset-defined point graph refinement over sampled image features."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from .blocks.coordinates import spatial_peak
from .heatmap import HeatmapModel


class GraphKeypointModel(HeatmapModel):
    """Use an externally defined graph without embedding an object skeleton."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        edges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Build graph message passing and coordinate refinement.

        Args:
            backbone: Common feature extractor.
            channels: Backbone feature widths.
            num_keypoints: Number of labels.
            width: Feature width.
            edges: Dataset-defined undirected zero-based edges.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        adjacency = torch.eye(num_keypoints)
        for a, c in edges:
            adjacency[a, c] = adjacency[c, a] = 1
        self.register_buffer(
            "adjacency", adjacency / adjacency.sum(-1, keepdim=True)
        )
        self.message = nn.Linear(width, width)
        self.refinement = nn.Sequential(
            nn.Linear(width + 2, width), nn.GELU(), nn.Linear(width, 2)
        )

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Sample point features and propagate graph messages.

        Args:
            images: Normalized images.
            masks: Unused optional mask.

        Returns:
            Maps, refined coordinates, and common point confidence.
        """
        features = self.decoder(self.backbone(images))
        heatmaps = self.head(features)
        # Start from the map peak: a softmax expectation over MSE-trained
        # maps (values in 0..1) is nearly uniform and collapses to the centre.
        coordinates, confidence = spatial_peak(
            heatmaps, self.heatmap_activation
        )
        tokens = (
            F.grid_sample(
                features,
                (coordinates * 2 - 1).unsqueeze(2),
                align_corners=False,
            )
            .squeeze(-1)
            .transpose(1, 2)
        )
        messages = self.adjacency @ self.message(tokens)
        delta = self.refinement(
            torch.cat((tokens + messages, coordinates), -1)
        )
        return {
            "coordinates": coordinates + 0.1 * delta.tanh(),
            "confidence": confidence,
            "heatmaps": heatmaps,
        }
