"""Spatial probability models with explicit point-existence attributes."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from .blocks.distributions import minimum_risk, sparsemax
from .heatmap import HeatmapModel


class ProbabilityMapModel(HeatmapModel):
    """Predict spatial distributions and separate point attributes."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 128,
        mask_condition: bool = False,
        decode_radius: float = 0.05,
        input_mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        input_std: tuple[float, ...] = (0.229, 0.224, 0.225),
    ) -> None:
        """Add point attributes and an optional explicit mask branch.

        Args:
            backbone: Common image feature extractor.
            channels: Backbone stage widths.
            num_keypoints: Dataset point count.
            width: Spatial feature width.
            mask_condition: Require an additional foreground mask as input.
            decode_radius: Normalized Bayes-decode error radius.
            input_mean: Mean used to normalize incoming RGB images.
            input_std: Standard deviations used to normalize incoming images.
        """
        super().__init__(backbone, channels, num_keypoints, width)
        if decode_radius <= 0:
            raise ValueError("decode_radius must be positive")
        self.decode_radius = decode_radius
        self.register_buffer(
            "input_mean", torch.tensor(input_mean)[None, :, None, None]
        )
        self.register_buffer(
            "input_std", torch.tensor(input_std)[None, :, None, None]
        )
        self.mask_condition = mask_condition
        self.mask_projection = (
            nn.Conv2d(1, width, 3, padding=1) if mask_condition else None
        )
        self.attributes = nn.Linear(width, num_keypoints * 3)

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict position distributions and point attributes.

        Args:
            images: Normalized image batch.
            masks: Required Bx1xHxW foreground masks for mask-conditioned
                models.

        Returns:
            Spatial logits, expected coordinates, and three point-attribute
                logits.

        Raises:
            ValueError: A required mask is absent or has an invalid shape.
        """
        if self.mask_condition:
            if masks is None or masks.shape[:2] != (images.shape[0], 1):
                raise ValueError("Mask conditioning requires Bx1xHxW masks")
            # PMPose-style dimming retains background context at alpha=0.25.
            factor = 0.25 + 0.75 * masks.float()
            # Dim RGB intensity before normalization. Multiplying normalized
            # pixels alone would move the background toward the image mean.
            pixels = images * self.input_std + self.input_mean
            images = (pixels * factor - self.input_mean) / self.input_std
        features = self.decoder(self.backbone(images))
        if self.mask_condition:
            if masks is None or masks.shape[:2] != (images.shape[0], 1):
                raise ValueError(
                    "This architecture explicitly requires Bx1xHxW masks"
                )
            features = features + self.mask_projection(
                F.interpolate(
                    masks.float(), size=features.shape[-2:], mode="nearest"
                )
            )
        logits = self.head(features)
        probabilities = sparsemax(logits.flatten(2)).reshape_as(logits)
        coordinates, _ = minimum_risk(probabilities, self.decode_radius)
        result = {
            "heatmaps": logits,
            "probabilities": probabilities,
            "coordinates": coordinates,
        }
        values = self.attributes(features.mean((-2, -1))).reshape(
            images.shape[0], -1, 3
        )
        # Existence in the crop differs from visibility: an occluded point can
        # exist.
        for i, name in enumerate(
            ("presence_logits", "visibility_logits", "quality_logits")
        ):
            result[name] = values[..., i]
        # Hidden points remain valid targets; visibility does not suppress
        # their ranking scores. Presence and localization quality do.
        result["confidence"] = (
            result["presence_logits"].sigmoid()
            * result["quality_logits"].sigmoid()
        )
        return result
