"""ProbPose/PMPose adapters with their public head, targets and decoding."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..interfaces import KeypointOutput
from ..postprocess.probability import expected_oks_coordinates
from .base import KeypointModel
from .probabilistic import ProbabilisticHead


class ProbabilityMapModel(KeypointModel):
    """Adapt timm features to the public probabilistic head's interface."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 384,
        mask_condition: bool = False,
        input_size: tuple[int, int] = (256, 192),
        schema_sigmas: tuple[float, ...] | None = None,
        input_mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        input_std: tuple[float, ...] = (0.229, 0.224, 0.225),
    ) -> None:
        """Replace only the backbone interface and dataset-specific schema.

        Args:
            backbone: Configured timm feature extractor.
            channels: Backbone feature widths.
            num_keypoints: Dataset-specific point count.
            width: Public head feature width, or a small test width.
            mask_condition: Apply public PMPose RGB background dimming.
            input_size: Input image height and width.
            schema_sigmas: Dataset OKS tolerances, defaulting to uniform .05.
            input_mean: RGB normalization means.
            input_std: RGB normalization standard deviations.
        """
        super().__init__()
        self.backbone = backbone
        self.adapter = nn.Conv2d(channels[-1], width, 1)
        self.head = ProbabilisticHead(width, num_keypoints, min(256, width))
        self.mask_condition = mask_condition
        self.input_size = input_size
        self.sigmas = tuple(schema_sigmas or (0.05,) * num_keypoints)
        if len(self.sigmas) != num_keypoints or min(self.sigmas) <= 0:
            raise ValueError("Provide one positive sigma per point")
        self.register_buffer(
            "input_mean", torch.tensor(input_mean)[None, :, None, None]
        )
        self.register_buffer(
            "input_std", torch.tensor(input_std)[None, :, None, None]
        )

    def forward(
        self, images: torch.Tensor, masks: torch.Tensor | None = None
    ) -> KeypointOutput:
        """Predict public probability maps and detached quality attributes.

        Args:
            images: Normalized RGB images.
            masks: Bx1xHxW foreground masks, required for PMPose.

        Returns:
            Common coordinates/scores plus unmodified public branch outputs.

        Raises:
            ValueError: A mask-conditioned input has no valid mask.
        """
        if self.mask_condition:
            if masks is None or masks.shape != images[:, :1].shape:
                raise ValueError("Mask conditioning requires Bx1xHxW masks")
            # cv2.addWeighted(img, 1-alpha, img*mask, alpha, 0), alpha=.25.
            pixels = images * self.input_std + self.input_mean
            pixels = pixels * (0.75 + 0.25 * (masks > 0).to(images.dtype))
            images = (pixels - self.input_mean) / self.input_std
        features = self.adapter(self.backbone(images)[-1])
        # Original ViT stride16 yields 16x12 features; ResNet stride32 needs
        # an explicit interface resize before the unchanged pooling branches.
        features = F.interpolate(
            features, size=(16, 12), mode="bilinear", align_corners=False
        )
        maps, presence, visible, quality, error = self.head(features)
        attrs = [
            tensor.flatten(1) for tensor in (presence, visible, quality, error)
        ]
        coordinates = expected_oks_coordinates(
            maps, self.sigmas, self.input_size
        )
        return {
            "heatmaps": maps,
            "probabilities": maps,
            "coordinates": coordinates,
            "confidence": attrs[2],
            "presence_logits": torch.logit(attrs[0].clamp(1e-6, 1 - 1e-6)),
            "visibility_logits": torch.logit(attrs[1].clamp(1e-6, 1 - 1e-6)),
            "quality_logits": torch.logit(attrs[2].clamp(1e-6, 1 - 1e-6)),
            "reference_outputs": {
                "presence": attrs[0],
                "visibility": attrs[1],
                "quality": attrs[2],
                "error": attrs[3],
            },
        }
