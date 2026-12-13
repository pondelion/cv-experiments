"""Feature-pyramid adapter for configurable timm models."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class TimmBackbone(nn.Module):
    """Select named timm features by their spatial reduction.

    Attributes:
        channels: Selected feature channel counts from timm metadata.
        strides: Spatial reductions of returned features.
        pretrained_cfg: Input normalization and initialization metadata.
    """

    def __init__(
        self,
        name: str,
        pretrained: bool = False,
        frozen: bool = False,
        strides: tuple[int, ...] = (4, 8, 16, 32),
        in_channels: int = 3,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Construct one feature extractor and inspect its own metadata.

        Args:
            name: timm model identifier supplied by experiment configuration.
            pretrained: Explicit permission to load pretrained weights.
            frozen: Freeze parameters and running statistics.
            strides: Feature reductions requested by downstream decoders.
            in_channels: Number of image channels accepted by the backbone.
            model_kwargs: Additional model-specific timm constructor arguments.

        Raises:
            ValueError: Requested strides are invalid or unavailable.
        """
        super().__init__()
        if not strides or tuple(sorted(set(strides))) != strides:
            raise ValueError("strides must be unique and increasing")
        if min(strides) <= 0:
            raise ValueError("Feature strides must be positive")
        import timm

        # Construct once. Stage indices differ across model families, so read
        # their reductions instead of fixing ResNet's layer numbers/channels.
        self.body = timm.create_model(
            name,
            features_only=True,
            pretrained=pretrained,
            in_chans=in_channels,
            **(model_kwargs or {}),
        )
        reductions = tuple(self.body.feature_info.reduction())
        source_channels = tuple(self.body.feature_info.channels())
        if any(stride not in reductions for stride in strides):
            raise ValueError(
                f"{name} exposes strides {reductions}; requested {strides}. "
                "A single-resolution backbone requires a separate adapter."
            )
        self.indices = tuple(reductions.index(stride) for stride in strides)
        self.channels = tuple(source_channels[i] for i in self.indices)
        self.strides = strides
        self.pretrained_cfg = dict(getattr(self.body, "pretrained_cfg", {}))
        self.frozen = frozen
        self.body.requires_grad_(not frozen)
        if frozen:
            self.body.eval()

    def train(self, mode: bool = True) -> TimmBackbone:
        """Keep a frozen extractor's running statistics fixed.

        Args:
            mode: Requested training mode for the complete model.

        Returns:
            This wrapper.
        """
        super().train(mode)
        if self.frozen:
            self.body.eval()
        return self

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Return selected maps in channel-first format.

        Args:
            images: BxCxHxW normalized input images.

        Returns:
            Selected BxCxHxW maps in ascending stride order.

        Raises:
            ValueError: A model returns an unsupported feature layout.
        """
        features = self.body(images)
        selected = []
        for index, channels in zip(self.indices, self.channels):
            feature = features[index]
            if feature.ndim != 4:
                raise ValueError("Expected spatial feature maps")
            layout = str(getattr(self.body, "output_fmt", "")).upper()
            if layout.endswith("NHWC"):
                feature = feature.permute(0, 3, 1, 2).contiguous()
            if feature.shape[1] != channels:
                if feature.shape[-1] != channels:
                    raise ValueError("Feature layout differs from metadata")
                feature = feature.permute(0, 3, 1, 2).contiguous()
            selected.append(feature)
        return selected
