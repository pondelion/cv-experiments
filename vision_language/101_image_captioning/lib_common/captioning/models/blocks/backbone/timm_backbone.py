"""timm backbone block exposing spatial tokens independently of caption models."""

import timm
import torch
from torch import nn


class TimmBackbone(nn.Module):
    """Construct a timm model by name and expose B,N,C visual features."""

    def __init__(self, model_name: str, image_size: int = 384,
                 train_backbone: bool = True, pretrained: bool = True,
                 model_kwargs: dict | None = None):
        """Configure architecture, weights, transforms and the update policy.

        Args:
            model_name: Any compatible timm model name; not an experiment candidate ID.
            image_size: Downstream input resolution.
            train_backbone: Enable backbone gradients and training mode.
            pretrained: Use pretrained weights through the standard timm cache.
            model_kwargs: Additional timm constructor options for the selected architecture.
        """
        super().__init__()
        options = dict(model_kwargs or {})
        module = timm.models.model_entrypoint(model_name.split(".")[0]).__module__
        if module.endswith((".vision_transformer", ".deit")):
            options.setdefault("dynamic_img_size", True)
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            **options,
        )
        self.feature_dim = self.encoder.num_features
        self.prefix_tokens = getattr(self.encoder, "num_prefix_tokens", 0)
        self.is_frozen = not train_backbone
        self.encoder.requires_grad_(train_backbone)
        self.train(train_backbone)
        self.transform_config = timm.data.resolve_model_data_config(self.encoder)
        self.transform_config["input_size"] = (3, image_size, image_size)
        self.transform = timm.data.create_transform(**self.transform_config, is_training=False)

    def train(self, mode: bool = True) -> "TimmBackbone":
        """Keep frozen backbones in evaluation mode.

        Args:
            mode: Requested training mode.

        Returns:
            This backbone with its update policy applied.
        """
        super().train(mode and not self.is_frozen)
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract spatial tokens from Transformer or convolutional feature maps.

        Args:
            images: Normalized image tensor B,3,H,W.

        Returns:
            Spatial feature tokens B,N,C, without Transformer prefix tokens.
        """
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.is_frozen):
            features = self.encoder.forward_features(images)
        if features.ndim == 3:
            return features[:, self.prefix_tokens:]
        if features.ndim == 4:
            if features.shape[1] == self.feature_dim:
                return features.flatten(2).transpose(1, 2)
            return features.reshape(features.shape[0], -1, self.feature_dim)
        if features.ndim == 2:
            return features[:, None]
        raise ValueError("Backbone must return B,C, B,N,C, B,C,H,W or B,H,W,C features")

    def forward_multilevel(self, images: torch.Tensor, layers: list[int]) -> tuple:
        """Extract final and intermediate ViT patch features in one encoder pass.

        Args:
            images: Normalized images B,3,H,W.
            layers: Sorted, unique, zero-based transformer block indices.

        Returns:
            Final normalized patch tokens and unnormalized intermediate patch tokens.

        Raises:
            ValueError: The model or requested layers cannot provide ViT intermediates.
        """
        if (not hasattr(self.encoder, "blocks") or not hasattr(self.encoder, "forward_intermediates")
                or not layers or layers != sorted(set(layers))
                or min(layers) < 0 or max(layers) >= len(self.encoder.blocks)):
            raise ValueError("Multi-level features require valid ViT block indices")
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.is_frozen):
            final, intermediate = self.encoder.forward_intermediates(
                images, indices=layers, norm=False, output_fmt="NLC",
            )
        if final.ndim != 3 or any(level.ndim != 3 for level in intermediate):
            raise ValueError("Multi-level captioning requires ViT token features")
        return final[:, self.prefix_tokens:], intermediate
