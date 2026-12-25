"""Sparse spatial distributions and detached point-attribute predictors."""

from __future__ import annotations

import torch
from torch import nn

from ..blocks.distributions import sparsemax


def _attribute_branch(
    channels: int, points: int, nonnegative: bool
) -> nn.Sequential:
    """Construct three pooled convolution stages and a pointwise output.

    Args:
        channels: Feature width retained by each spatial convolution.
        points: Dataset-defined output point count.
        nonnegative: Use ReLU error values rather than sigmoid probabilities.

    Returns:
        Flat sequential attribute branch with stable checkpoint tensor keys.
    """
    layers: list[nn.Module] = []
    for shape in ((4, 3), (2, 2), (2, 2)):
        layers.append(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.MaxPool2d(kernel_size=shape, stride=shape))
        layers.append(nn.ReLU())
    layers.append(nn.Conv2d(channels, points, kernel_size=1))
    layers.append(nn.ReLU() if nonnegative else nn.Sigmoid())
    return nn.Sequential(*layers)


class ProbabilisticHead(nn.Module):
    """Predict normalized point maps and four detached attribute branches."""

    def __init__(
        self, channels: int, points: int, map_width: int = 256
    ) -> None:
        """Configure deconvolutional maps and pooled attribute predictors.

        Args:
            channels: Incoming feature width.
            points: Number of dataset-defined point channels.
            map_width: Shared width of the two deconvolution stages.
        """
        super().__init__()
        deconvolution: list[nn.Module] = []
        incoming = channels
        for _ in range(2):
            deconvolution.append(
                nn.ConvTranspose2d(
                    incoming, map_width, 4, stride=2, padding=1, bias=False
                )
            )
            deconvolution.append(nn.BatchNorm2d(map_width))
            deconvolution.append(nn.ReLU())
            incoming = map_width
        self.deconv_layers = nn.Sequential(*deconvolution)
        self.final_layer = nn.Conv2d(map_width, points, kernel_size=1)
        self.probability_layers = _attribute_branch(channels, points, False)
        self.visibility_layers = _attribute_branch(channels, points, False)
        self.oks_layers = _attribute_branch(channels, points, False)
        self.error_layers = _attribute_branch(channels, points, True)
        self.error_layers.requires_grad_(False)
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """Apply small-Gaussian convolution and unit-normalization
        initialization.
        """
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(layer.weight, std=0.001)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Normalize spatial responses and evaluate detached attribute
        features.

        Args:
            features: Batch-first features at the configured head input size.

        Returns:
            Maps, point presence, visibility, predicted OKS and error tensors.
        """
        logits = self.final_layer(self.deconv_layers(features))
        probabilities = sparsemax(logits.flatten(2) / 0.5).clamp(0, 1)
        detached = features.detach()
        return (
            probabilities.reshape_as(logits),
            self.probability_layers(detached),
            self.visibility_layers(detached),
            self.oks_layers(detached),
            self.error_layers(detached),
        )
