"""RealNVP density of 2D residuals, shared by RLE (P10) and YOLO26-pose (P16).

Residual log-likelihood estimation models the error of a predicted point,
divided by its predicted scale, with a learned 2D density. The density is a
RealNVP flow: 6 affine coupling layers with alternating masks [0, 1] / [1, 0]
on a standard normal base distribution. Each layer has a scale network
(2 -> W -> W -> 2, tanh-bounded) and a translation network (same without tanh).

The two methods use the same flow with different details of their reference
code: RLE uses LeakyReLU and PyTorch's default initialization; YOLO26-pose
uses SiLU and Xavier-uniform weights with gain 0.01.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class ResidualFlow(nn.Module):
    """RealNVP with ``log_prob`` for (..., 2) residuals."""

    def __init__(
        self,
        width: int = 64,
        layers: int = 6,
        activation: type[nn.Module] = nn.LeakyReLU,
        small_init: bool = False,
    ) -> None:
        """Create the coupling networks.

        Args:
            width: Hidden width W of the coupling networks.
            layers: Number of coupling layers.
            activation: Hidden activation (LeakyReLU for RLE, SiLU for YOLO26).
            small_init: Re-initialize Linear weights with Xavier gain 0.01.
        """
        super().__init__()

        def network(bounded: bool) -> nn.Sequential:
            parts = [nn.Linear(2, width), activation(), nn.Linear(width, width), activation(), nn.Linear(width, 2)]
            return nn.Sequential(*parts, *([nn.Tanh()] if bounded else []))

        self.translations = nn.ModuleList(network(False) for _ in range(layers))
        self.scales = nn.ModuleList(network(True) for _ in range(layers))
        # Layer i keeps the coordinate where masks[i] is 1 and transforms the other.
        self.register_buffer("masks", torch.tensor([[0.0, 1.0], [1.0, 0.0]]).repeat((layers + 1) // 2, 1)[:layers])
        if small_init:
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight, gain=0.01)

    def log_prob(self, residual: torch.Tensor) -> torch.Tensor:
        """Log density of residuals (inverse pass from data to the base normal).

        Args:
            residual: (..., 2) normalized errors.

        Returns:
            (...) log density.
        """
        shape = residual.shape[:-1]
        z = residual.reshape(-1, 2)
        log_det = z.new_zeros(len(z))
        for mask, scale_net, shift_net in reversed(list(zip(self.masks, self.scales, self.translations))):
            kept = mask * z
            scale = scale_net(kept) * (1 - mask)
            shift = shift_net(kept) * (1 - mask)
            z = (1 - mask) * (z - shift) * torch.exp(-scale) + kept
            log_det = log_det - scale.sum(-1)
        base = -0.5 * (z.square() + math.log(2 * math.pi)).sum(-1)
        return (base + log_det).reshape(shape)
