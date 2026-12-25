"""Check public spatial heads, coordinate codecs and objective reductions."""

from __future__ import annotations

import types
import unittest
from importlib import import_module

import numpy as np
import torch
from reference_loader import load_definitions
from test_components import TASK, TinyBackbone
from torch import nn

ROOT = TASK.parents[1]


class PublicBase(nn.Module):
    """Supply only registry-independent construction for the public head."""

    def __init__(self, init_cfg: object = None) -> None:
        """Accept the unused framework initialization description.

        Args:
            init_cfg: Public mmengine initialization metadata.
        """
        super().__init__()


def build_layer(config: dict) -> nn.Module:
    """Translate public mmcv constructor dictionaries into torch layers.

    Args:
        config: Public layer options.

    Returns:
        Identical torch convolution or transposed convolution.
    """
    options = dict(config)
    kind = options.pop("type")
    cls = nn.ConvTranspose2d if kind == "deconv" else nn.Conv2d
    return cls(**options)


class MSRAAlignmentTests(unittest.TestCase):
    """Compare public model math rather than only checking output shapes."""

    def test_simple_baseline_forward_and_gradient(self) -> None:
        """Match the public head with identical convolution/BN parameters."""
        namespace = load_definitions(
            ROOT
            / (
                "vendor/mmpose/mmpose/models/"
                "heads/heatmap_heads/heatmap_head.py"
            ),
            {"HeatmapHead"},
            {
                "nn": nn,
                "torch": torch,
                "BaseHead": PublicBase,
                "MODELS": types.SimpleNamespace(build=lambda _: nn.MSELoss()),
                "build_conv_layer": build_layer,
                "build_upsample_layer": build_layer,
            },
        )
        model = import_module(
            "keypoints.models.simple_baseline"
        ).SimpleBaselineModel(
            TinyBackbone(),
            (8, 16, 24, 32),
            3,
            width=16,
        )
        reference = namespace["HeatmapHead"](
            32,
            3,
            deconv_out_channels=(16, 16, 16),
        )
        reference.deconv_layers.load_state_dict(model.decoder.state_dict())
        reference.final_layer.load_state_dict(model.head.state_dict())
        feature = torch.randn(2, 32, 2, 2, requires_grad=True)
        actual = model.head(model.decoder(feature))
        expected = reference((feature,))
        torch.testing.assert_close(actual, expected)
        actual_gradient = torch.autograd.grad(actual.square().sum(), feature)[
            0
        ]
        expected_gradient = torch.autograd.grad(
            expected.square().sum(), feature
        )[0]
        torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_msra_encoders_and_loss_reduction(self) -> None:
        """Compare Gaussian targets, unknown labels and MSE gradients."""
        from itertools import product

        namespace = load_definitions(
            ROOT / "vendor/mmpose/mmpose/codecs/utils" / "gaussian_heatmap.py",
            {
                "generate_gaussian_heatmaps",
                "generate_unbiased_gaussian_heatmaps",
            },
            {"np": np, "product": product},
        )
        criterion_class = import_module(
            "keypoints.losses.msra"
        ).MSRAHeatmapLoss
        for unbiased in (False, True):
            maps = torch.rand(2, 3, 16, 12, requires_grad=True)
            target = torch.tensor([[[0.25, 0.3], [0.75, 0.8], [0.5, 0.5]]] * 2)
            valid = torch.tensor([[True, True, False]] * 2)
            actual = criterion_class((64, 48), 8, unbiased)(
                {"heatmaps": maps},
                {"coordinates": target, "known": valid, "inside": valid},
            )["total"]
            encode = namespace[
                "generate_unbiased_gaussian_heatmaps"
                if unbiased
                else "generate_gaussian_heatmaps"
            ]
            values = []
            for points, mask in zip(target.numpy(), valid.numpy()):
                centers = (points * [48, 64] - 0.5) / 4
                hm, weights = encode(
                    (12, 16), centers[None], mask[None].astype(np.float32), 2
                )
                values.append(
                    (
                        (maps[len(values)] - maps.new_tensor(hm)).square()
                        * maps.new_tensor(weights[0])[:, None, None]
                    ).mean()
                )
            expected = torch.stack(values).mean()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, maps)[0],
                torch.autograd.grad(expected, maps)[0],
            )

    def test_integral_grid_and_coordinate_only_loss(self) -> None:
        """Match upstream index/size integration and masked Smooth L1."""
        model = import_module(
            "keypoints.models.integral"
        ).IntegralKeypointModel(
            TinyBackbone(),
            (8, 16, 24, 32),
            3,
            16,
        )
        output = model(torch.randn(2, 3, 64, 64))
        maps = output["heatmaps"]
        p = maps.flatten(2).softmax(-1).reshape_as(maps)
        h, w = maps.shape[-2:]
        x = (p.sum(-2) * (torch.arange(w) / w)).sum(-1)
        y = (p.sum(-1) * (torch.arange(h) / h)).sum(-1)
        expected = torch.stack((x, y), -1) + 0.5 / 64
        torch.testing.assert_close(output["coordinates"], expected)
