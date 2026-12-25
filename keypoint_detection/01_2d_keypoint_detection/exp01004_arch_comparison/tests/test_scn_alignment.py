"""Compare SCN graph and interpolation with the public source."""

from __future__ import annotations

import contextlib
import math
import types
import unittest
from importlib import import_module

import numpy as np
import torch
from reference_loader import load_definitions
from test_components import TASK, TinyBackbone
from torch.nn import functional as F

ROOT = TASK.parents[1]


class SCNAlignmentTests(unittest.TestCase):
    """Run the original graph using equivalent torch operators."""

    def test_public_graph_kernel_targets_and_gradients(self) -> None:
        """Preserve context exclusion and zero-extended interpolation."""
        scn = import_module("keypoints.models.spatial_context")
        model = scn.SpatialContextModel(
            TinyBackbone(), (8, 16, 24, 32), 3, 128
        )
        interpolation = load_definitions(
            ROOT
            / (
                "vendor/MedicalDataAugmentationTool/"
                "tensorflow_train/layers/interpolation.py"
            ),
            {"get_filler_kernel", "f_linear"},
            {"np": np},
        )
        kernel = torch.tensor(
            interpolation["get_filler_kernel"](
                interpolation["f_linear"],
                1,
                [8, 8],
            )
        )[None, None]

        def upsample(
            value: torch.Tensor, factors: list[int], **kwargs: object
        ) -> torch.Tensor:
            """Run the author's channelwise transpose-convolution construction.

            Args:
                value: Input maps.
                factors: Per-axis stride.
                **kwargs: Unused naming/data-format metadata.

            Returns:
                Center-cropped public interpolation.
            """
            return torch.cat(
                [
                    F.conv_transpose2d(channel, kernel, stride=8, padding=4)
                    for channel in value.split(1, 1)
                ],
                1,
            )

        layers = {
            "conv1": model.local[0],
            "conv2": model.local[2],
            "conv3": model.local[4],
            "local_heatmaps": model.head,
        }
        layers.update(
            {f"h_acc_{i}": layer for i, layer in enumerate(model.context)}
        )

        def conv(
            value: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            """Execute the weight-shared public convolution and activation.

            Args:
                value: Features.
                *args: Public channel arguments already represented by weights.
                **kwargs: Public layer name and activation.

            Returns:
                Equivalent convolution result.
            """
            result = layers[kwargs["name"]](value)
            activation = kwargs.get("activation")
            return activation(result) if activation is not None else result

        tf = types.SimpleNamespace(
            variable_scope=lambda _: contextlib.nullcontext(),
            nn=types.SimpleNamespace(relu=F.relu),
            split=lambda x, count, axis: list(x.chunk(count, axis)),
            concat=lambda xs, name, axis: torch.cat(xs, axis),
            truncated_normal_initializer=lambda **kwargs: None,
        )
        namespace = load_definitions(
            ROOT
            / (
                "vendor/MedicalDataAugmentationTool-HeatmapRegression/"
                "hand_xray/network.py"
            ),
            {"network_scn"},
            {
                "tf": tf,
                "conv2d": conv,
                "he_initializer": None,
                "get_channel_index": lambda value, data_format: 1,
                "avg_pool2d": lambda x, size, **kwargs: F.avg_pool2d(x, size),
                "upsample2d_linear": upsample,
            },
        )
        image = torch.randn(2, 3, 64, 64)
        actual = model(image)
        feature = model.backbone(image)[0]
        expected = namespace["network_scn"](feature, 3, False)
        torch.testing.assert_close(actual["heatmaps"], expected)
        torch.testing.assert_close(
            torch.autograd.grad(
                actual["heatmaps"].square().sum(), model.head.weight
            )[0],
            torch.autograd.grad(expected.square().sum(), model.head.weight)[0],
        )
        generator = load_definitions(
            ROOT
            / (
                "vendor/MedicalDataAugmentationTool/"
                "utils/landmark/heatmap_image_generator.py"
            ),
            {"HeatmapImageGenerator"},
            {"np": np, "math": math},
        )["HeatmapImageGenerator"]([16, 16], 0.75, 1.0)
        target = torch.rand(2, 3, 2) * 0.6 + 0.2
        known = torch.ones(2, 3, dtype=torch.bool)
        expected_maps = np.stack(
            [
                np.stack(
                    [
                        generator.generate_heatmap(
                            (p.numpy() * 64 - 0.5) / 4, 1.0
                        )
                        for p in row
                    ]
                )
                for row in target
            ]
        )
        loss_class = import_module(
            "keypoints.losses.spatial_context"
        ).SpatialContextLoss
        loss = loss_class((3 / 64, 3 / 64), (64, 64))(
            actual,
            {"coordinates": target, "known": known, "inside": known},
        )["total"]
        expected_loss = (
            0.5
            * (actual["heatmaps"] - torch.tensor(expected_maps)).square().sum()
            / 2
        )
        torch.testing.assert_close(loss, expected_loss)
