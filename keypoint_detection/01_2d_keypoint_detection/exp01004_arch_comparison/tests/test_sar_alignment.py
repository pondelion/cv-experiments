"""Parity against the public SAR head and loss, including auxiliary GFL."""

from __future__ import annotations

import types
import unittest
from importlib import import_module

import numpy as np
import torch
from reference_loader import load_definitions
from test_components import TASK, TinyBackbone
from test_msra_alignment import PublicBase, build_layer
from torch import nn
from torch.nn import functional as F

ROOT = TASK.parents[1]


class SARAlignmentTests(unittest.TestCase):
    """Keep coefficients, selector normalization and GFL exactly testable."""

    def test_public_head_and_full_loss(self) -> None:
        """Compare forward branches, total objective and feature gradients."""
        source = ROOT / "vendor/SAR/SAR/model.py"
        namespace = load_definitions(
            source,
            {"SARHead", "FocalLoss", "gfl_loss"},
            {
                "torch": torch,
                "nn": nn,
                "F": F,
                "np": np,
                "BaseHead": PublicBase,
                "build_conv_layer": build_layer,
                "build_upsample_layer": build_layer,
            },
        )
        actual = import_module(
            "keypoints.models.spatial_regression"
        ).SpatialRegressionModel(TinyBackbone(), (8, 16, 24, 32), 3, 16)
        expected = namespace["SARHead"](
            32, 3, deconv_out_channels=(16, 16, 16)
        )
        expected.deconv_layers.load_state_dict(actual.decoder.state_dict())
        expected.logit_conv.load_state_dict(actual.head.state_dict())
        expected.offset_conv.load_state_dict(actual.regressor.state_dict())
        expected.heatmap_conv.load_state_dict(actual.auxiliary.state_dict())
        image = torch.randn(2, 3, 64, 64)
        output = actual(image)
        feature = actual.backbone(image)[-1]
        ref = expected((feature,))
        torch.testing.assert_close(
            output["selection_logits"].sigmoid(), ref[0]
        )
        torch.testing.assert_close(
            output["dense_coordinates"] - 0.5 / 64, ref[1]
        )
        torch.testing.assert_close(output["heatmaps"], ref[2])
        points = torch.rand(2, 3, 2) * 0.4 + 0.3
        known = torch.tensor([[True, False, True]] * 2)
        criterion = import_module(
            "keypoints.losses.spatial_regression"
        ).SpatialRegressionLoss((64, 64))
        loss = criterion(
            output, {"coordinates": points, "known": known, "inside": known}
        )["total"]
        from keypoints.losses.msra_targets import generate_gaussian_heatmaps

        samples = []
        for row, valid in zip(points, known):
            coords = row.numpy() * 16 - 0.125
            target, _ = generate_gaussian_heatmaps(
                (16, 16),
                coords[None],
                valid.numpy()[None].astype(np.float32),
                2,
            )
            samples.append(
                types.SimpleNamespace(
                    gt_fields=types.SimpleNamespace(
                        heatmaps=torch.tensor(target)
                    ),
                    gt_instance_labels=types.SimpleNamespace(
                        keypoint_weights=valid[None].float(),
                        keypoint_labels=torch.tensor(coords)[None],
                    ),
                )
            )
        ref_loss = expected.loss((feature,), samples)["loss_kpt"]
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(
            torch.autograd.grad(loss, actual.regressor.weight)[0],
            torch.autograd.grad(ref_loss, expected.offset_conv.weight)[0],
        )
