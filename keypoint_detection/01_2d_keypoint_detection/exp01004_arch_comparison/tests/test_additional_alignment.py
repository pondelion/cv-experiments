"""Public-code parity for U-Net, RTMCC, SimCC supervision and RLE."""

from __future__ import annotations

import importlib.util
import math
import types
import unittest
from importlib import import_module
from itertools import product

import numpy as np
import torch
from reference_loader import load_definitions
from test_components import TASK
from torch import nn
from torch.nn import functional as F

ROOT = TASK.parents[1]


class AdditionalAlignmentTests(unittest.TestCase):
    """Check original implementations with actual shared inputs and weights."""

    def test_unet_up_forward_and_gradient(self) -> None:
        """Compare public odd-size padding, concatenation and convolutions."""
        source = ROOT / "vendor/Pytorch-UNet/unet/unet_parts.py"
        namespace = load_definitions(
            source,
            {"DoubleConv", "Up"},
            {
                "torch": torch,
                "nn": nn,
                "F": F,
            },
        )
        actual = import_module("keypoints.models.unet").Up(32, 8)
        expected = namespace["Up"](32, 8, bilinear=True)
        expected.load_state_dict(actual.state_dict())
        x = torch.randn(2, 16, 3, 4, requires_grad=True)
        skip = torch.randn(2, 16, 7, 9, requires_grad=True)
        a, b = actual(x, skip), expected(x, skip)
        torch.testing.assert_close(a, b)
        ga = torch.autograd.grad(a.square().sum(), (x, skip))
        gb = torch.autograd.grad(b.square().sum(), (x, skip))
        for left, right in zip(ga, gb):
            torch.testing.assert_close(left, right)

    def test_rtmcc_forward_and_gradient(self) -> None:
        """Compare the public RTMPose self-attention configuration."""
        namespace = {
            "torch": torch,
            "nn": nn,
            "F": F,
            "math": math,
            "digit_version": lambda _: (2, 0),
            "TORCH_VERSION": "2.0",
        }
        load_definitions(
            ROOT / "vendor/mmpose/mmpose/models/utils/transformer.py",
            {"ScaleNorm"},
            namespace,
        )
        load_definitions(
            ROOT / "vendor/mmpose/mmpose/models/utils/rtmcc_block.py",
            {"Scale", "RTMCCBlock", "rope"},
            namespace,
        )
        expected = namespace["RTMCCBlock"](
            5,
            16,
            16,
            s=128,
            use_rel_bias=False,
            pos_enc=False,
            act_fn="SiLU",
        )
        actual = import_module("keypoints.models.blocks.rtmcc").RTMCCBlock(16)
        expected.load_state_dict(actual.state_dict())
        x = torch.randn(2, 5, 16, requires_grad=True)
        a, b = actual(x), expected(x)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(
            torch.autograd.grad(a.square().sum(), x)[0],
            torch.autograd.grad(b.square().sum(), x)[0],
        )

    def test_simcc_target_loss_and_gradient(self) -> None:
        """Match the public codec and KL reduction for both configurations."""
        codec = load_definitions(
            ROOT / "vendor/mmpose/mmpose/codecs/simcc_label.py",
            {"SimCCLabel"},
            {"np": np, "product": product, "BaseKeypointCodec": object},
        )["SimCCLabel"]
        loss = load_definitions(
            ROOT
            / ("vendor/mmpose/mmpose/models/losses/classification_loss.py"),
            {"KLDiscretLoss"},
            {"torch": torch, "nn": nn, "F": F},
        )["KLDiscretLoss"]
        for rtmcc in (False, True):
            criterion = import_module(
                "keypoints.losses.simcc"
            ).CoordinateClassificationLoss((64, 64), rtmcc)
            x = torch.randn(2, 3, 128, requires_grad=True)
            y = torch.randn(2, 3, 128, requires_grad=True)
            target = torch.rand(2, 3, 2) * 0.6 + 0.2
            valid = torch.tensor([[True, False, True]] * 2)
            actual = criterion(
                {"x_logits": x, "y_logits": y},
                {
                    "coordinates": target,
                    "known": valid,
                    "inside": valid,
                },
            )["total"]
            encoder = codec(
                (64, 64), sigma=criterion.sigma, normalize=not rtmcc
            )
            encoded = [
                encoder.encode(
                    (row.numpy() * 64 - 0.5)[None],
                    mask.numpy()[None].astype(np.float32),
                )
                for row, mask in zip(target, valid)
            ]
            tx = torch.tensor(
                np.concatenate([e["keypoint_x_labels"] for e in encoded])
            )
            ty = torch.tensor(
                np.concatenate([e["keypoint_y_labels"] for e in encoded])
            )
            expected = loss(beta=10.0 if rtmcc else 1.0, label_softmax=rtmcc)(
                (x, y),
                (tx, ty),
                valid.float(),
            )
            torch.testing.assert_close(actual, expected)
            for a, b in zip(
                torch.autograd.grad(actual, (x, y)),
                torch.autograd.grad(expected, (x, y)),
            ):
                torch.testing.assert_close(a, b)

    def test_rle_density_loss_and_gradient(self) -> None:
        """Match public RealNVP, repeated-axis NLL and logQ reduction."""
        source = ROOT / "vendor/res-loglikelihood-regression/rlepose/models"
        spec = importlib.util.spec_from_file_location(
            "realnvp_reference", source / "layers/real_nvp.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        definitions = load_definitions(
            source / "regression_nf.py", {"nets", "nett"}, {"nn": nn}
        )
        criterion = import_module("keypoints.losses.rle").RLELoss()
        prior = torch.distributions.MultivariateNormal(
            torch.zeros(2), torch.eye(2)
        )
        reference = module.RealNVP(
            definitions["nets"],
            definitions["nett"],
            criterion.flow.masks,
            prior,
        )
        for a, b in zip(reference.s, criterion.flow.scales):
            a.load_state_dict(b.state_dict())
        for a, b in zip(reference.t, criterion.flow.translations):
            a.load_state_dict(b.state_dict())
        value = torch.randn(6, 2, requires_grad=True)
        actual_density, expected_density = (
            criterion.flow.log_prob(value),
            reference.log_prob(value),
        )
        torch.testing.assert_close(actual_density, expected_density)
        torch.testing.assert_close(
            torch.autograd.grad(actual_density.sum(), value)[0],
            torch.autograd.grad(expected_density.sum(), value)[0],
        )
        public_loss = load_definitions(
            source / "criterion.py",
            {"RLELoss"},
            {"math": math, "torch": torch, "nn": nn},
        )["RLELoss"]()
        prediction = torch.rand(2, 3, 2, requires_grad=True)
        sigma = torch.rand(2, 3, 2, requires_grad=True) + 0.1
        target = torch.rand(2, 3, 2)
        valid = torch.tensor([[True, False, True]] * 2)
        actual = criterion(
            {"coordinates": prediction, "scales": sigma},
            {
                "coordinates": target,
                "known": valid,
                "inside": valid,
            },
        )["total"]
        # The shared adapter zeros unknown coordinates before evaluating loss.
        safe = torch.where(valid[..., None], target, 0)
        logphi = reference.log_prob(
            ((prediction - safe) / sigma).reshape(-1, 2)
        ).reshape(2, 3, 1)
        output = types.SimpleNamespace(
            nf_loss=sigma.log() - logphi, pred_jts=prediction, sigma=sigma
        )
        expected = public_loss(
            output,
            {
                "target_uv": safe,
                "target_uv_weight": valid[..., None].expand_as(target).float(),
            },
        )
        torch.testing.assert_close(actual, expected)
        for a, b in zip(
            torch.autograd.grad(actual, (prediction, sigma)),
            torch.autograd.grad(expected, (prediction, sigma)),
        ):
            torch.testing.assert_close(a, b)
