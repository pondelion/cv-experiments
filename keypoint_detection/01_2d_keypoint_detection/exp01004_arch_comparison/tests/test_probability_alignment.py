"""Compare ProbPose/PMPose ports directly with both pinned public heads."""

from __future__ import annotations

import unittest
from importlib import import_module
from itertools import product

import numpy as np
import torch
from reference_loader import load_definitions
from scipy.ndimage import convolve
from test_components import TASK
from torch import nn
from torch.nn import functional as F

ROOT = TASK.parents[1]


class SimplexProjection(nn.Module):
    """Independent threshold-search sparsemax used by the public head stub."""

    def __init__(self, dim: int = -1) -> None:
        """Record the public API dimension.

        Args:
            dim: Last spatial dimension; other dimensions are unsupported.
        """
        super().__init__()
        self.dim = dim

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Project each score vector by an independent active-set search.

        Args:
            values: Spatial score vectors.

        Returns:
            Probability-simplex projections with exact active-set gradients.
        """
        ordered = values.sort(dim=self.dim, descending=True).values
        cumulative = ordered.cumsum(-1)
        count = values.shape[-1]
        threshold = torch.zeros_like(values[..., :1])
        # This test-only algorithm searches support sizes explicitly instead
        # of reusing the port's vectorized support/threshold implementation.
        for size in range(1, count + 1):
            candidate = (cumulative[..., size - 1 : size] - 1) / size
            eligible = ordered[..., size - 1 : size] > candidate
            threshold = torch.where(eligible, candidate, threshold)
        return (values - threshold).clamp_min(0)


def convolution(config: dict, **kwargs: object) -> nn.Module:
    """Map the public mmcv layer constructor to the same torch layer.

    Args:
        config: Public convolution configuration.
        **kwargs: Additional constructor arguments.

    Returns:
        Conv2d or ConvTranspose2d without registry machinery.
    """
    settings = {**config, **kwargs}
    kind = settings.pop("type")
    return (nn.ConvTranspose2d if kind == "deconv" else nn.Conv2d)(**settings)


class ProbabilityAlignmentTests(unittest.TestCase):
    """Check complete heads, codec targets, decoding and loss gradients."""

    def test_both_public_heads_and_gradients(self) -> None:
        """Keep every public branch and all feature-detachment decisions."""
        for repo, filename, classname in (
            ("ProbPose", "probmap_head.py", "ProbMapHead"),
            ("BBoxMaskPose", "multi_head.py", "MultiHead"),
        ):
            with self.subTest(repo=repo):
                source = (
                    ROOT
                    / "vendor"
                    / repo
                    / "mmpose/models/heads/hybrid_heads"
                    / filename
                )
                namespace = load_definitions(
                    source,
                    {classname},
                    {
                        "torch": torch,
                        "nn": nn,
                        "BaseHead": nn.Module,
                        "build_conv_layer": convolution,
                        "build_upsample_layer": convolution,
                        "Sparsemax": SimplexProjection,
                    },
                )
                klass = namespace[classname]
                expected = klass.__new__(klass)
                nn.Module.__init__(expected)
                expected.nonlinearity = nn.ReLU(inplace=True)
                expected.temperature = 0.5
                expected.normalize = 1.0
                expected.detach_probability = True
                expected.detach_visibility = True
                expected._build_heatmap_head(
                    8, 3, (8, 8), (4, 4), (), (), {}, 1.0
                )
                for name in ("probability", "visibility", "oks", "error"):
                    getattr(expected, f"_build_{name}_head")(8, 3)
                actual = import_module(
                    "keypoints.models.probabilistic"
                ).ProbabilisticHead(8, 3, 8)
                expected.load_state_dict(actual.state_dict())
                # Nonuniform maps exercise sparsemax support changes.
                actual.eval()
                expected.eval()
                x = torch.randn(2, 8, 16, 12, requires_grad=True)
                left, right = actual(x), expected((x,))
                for a, b in zip(left, right):
                    torch.testing.assert_close(a, b)
                params = (x, actual.final_layer.weight)
                ga = torch.autograd.grad(
                    sum(v.square().sum() for v in left), params
                )
                gb = torch.autograd.grad(
                    sum(v.square().sum() for v in right),
                    (x, expected.final_layer.weight),
                )
                for a, b in zip(ga, gb):
                    torch.testing.assert_close(a, b)
                self.assertIsNone(
                    torch.autograd.grad(left[1].sum(), x, allow_unused=True)[0]
                )

    def test_public_targets_decoding_and_loss(self) -> None:
        """Match COCO source codec while permitting arbitrary schemas."""
        probability = import_module("keypoints.postprocess.probability")
        losses = import_module("keypoints.losses.probability")
        sigmas = (
            0.026,
            0.025,
            0.025,
            0.035,
            0.035,
            0.079,
            0.079,
            0.072,
            0.072,
            0.062,
            0.062,
            0.107,
            0.107,
            0.087,
            0.087,
            0.089,
            0.089,
        )
        target_source = ROOT / "vendor/ProbPose/mmpose/codecs/utils/oks_map.py"
        encode = load_definitions(
            target_source,
            {"generate_probmaps"},
            {"np": np, "product": product},
        )["generate_probmaps"]
        coords = torch.rand(1, 17, 2) * 0.6 + 0.2
        known = torch.ones(1, 17, dtype=torch.bool)
        actual, weights = losses.oks_targets(
            coords, known, (64, 48), (256, 192), sigmas
        )
        scaled = (coords.numpy() * [192, 256] - 0.5) * [47 / 191, 63 / 255]
        expected, expected_weights = encode(
            (48, 64), scaled, known.numpy().astype(float), -1
        )
        np.testing.assert_allclose(actual[0].numpy(), expected, atol=3e-6)
        np.testing.assert_array_equal(
            weights.numpy(), expected_weights.astype(bool)
        )
        source = ROOT / (
            "vendor/ProbPose/mmpose/codecs/utils/post_processing.py"
        )
        original = load_definitions(
            source,
            {
                "_prepare_oks_kernels",
                "get_heatmap_expected_value",
                "_get_subpixel_maximums",
            },
            {"np": np, "convolve": convolve},
        )
        maps = torch.rand(1, 17, 64, 48)
        maps /= maps.sum((-2, -1), keepdim=True)
        xy, _ = original["get_heatmap_expected_value"](maps[0].numpy())
        decoded = probability.expected_oks_coordinates(
            maps, sigmas, (256, 192)
        )
        expected_xy = xy / [47, 63] + [0.5 / 192, 0.5 / 256]
        np.testing.assert_allclose(decoded[0].numpy(), expected_xy, atol=1e-6)
        source = ROOT / "vendor/ProbPose/mmpose/models/losses/heatmap_loss.py"
        klass = load_definitions(
            source, {"OKSHeatmapLoss"}, {"torch": torch, "nn": nn, "F": F}
        )["OKSHeatmapLoss"]
        maps.requires_grad_()
        a = losses.expected_oks_loss(maps, actual, weights)
        b = klass(use_target_weight=True, smoothing_weight=0.05)(
            maps, actual, weights, per_pixel=True
        ).mean()
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(
            torch.autograd.grad(a, maps)[0], torch.autograd.grad(b, maps)[0]
        )

    def test_public_attribute_losses(self) -> None:
        """Match all public ProbMapHead.loss terms, including calibration."""
        from functools import partial
        from types import SimpleNamespace

        port = import_module("keypoints.losses.probability")
        post = import_module("keypoints.postprocess.probability")
        sigmas = (
            0.026,
            0.025,
            0.025,
            0.035,
            0.035,
            0.079,
            0.079,
            0.072,
            0.072,
            0.062,
            0.062,
            0.107,
            0.107,
            0.087,
            0.087,
            0.089,
            0.089,
        )
        namespace = {
            "torch": torch,
            "nn": nn,
            "np": np,
            "F": F,
            "BaseHead": nn.Module,
            "to_numpy": lambda x: (
                x.detach().numpy() if isinstance(x, torch.Tensor) else x
            ),
        }
        source = ROOT / (
            "vendor/ProbPose/mmpose/models/heads/hybrid_heads/probmap_head.py"
        )
        load_definitions(source, {"ProbMapHead", "compute_oks"}, namespace)
        klass = namespace["ProbMapHead"]
        original = klass.__new__(klass)
        nn.Module.__init__(original)
        original.freeze_error = True
        original.freeze_oks = False
        original.learn_heatmaps_from_zeros = False
        source = ROOT / "vendor/ProbPose/mmpose/codecs/argmax_probmap.py"
        codec = load_definitions(
            source,
            {"ArgMaxProbMap"},
            {
                "np": np,
                "BaseKeypointCodec": object,
                "get_heatmap_maximum": post.get_heatmap_maximum,
                "refine_keypoints_dark_udp": post.refine_keypoints_dark_udp,
            },
        )["ArgMaxProbMap"]
        original.fast_decoder = codec((192, 256), (48, 64), sigma=-1)
        source = ROOT / "vendor/ProbPose/mmpose/models/losses/heatmap_loss.py"
        heatmap_loss = load_definitions(source, {"OKSHeatmapLoss"}, namespace)[
            "OKSHeatmapLoss"
        ]
        original.keypoint_loss_module = heatmap_loss(
            use_target_weight=True, smoothing_weight=0.05
        )
        source = ROOT / (
            "vendor/ProbPose/mmpose/models/losses/classification_loss.py"
        )
        bce = load_definitions(
            source, {"BCELoss"}, {**namespace, "partial": partial}
        )["BCELoss"]
        original.probability_loss_module = bce(
            use_target_weight=True, use_sigmoid=True
        )
        original.visibility_loss_module = bce(
            use_target_weight=True, use_sigmoid=True
        )
        source = ROOT / (
            "vendor/ProbPose/mmpose/models/losses/regression_loss.py"
        )
        regression = load_definitions(
            source, {"MSELoss", "L1LogLoss"}, namespace
        )
        original.oks_loss_module = regression["MSELoss"](
            use_target_weight=True
        )
        original.error_loss_module = regression["L1LogLoss"](
            use_target_weight=True
        )
        coords = torch.rand(2, 17, 2) * 0.5 + 0.25
        known = torch.ones(2, 17, dtype=torch.bool)
        visible = torch.rand(2, 17) > 0.5
        target, weights = port.oks_targets(
            coords, known, (64, 48), (256, 192), sigmas
        )
        logits = torch.randn_like(target, requires_grad=True)
        maps = logits.flatten(2).softmax(-1).reshape_as(logits)
        attrs = [torch.rand(2, 17, requires_grad=True) for _ in range(4)]
        original.forward = lambda _: (
            maps,
            *(a[..., None, None] for a in attrs),
        )
        samples = [
            SimpleNamespace(
                gt_fields=SimpleNamespace(heatmaps=target[i]),
                gt_instances=SimpleNamespace(
                    in_image=known[i : i + 1].numpy(),
                    keypoints_visible=known[i : i + 1].numpy(),
                    keypoints_visibility=visible[i : i + 1].numpy(),
                ),
                gt_instance_labels=SimpleNamespace(
                    keypoint_weights=weights[i : i + 1]
                ),
            )
            for i in range(2)
        ]
        expected = original.loss((), samples, {"compute_acc": False})
        actual = port.ProbabilityMapLoss((256, 192), sigmas)(
            {
                "probabilities": maps,
                "reference_outputs": dict(
                    zip(("presence", "visibility", "quality", "error"), attrs)
                ),
            },
            {
                "coordinates": coords,
                "known": known,
                "inside": known,
                "visible": visible,
            },
        )
        names = {
            "point": "loss_kpt",
            "presence": "loss_probability",
            "visibility": "loss_visibility",
            "quality": "loss_oks",
            "error": "loss_error",
        }
        for a, b in names.items():
            torch.testing.assert_close(
                actual[a], expected[b], atol=1e-6, rtol=1e-5
            )
        ga = torch.autograd.grad(
            actual["total"], (logits, *attrs), retain_graph=True
        )
        gb = torch.autograd.grad(sum(expected.values()), (logits, *attrs))
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
