"""Own ED-Pose versus the official code (vendor) on the same weights, inputs, and random state."""

from __future__ import annotations

import ast
import copy
import math
import random
import unittest
import warnings
from importlib import import_module
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import torch
import torchvision
from reference_loader import load_definitions
from scipy.optimize import linear_sum_assignment
from test_components import TASK, TinyBackbone
from test_methods import instance_batch, tiny_model
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = TASK.parents[1]
SOURCE = ROOT / "vendor/ED-Pose"
HEADS = ("bbox_embed", "class_embed", "pose_embed", "pose_hw_embed")


def definitions(path: object, namespace: dict) -> dict:
    """Load all top-level functions and classes of an official file.

    Args:
        path: Official Python source path.
        namespace: Dependencies of the definitions.

    Returns:
        The namespace with the definitions added.
    """
    names = {
        n.name
        for n in ast.parse(path.read_text()).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    }
    return load_definitions(path, names, namespace)


class Joiner(nn.Module):
    """Official-format backbone: padded images in, masked maps and sine positions out."""

    def __init__(self, extractor: nn.Module, position: nn.Module, channels: list[int], nested: type):
        """Store the parts.

        Args:
            extractor: Feature extractor (last three maps used).
            position: Official sine position embedding.
            channels: Channels of the three maps.
            nested: Official NestedTensor class.
        """
        super().__init__()
        self.extractor, self.position, self.num_channels, self.nested = extractor, position, channels, nested

    def __getitem__(self, index: int) -> nn.Module:
        """The official model reads ``backbone[1]`` as the position embedding."""
        return self.position

    def forward(self, samples: object) -> tuple[list, list]:
        """Return masked maps and their positions."""
        features, positions = [], []
        for x in self.extractor(samples.tensors)[-3:]:
            mask = F.interpolate(samples.mask[None].float(), x.shape[-2:]).bool()[0]
            features.append(self.nested(x, mask))
            positions.append(self.position(features[-1]).to(x.dtype))
        return features, positions


def official(points: int, queries: int, backbone: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Build the official ED-Pose model and criterion with its own configuration file.

    Only the point count, query count, single person class, and the backbone
    are set here; everything else comes from ``config/edpose.cfg.py``.

    Args:
        points: Keypoints K.
        queries: Person queries.
        backbone: Feature extractor.

    Returns:
        Official model and criterion.
    """
    settings: dict = {}
    for name in ("coco_transformer.py", "edpose.cfg.py"):
        exec((SOURCE / "config" / name).read_text(), {}, settings)
    settings.update(
        num_classes=1, num_body_points=points, num_queries=queries, num_group=min(100, queries), device="cpu"
    )
    args = SimpleNamespace(**settings)
    namespace = {
        "torch": torch, "Tensor": Tensor, "nn": nn, "F": F, "np": np, "copy": copy, "math": math,
        "random": random, "warnings": warnings, "List": List, "Optional": Optional, "torchvision": torchvision,
        "dist": torch.distributed, "constant_": nn.init.constant_, "xavier_uniform_": nn.init.xavier_uniform_,
        "linear_sum_assignment": linear_sum_assignment, "nms": torchvision.ops.nms,
    }
    load_definitions(
        SOURCE / "util/misc.py",
        {"NestedTensor", "nested_tensor_from_tensor_list", "_max_by_axis", "accuracy", "get_world_size",
         "is_dist_avail_and_initialized", "interpolate", "inverse_sigmoid"},
        namespace,
    )
    box_ops = definitions(SOURCE / "util/box_ops.py", {"torch": torch, "box_area": torchvision.ops.box_area})
    namespace["box_ops"] = SimpleNamespace(**box_ops)
    namespace.update({name: box_ops[name] for name in ("box_cxcywh_to_xyxy", "generalized_box_iou")})
    definitions(SOURCE / "util/keypoint_ops.py", namespace)
    core = load_definitions(
        SOURCE / "models/edpose/ops/functions/ms_deform_attn_func.py", {"ms_deform_attn_core_pytorch"}, namespace
    )["ms_deform_attn_core_pytorch"]
    # Official PyTorch reference of the CUDA kernel.
    namespace["MSDeformAttnFunction"] = SimpleNamespace(
        apply=lambda value, shapes, starts, locations, weights, step: core(value, shapes, locations, weights)
    )
    for name in ("position_encoding.py", "ops/modules/ms_deform_attn.py", "utils.py", "transformer_deformable.py",
                 "transformer.py", "matcher.py", "criterion.py"):
        definitions(SOURCE / "models/edpose" / name, namespace)
    load_definitions(SOURCE / "models/edpose/edpose.py", {"EDPose", "build_edpose"}, namespace)
    position = namespace["PositionEmbeddingSineHW"](
        args.hidden_dim // 2, args.pe_temperatureH, args.pe_temperatureW, normalize=True
    )
    namespace["build_backbone"] = lambda _: Joiner(backbone, position, [16, 24, 32], namespace["NestedTensor"])
    namespace["PostProcess"] = lambda **_: None
    model, criterion, _ = namespace["build_edpose"](args)
    return model, criterion


def official_state(state: dict) -> dict:
    """Own state dict -> official names (wrapped backbone, heads also under the decoder).

    Args:
        state: Own state dict.

    Returns:
        Official state dict.
    """
    result = {}
    for key, value in state.items():
        result[key.replace("backbone.", "backbone.extractor.", 1) if key.startswith("backbone.") else key] = value
        if key.startswith(HEADS):
            result["transformer.decoder." + key] = value
    return result


class EDPoseAlignmentTests(unittest.TestCase):
    """Compare the own ED-Pose with the official model and criterion."""

    def setUp(self) -> None:
        """Build both models on the same weights."""
        torch.manual_seed(0)
        model = import_module("keypoints.models.edpose.model")
        self.targets = model.instance_targets
        self.actual = model.EDPoseKeypointModel(TinyBackbone(), (8, 16, 24, 32), 17, 256, queries=4, input_size=(64, 64))
        with torch.no_grad():  # zero-initialized heads would make points and boxes trivial
            for name, p in self.actual.named_parameters():
                if name.endswith("layers.2.weight"):
                    p.add_(torch.randn_like(p) * 0.02)
        self.expected, self.criterion = official(17, 4, copy.deepcopy(self.actual.backbone))
        self.expected.load_state_dict(official_state(self.actual.state_dict()))
        self.images = torch.randn(2, 3, 64, 64)

    def test_reference_attention_outputs_and_gradients(self) -> None:
        """Compare the sampling core with the official PyTorch reference."""
        original = load_definitions(
            SOURCE / "models/edpose/ops/functions/ms_deform_attn_func.py",
            {"ms_deform_attn_core_pytorch"},
            {"torch": torch, "F": F},
        )["ms_deform_attn_core_pytorch"]
        sample = import_module("keypoints.models.edpose.layers").sample_levels
        value = torch.randn(1, 5, 2, 4, dtype=torch.float64, requires_grad=True)
        locations = torch.rand(1, 3, 2, 2, 2, 2, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(1, 3, 2, 2, 2, dtype=torch.float64).softmax(-1).requires_grad_()
        actual = sample(value, [(2, 2), (1, 1)], locations, weights)
        expected = original(value, torch.tensor([[2, 2], [1, 1]]), locations, weights)
        torch.testing.assert_close(actual, expected)
        inputs = (value, locations, weights)
        for a, b in zip(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)):
            torch.testing.assert_close(a, b)

    def test_full_public_architecture_inference_and_gradient(self) -> None:
        """Match all inference outputs and a keypoint-head gradient."""
        self.actual.eval()
        self.expected.eval()
        prediction = self.actual.reference_forward(self.images, None)
        expected = self.expected(self.images, [{"boxes": torch.empty(0, 4)} for _ in self.images])
        keys = ("pred_logits", "pred_boxes", "pred_keypoints")
        for key in keys:
            torch.testing.assert_close(prediction[key], expected[key])
        left = sum(prediction[key].square().sum() for key in keys)
        right = sum(expected[key].square().sum() for key in keys)
        torch.testing.assert_close(
            torch.autograd.grad(left, self.actual.pose_embed[-2].layers[-1].weight)[0],
            torch.autograd.grad(right, self.expected.pose_embed[-2].layers[-1].weight)[0],
        )

    def test_training_outputs_and_losses(self) -> None:
        """Match training outputs (with the same denoising noise) and every loss term."""
        self.actual.train()
        self.expected.train()
        batch = instance_batch(17)
        targets = self.targets(batch, (64, 64))
        self.actual.set_training_targets(batch)
        torch.manual_seed(7)
        output = self.actual(self.images)
        torch.manual_seed(7)
        expected = self.expected(self.images, targets)
        prediction = output["reference_outputs"]
        for key in ("pred_logits", "pred_boxes", "pred_keypoints", "dn_bbox_pred", "dn_class_pred"):
            torch.testing.assert_close(prediction[key], expected[key])
        for actual_stage, expected_stage in zip(prediction["aux_outputs"], expected["aux_outputs"]):
            torch.testing.assert_close(actual_stage["pred_boxes"], expected_stage["pred_boxes"])
        torch.testing.assert_close(prediction["interm_outputs"]["pred_boxes"], expected["interm_outputs"]["pred_boxes"])
        sigmas = tuple(np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10)
        actual = import_module("keypoints.losses.edpose").EDPoseLoss((64, 64), sigmas)(output, batch)
        reference = self.criterion(expected, targets)
        weights = self.criterion.weight_dict
        total = sum(value * weights[key] for key, value in reference.items() if key in weights)
        torch.testing.assert_close(actual["total"], total)
        for key, value in reference.items():
            torch.testing.assert_close(torch.as_tensor(actual[key]).float(), torch.as_tensor(value).float(), msg=key)
        parameter = (self.actual.pose_embed[0].layers[-1].weight, self.expected.pose_embed[0].layers[-1].weight)
        # float32 sums over ~70 terms in a different order: allow 1e-4 relative.
        torch.testing.assert_close(
            torch.autograd.grad(actual["total"], parameter[0])[0],
            torch.autograd.grad(total, parameter[1])[0],
            rtol=1e-4, atol=1e-4,
        )

    def test_training_denoising_keeps_positive_and_negative_images(self) -> None:
        """Keep denoising labels and all training gradients active."""
        model = tiny_model("instances")
        batch = instance_batch()
        model.set_training_targets(batch)
        output = model(torch.randn(2, 3, 64, 64))
        loss = import_module("keypoints.losses.edpose").EDPoseLoss((64, 64))(output, batch)
        for key in ("dn_loss_ce", "dn_loss_bbox", "dn_loss_giou"):
            self.assertIn(key, loss)
        self.assertTrue(torch.isfinite(loss["total"]))
        loss["total"].backward()
        self.assertGreater(model.box_head.weight.grad.abs().sum().item(), 0)
