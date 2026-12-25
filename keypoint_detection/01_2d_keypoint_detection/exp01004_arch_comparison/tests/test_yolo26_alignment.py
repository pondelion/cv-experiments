"""Own YOLO26 neck/head/loss versus the official code (vendor) on the same weights and inputs."""

from __future__ import annotations

import copy
import json
import logging
import math
import unittest
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from einops import rearrange
from reference_loader import load_definitions
from test_components import TASK
from test_methods import instance_batch
from torch import nn
from torch.nn import functional as F

ROOT = TASK.parents[1]


def original_namespace() -> dict:
    """Load pinned original computational classes without package machinery.

    Returns:
        Original layers, geometry, matching and loss definitions.
    """
    source = ROOT / "vendor/ultralytics/ultralytics"
    namespace = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "np": np,
        "math": math,
        "copy": copy,
        "LOGGER": logging.getLogger(__name__),
        "TORCH_1_11": True,
    }
    for path, names in (
        ("nn/modules/conv.py", {"Conv", "DWConv", "autopad"}),
        (
            "nn/modules/block.py",
            {
                "DFL",
                "SPPF",
                "C2f",
                "C3",
                "Bottleneck",
                "C3k2",
                "C3k",
                "Attention",
                "PSABlock",
                "C2PSA",
                "RealNVP",
            },
        ),
        ("utils/ops.py", {"empty_like", "xywh2xyxy", "xyxy2xywh"}),
        ("utils/metrics.py", {"bbox_iou"}),
        (
            "utils/tal.py",
            {
                "TaskAlignedAssigner",
                "PoseTaskAlignedAssigner",
                "make_anchors",
                "dist2bbox",
                "bbox2dist",
            },
        ),
        ("nn/modules/head.py", {"Detect", "Pose", "Pose26"}),
        (
            "utils/loss.py",
            {
                "DFLoss",
                "BboxLoss",
                "RLELoss",
                "KeypointLoss",
                "v8DetectionLoss",
                "v8PoseLoss",
                "PoseLoss26",
                "E2ELoss",
            },
        ),
    ):
        load_definitions(source / path, names, namespace)
    return namespace


def copy_by_order(source: nn.Module, target: nn.Module) -> None:
    """Copy a state dict between modules registered in the same order.

    Args:
        source: Module providing values.
        target: Module receiving them (names may differ, shapes must match).
    """
    values = list(source.state_dict().values())
    keys = list(target.state_dict())
    assert len(values) == len(keys)
    target.load_state_dict(dict(zip(keys, values)))


def load_reference_head(head: nn.Module, reference: nn.Module) -> None:
    """Load an official Pose26 head's weights into the own head.

    Args:
        head: Own :class:`Pose26Head`.
        reference: Official ``Pose26``.
    """
    state = dict(reference.state_dict())
    import_module("keypoints.models.yolo26.head").rename_reference_keys(state)
    head.load_state_dict(state)


def reference_layout(raw: dict) -> dict:
    """Own raw branch outputs in the official (B, C, A) layout.

    Args:
        raw: Own branch output.

    Returns:
        boxes, scores, kpts, kpts_sigma as the official head returns them.
    """
    return {
        "boxes": rearrange(raw["boxes"], "b a c -> b c a"),
        "scores": rearrange(raw["scores"], "b a -> b 1 a"),
        "kpts": rearrange(raw["points"], "b a k c -> b (k c) a"),
        "kpts_sigma": rearrange(raw["scales"], "b a k c -> b (k c) a"),
    }


def reference_batch(batch: dict, size: tuple[int, int]) -> dict:
    """Common targets in the official flat label format.

    Args:
        batch: Common padded targets.
        size: (height, width).

    Returns:
        batch_idx, cls, bboxes (normalized centers/sizes), keypoints
        (normalized pixel-index positions + visibility 0/1/2).
    """
    keep = batch["instance_valid"]
    xy = batch["coordinates"][keep] - torch.tensor([0.5 / size[1], 0.5 / size[0]])
    known = batch["known"][keep] & batch["inside"][keep]
    xy = torch.where(known[..., None], xy, 0.0)
    visibility = torch.where(batch["visible"][keep], 2, 1) * known
    return {
        "batch_idx": keep.nonzero(as_tuple=True)[0],
        "cls": xy.new_zeros(int(keep.sum()), 1),
        "bboxes": batch["boxes"][keep],
        "keypoints": torch.cat([xy, visibility[..., None].float()], -1),
    }


class Yolo26AlignmentTests(unittest.TestCase):
    """Compare the own neck/head/loss with the official YAML graph and loss."""

    def test_yaml_neck_head_outputs_and_gradients(self) -> None:
        """Keep l-scale depth, attention and dual-branch operations."""
        public = original_namespace()
        channels, width, points = (16, 24, 32), 16, 3
        actual_neck = import_module("keypoints.models.yolo26.neck").Yolo26Neck(channels, width)
        actual_head = import_module("keypoints.models.yolo26.head").Pose26Head(actual_neck.channels, points)
        config = {
            "schema": {"names": ["a", "b", "c"]},
            "backbone": "injected",
            "pretrained": False,
            "official": {"backbone_features": {"channels": list(channels), "indices": [2, 3, 4]}},
        }
        original = yaml.safe_load(
            (ROOT / "vendor/ultralytics/ultralytics/cfg/models/26/yolo26-pose.yaml").read_text()
        )
        graph = import_module("keypoints.integrations.ultralytics.configuration").model_definition(config, original)
        definition = graph["backbone"] + graph["head"]
        layers = {}
        output_channels = {0: channels}
        weighted_names = {
            4: "sppf", 5: "psa", 8: "top_middle", 11: "top_fine",
            12: "down_fine", 14: "bottom_middle", 15: "down_middle", 17: "bottom_coarse",
        }
        for index, (origin, repeats, kind, args) in enumerate(definition):
            if index == 0:
                continue
            if kind == "Index":
                output_channels[index] = channels[args[1]]
                continue
            incoming = [
                output_channels[index - 1 if item == -1 else item]
                for item in (origin if isinstance(origin, list) else [origin])
            ]
            if kind == "Concat":
                output_channels[index] = sum(incoming)
                continue
            if kind == "nn.Upsample":
                layers[index] = nn.Upsample(*(None if arg == "None" else arg for arg in args))
                output_channels[index] = incoming[0]
                continue
            if kind == "Pose26":
                layers[index] = public[kind](nc=1, kpt_shape=[points, 3], reg_max=1, end2end=True, ch=incoming)
                layers[index].stride = torch.tensor([8.0, 16.0, 32.0])
                load_reference_head(actual_head, layers[index])
                continue
            # Public l-scale depth=1.0, max_channels=512. Only width is reduced
            # for this synthetic CPU fixture, exactly as the YAML parser does.
            outgoing = math.ceil(min(args[0], 512) * (width / 256) / 8) * 8
            tail = args[1:]
            if kind in ("C2PSA", "C3k2"):
                tail = [repeats, *tail]
            layers[index] = public[kind](incoming[0], outgoing, *tail)
            copy_by_order(layers[index], getattr(actual_neck, weighted_names[index]))
            output_channels[index] = outgoing
        # float64 so that only logic differences (not float32 rounding of a
        # different but equivalent operation order) can fail the comparison.
        for module in (*layers.values(), actual_neck, actual_head):
            module.double()
        features = [
            torch.randn(2, c, 8 // (2**i), 8 // (2**i), dtype=torch.float64, requires_grad=True)
            for i, c in enumerate(channels)
        ]
        values = {0: features}
        for index, (origin, _, kind, args) in enumerate(definition[1:], start=1):
            inputs = [
                values[index - 1 if item == -1 else item]
                for item in (origin if isinstance(origin, list) else [origin])
            ]
            if kind == "Index":
                value = values[0][args[1]]
            elif kind == "Concat":
                value = torch.cat(inputs, 1)
            else:
                value = layers[index](inputs if kind == "Pose26" else inputs[0])
            values[index] = value
        expected = values[len(definition) - 1]
        output = actual_head(actual_neck(features))
        actual = {
            "one2many": reference_layout(output["one_to_many"]),
            "one2one": reference_layout(output["one_to_one"]),
        }
        for branch in ("one2many", "one2one"):
            for key in ("boxes", "scores", "kpts", "kpts_sigma"):
                torch.testing.assert_close(actual[branch][key], expected[branch][key])

        def objective(output: dict) -> torch.Tensor:
            return sum(
                branch[key].square().sum()
                for branch in (output["one2many"], output["one2one"])
                for key in ("boxes", "scores", "kpts", "kpts_sigma")
            )

        ga = torch.autograd.grad(objective(actual), features)
        gb = torch.autograd.grad(objective(expected), features)
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b)

    def test_public_loss_and_gradients(self) -> None:
        """Match all losses for generic and COCO-schema point counts."""
        for points in (3, 17):
            with self.subTest(points=points):
                self.check_loss(points)

    def check_loss(self, points: int) -> None:
        """Match the official assignment, all losses and the branch mixing."""
        public = original_namespace()
        model = import_module("test_methods").tiny_model("yolo26", points)
        output = model(torch.randn(2, 3, 64, 64))
        head = output["reference_outputs"]
        config = json.loads((TASK / "exp01004_arch_comparison/configs/yolo26.json").read_text())
        sigmas = tuple(config["schema"]["sigmas"]) if points == 17 else (1 / points,) * points
        weights = tuple(config["schema"]["rle_weights"]) if points == 17 else (1.0,) * points
        public["RLE_WEIGHT"] = np.array(config["schema"]["rle_weights"], dtype=np.float32)
        # Official flow with the own flow's weights (official registers s before t).
        flow = public["RealNVP"]()
        own = model.head.flow
        flow.load_state_dict(
            {**flow.state_dict(), "mask": own.masks}
            | {f"s.{k}": v for k, v in own.scales.state_dict().items()}
            | {f"t.{k}": v for k, v in own.translations.state_dict().items()}
        )
        reference_head = SimpleNamespace(
            nc=1, reg_max=1, kpt_shape=[points, 3], stride=torch.tensor([8.0, 16.0, 32.0]), flow_model=flow
        )
        proxy = SimpleNamespace(
            parameters=model.parameters,
            model=[reference_head],
            args=SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, pose=12.0, kobj=1.0, rle=1.0, epochs=100),
            kpt_oks_sigmas=sigmas,
        )
        expected = public["E2ELoss"](proxy, loss_fn=public["PoseLoss26"])
        expected.o2m = expected.decay(49.5)
        expected.o2o = 1 - expected.o2m
        criterion = import_module("keypoints.losses.yolo").YoloPoseLoss((64, 64), sigmas, weights)
        criterion.set_progress(0.5)
        batch = instance_batch(points)
        actual = criterion(output, batch)
        feats = [torch.zeros(2, 1, 64 // s, 64 // s) for s in (8, 16, 32)]
        predictions = {
            branch: {**reference_layout(head[name]), "feats": feats}
            for branch, name in (("one2many", "one_to_many"), ("one2one", "one_to_one"))
        }
        reference, _ = expected(predictions, reference_batch(batch, (64, 64)))
        torch.testing.assert_close(actual["total"], reference.sum())
        parameters = [
            model.head.one_to_many.box[0][-1].weight,
            model.head.one_to_many.point[0].weight,
            model.head.one_to_one.point[0].weight,
        ]
        ga = torch.autograd.grad(actual["total"], [*parameters, own.scales[0][0].weight], retain_graph=True)
        gb = torch.autograd.grad(reference.sum(), [*parameters, flow.s[0][0].weight])
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
