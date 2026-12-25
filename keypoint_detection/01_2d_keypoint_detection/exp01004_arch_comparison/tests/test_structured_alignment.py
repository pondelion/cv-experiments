"""Direct parity for public RwSa contour smoothing and sampled task loss."""

from __future__ import annotations

import unittest
from importlib import import_module

import numpy as np
import torch
import torchvision.transforms as T
from reference_loader import load_definitions
from test_components import TASK
from torch import nn
from torch.nn import functional as F

ROOT = TASK.parents[1]


class StructuredAlignmentTests(unittest.TestCase):
    """Use public label smoothing and Monte Carlo RNG as the reference."""

    def test_public_smoothing_loss_and_gradient(self) -> None:
        """Match the configured radial margin and ten sampled score terms."""
        namespace = {
            "torch": torch,
            "nn": nn,
            "F": F,
            "T": T,
            "np": np,
            "Variable": lambda x: x,
        }
        base = ROOT / "vendor/regression-without-softarg/trainers/losses"
        load_definitions(
            base / "utils.py",
            {
                "make_grid",
                "one_hot_2d",
                "unbiased_weighted_covariance",
                "expand_two_dimensions_at_end",
                "OneHotMask",
            },
            namespace,
        )
        load_definitions(
            base / "smoothL1Loss.py", {"MySmoothL1Loss"}, namespace
        )
        load_definitions(base / "taskLoss.py", {"TaskLoss"}, namespace)
        expected = namespace["TaskLoss"](
            delta=3, eps=1, alpha=1, cov=0.01, gamma=0.01, dist="smoothl1"
        )
        port = import_module("keypoints.losses.structured.smoothing")
        objective = import_module("keypoints.losses.structured.objective")
        labels = torch.tensor([[[-0.1, 0.2], [0.3, 0.1]]])
        edge = torch.zeros(1, 1, 64, 48)
        edge[:, :, 20:45, 15:33] = 1
        a = port.label_smooth_mask(edge[:, 0], labels)
        b = expected.window_gen.label_smooth_mask(edge[:, 0], labels)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        logits = torch.randn(1, 2, 64, 48, requires_grad=True)
        torch.manual_seed(42)
        actual = objective.task_loss(
            logits, labels, edge[:, 0], torch.ones(1, 2, dtype=torch.bool)
        )
        torch.manual_seed(42)
        reference = expected(logits, labels, edge)
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits)[0],
            torch.autograd.grad(reference, logits)[0],
        )

    def test_unknown_labels_and_tiny_grids(self) -> None:
        """Guard empty labels and degenerate covariance."""
        objective = import_module("keypoints.losses.structured.objective")
        criterion = objective.StructuredHeatmapLoss(input_size=(32, 32))
        scores = torch.randn(1, 3, 8, 8, requires_grad=True)
        batch = {
            "coordinates": torch.zeros(1, 3, 2),
            "known": torch.zeros(1, 3, dtype=torch.bool),
            "inside": torch.ones(1, 3, dtype=torch.bool),
        }
        value = criterion({"heatmaps": scores}, batch)["total"]
        value.backward()
        self.assertEqual(value.item(), 0)
        self.assertEqual(scores.grad.abs().sum().item(), 0)
