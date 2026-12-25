"""Verify ED-Pose execution optimizations and resumable checkpoint state."""

from __future__ import annotations

import random
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from reference_loader import load_definitions
from test_components import TASK
from torch import nn


class EDPoseEfficiencyTests(unittest.TestCase):
    """Preserve public masks and the existing experiment when resuming."""

    def test_vectorized_masks_match_public_denoising(self) -> None:
        """Compare all mask bits and DN targets for mixed object counts."""
        source = TASK.parents[1] / "vendor/ED-Pose/models/edpose/edpose.py"
        misc = TASK.parents[1] / "vendor/ED-Pose/util/misc.py"
        inverse = load_definitions(misc, {"inverse_sigmoid"}, {"torch": torch})[
            "inverse_sigmoid"
        ]
        original = load_definitions(
            source,
            {"EDPose"},
            {"torch": torch, "nn": nn, "inverse_sigmoid": inverse},
        )["EDPose"]
        own = import_module("keypoints.models.edpose.denoising").denoising_queries
        holder = SimpleNamespace(
            training=True,
            num_group=3,
            num_body_points=3,
            nheads=2,
            dn_number=6,
            dn_box_noise_scale=0.4,
            dn_label_noise_ratio=0.5,
            dn_batch_gt_fuse=False,
            num_classes=1,
            dn_labelbook_size=1,
            num_queries=8,
            dn_attn_mask_type_list=["group2group"],
            label_enc=nn.Embedding(2, 8),
        )
        targets = [
            {
                "boxes": torch.rand(count, 4),
                "labels": torch.zeros(count, dtype=torch.long),
                "keypoints": torch.rand(count, 9),
            }
            for count in (1, 3, 0)
        ]
        for training in (True, False):
            holder.training = training
            torch.manual_seed(42)
            expected = original.prepare_for_dn2(holder, targets)
            torch.manual_seed(42)
            actual = own(holder, targets)
            for a, b in zip(actual[:4], expected[:4]):
                if a is None:
                    self.assertIsNone(b)
                else:
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
            if training:
                for key in ("known_bboxs", "known_labels", "known_keypoints"):
                    torch.testing.assert_close(
                        actual[4][key], expected[4][key], atol=0, rtol=0
                    )

    def test_resume_preserves_rng_and_rejects_different_conditions(
        self,
    ) -> None:
        """Keep weights-only loading and reject changed conditions."""
        checkpoints = import_module("keypoints.engine.checkpoint")
        resume = import_module("keypoints.engine.resume")
        model = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
        config = {"model": "instances", "epochs": 100, "seed": 42}
        generator = torch.Generator().manual_seed(42)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "last.pt"
            checkpoints.save_checkpoint(
                path,
                model,
                optimizer,
                scheduler,
                config,
                {},
                1,
                0.1,
                loader_generator=generator,
            )
            state = torch.load(path, weights_only=True)
            expected = (random.random(), np.random.rand(), torch.rand(2))
            resume.restore_rng(state["rng"])
            actual = (random.random(), np.random.rand(), torch.rand(2))
            self.assertEqual(actual[0], expected[0])
            self.assertEqual(actual[1], expected[1])
            torch.testing.assert_close(actual[2], expected[2])
            self.assertEqual(
                resume.read_resume(
                    path, output, {**config, "batch_size": 32}, {}
                )["epoch"],
                1,
            )
            with self.assertRaises(ValueError):
                resume.read_resume(path, output, {**config, "seed": 43}, {})
