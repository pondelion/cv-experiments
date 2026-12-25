"""Mechanism checks for the explicitly paper-only TRS implementation."""

from __future__ import annotations

import unittest
from importlib import import_module

import torch
from test_components import build_loss, synthetic_batch
from test_methods import tiny_model


class TRSPaperTests(unittest.TestCase):
    """Check paper equations, patch means and mixed label streams."""

    def test_mix_averages_same_image_patches(self) -> None:
        """Paste their shared mean into all selected keypoint neighborhoods."""
        mix = import_module("keypoints.models.teacher_reviewer").keypoint_mix
        image = torch.zeros(2, 3, 16, 16)
        image[0, :, :4, :4] = 2
        image[0, :, 12:, 12:] = 6
        image[1] = 100
        points = torch.tensor([[[0.125, 0.125], [0.875, 0.875]]] * 2)
        output = mix(image, points, count=2, patch_size=4)
        torch.testing.assert_close(
            output[0, :, :4, :4], torch.full((3, 4, 4), 4.0)
        )
        torch.testing.assert_close(
            output[0, :, 12:, 12:], torch.full((3, 4, 4), 4.0)
        )
        torch.testing.assert_close(output[1], image[1])

    def test_two_stream_batches_cover_hidden_examples(self) -> None:
        """Use both streams without introducing additional experiment seeds."""
        sampler = import_module(
            "keypoints.data.sampling"
        ).MixedLabelBatchSampler([0, 1], list(range(2, 11)), 4, 2, 42)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        hidden = []
        for batch in batches:
            self.assertEqual(sum(index < 2 for index in batch), 2)
            hidden.extend(index for index in batch if index >= 2)
        self.assertEqual(sorted(hidden), list(range(2, 11)))
        self.assertEqual(
            batches,
            list(
                import_module(
                    "keypoints.data.sampling"
                ).MixedLabelBatchSampler([0, 1], list(range(2, 11)), 4, 2, 42)
            ),
        )

    def test_paper_loss_has_both_student_levels_and_reviewers(self) -> None:
        """Verify Eq9--12 coefficients and stop-gradient teacher targets."""
        model = tiny_model("teacher_reviewer")
        batch = synthetic_batch(3)
        batch["known"][1] = False
        batch["labeled"][1] = False
        output = model(torch.randn(2, 3, 64, 64))
        criterion = build_loss("teacher_reviewer", (64, 64))
        losses = criterion(output, batch)
        torch.testing.assert_close(
            losses["total"], 0.5 * losses["supervised"] + losses["consistency"]
        )
        output["teacher_heatmaps"].requires_grad_()
        output["reviewer_heatmaps"].requires_grad_()
        consistency = criterion(output, batch)["consistency"]
        gradients = torch.autograd.grad(
            consistency,
            (output["teacher_heatmaps"], output["reviewer_heatmaps"]),
            allow_unused=True,
        )
        self.assertEqual(gradients, (None, None))
        losses["total"].backward()
        self.assertTrue(
            all(
                any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in network.parameters()
                )
                for network in [*model.students, *model.reviewers]
            )
        )
