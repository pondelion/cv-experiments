"""Check DKD extraction and gradients against pinned ALIKED source on CPU."""

from __future__ import annotations

import importlib.util
import unittest
from importlib import import_module

import torch
from test_components import TASK

DKD = import_module("keypoints.postprocess.dkd").DifferentiableKeypointDetector


class DKDTests(unittest.TestCase):
    """Cover multiple peaks, empty maps, mode selection and local gradients."""

    def test_output_and_gradients_match_official(self) -> None:
        """Compare all three outputs and map gradients in both modes."""
        path = TASK.parents[1] / "vendor/ALIKED/nets/soft_detect.py"
        spec = importlib.util.spec_from_file_location("aliked_reference", path)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        generator = torch.Generator().manual_seed(123)
        for top_k, threshold in ((4, 0.2), (0, 0.2), (0, 2.0), (0, 0.0)):
            with self.subTest(top_k=top_k, threshold=threshold):
                source = torch.rand(2, 1, 13, 15, generator=generator)
                actual_map = source.clone().requires_grad_()
                expected_map = source.clone().requires_grad_()
                actual = DKD(
                    top_k=top_k, score_threshold=threshold, max_points=5
                )(actual_map)
                expected = reference.DKD(
                    top_k=top_k, scores_th=threshold, n_limit=5
                )(expected_map)
                actual_total = actual_map.sum() * 0
                expected_total = expected_map.sum() * 0
                for i in range(2):
                    # Convert upstream corners to the common pixel convention.
                    pixels = (expected[0][i] + 1) / 2
                    pixels = pixels * source.new_tensor([14, 12])
                    normalized = (pixels + 0.5) / source.new_tensor([15, 13])
                    converted = (normalized, expected[1][i], expected[2][i])
                    for actual_list, expected_value in zip(actual, converted):
                        torch.testing.assert_close(
                            actual_list[i],
                            expected_value,
                            atol=1e-6,
                            rtol=1e-5,
                        )
                        actual_total = actual_total + actual_list[i].sum()
                        expected_total = expected_total + expected_value.sum()
                actual_total.backward()
                expected_total.backward()
                torch.testing.assert_close(
                    actual_map.grad, expected_map.grad, atol=2e-5, rtol=2e-5
                )

    def test_empty_map_and_independent_local_peaks(self) -> None:
        """Keep separated peaks distinct and support zero selected points."""
        detector = DKD(score_threshold=0.2)
        empty, scores, dispersity = detector(torch.zeros(1, 1, 15, 15))
        self.assertEqual(empty[0].shape, (0, 2))
        self.assertEqual(scores[0].numel(), 0)
        self.assertEqual(dispersity[0].numel(), 0)
        image = torch.zeros(1, 1, 15, 15)
        image[0, 0, 4, 4] = 0.9
        image[0, 0, 10, 10] = 0.8
        image.requires_grad_()
        points, _, _ = detector(image)
        self.assertEqual(points[0].shape, (2, 2))
        points[0].sum().backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertGreater(image.grad.abs().sum().item(), 0)
