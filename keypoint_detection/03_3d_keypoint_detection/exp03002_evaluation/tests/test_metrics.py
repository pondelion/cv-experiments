"""Check MPJPE / PA-MPJPE on cases whose answer is known.

Run from the repository root:
    .venv/bin/python -m unittest discover keypoint_detection/03_3d_keypoint_detection/exp03002_evaluation/tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from keypoints3d.joints import EVAL_JOINTS  # noqa: E402
from keypoints3d.metrics import joint_errors, procrustes_align  # noqa: E402

RNG = np.random.default_rng(0)


def random_people(n: int = 8) -> np.ndarray:
    """(n, 24, 3) random joint sets about 1.7 m tall, 4 m in front."""
    return RNG.normal(0, 0.4, (n, 24, 3)) + np.array([0, 0, 4.0])


class MetricTests(unittest.TestCase):
    """Known-answer cases for the two metrics."""

    def test_identical_is_zero(self) -> None:
        gt = random_people()
        errors = joint_errors(gt, gt)
        np.testing.assert_allclose(errors["mpjpe"], 0, atol=1e-9)
        np.testing.assert_allclose(errors["pa_mpjpe"], 0, atol=1e-6)

    def test_translation_is_ignored(self) -> None:
        gt = random_people()
        errors = joint_errors(gt + np.array([0.3, -0.2, 5.0]), gt)
        np.testing.assert_allclose(errors["mpjpe"], 0, atol=1e-9)

    def test_one_joint_offset_gives_known_value(self) -> None:
        # Moving the head (scored, not a root joint) by 14 mm adds
        # 14 mm / 14 scored joints = 1 mm to MPJPE.
        gt = random_people()
        pred = gt.copy()
        pred[:, 15, 0] += 0.014
        np.testing.assert_allclose(joint_errors(pred, gt)["mpjpe"], 1.0, atol=1e-9)

    def test_unscored_joints_are_ignored(self) -> None:
        gt = random_people()
        pred = gt.copy()
        unscored = [j for j in range(24) if j not in EVAL_JOINTS]
        pred[:, unscored] += 10.0
        errors = joint_errors(pred, gt)
        np.testing.assert_allclose(errors["mpjpe"], 0, atol=1e-9)

    def test_similarity_transform_only_affects_mpjpe(self) -> None:
        gt = random_people()
        rotation = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix()
        pred = 1.3 * gt @ rotation.T + np.array([0.1, 0.2, 0.3])
        errors = joint_errors(pred, gt)
        self.assertTrue((errors["mpjpe"] > 10).all())
        np.testing.assert_allclose(errors["pa_mpjpe"], 0, atol=1e-6)

    def test_procrustes_matches_scipy(self) -> None:
        # Reference: scipy's rotation solution plus the closed-form scale.
        # A rotated, scaled and noisy copy, so the best fit is a proper
        # rotation (scipy also allows reflections; ours does not).
        gt = random_people(4)[:, :14]
        rotation = Rotation.from_euler("xyz", [10, 70, -30], degrees=True).as_matrix()
        pred = 0.8 * gt @ rotation.T + RNG.normal(0, 0.05, gt.shape)
        ours = procrustes_align(pred, gt)
        for n in range(len(pred)):
            p = pred[n] - pred[n].mean(0)
            g = gt[n] - gt[n].mean(0)
            best, singular_sum = orthogonal_procrustes(p, g)
            self.assertGreater(np.linalg.det(best), 0)
            reference = singular_sum / (p**2).sum() * p @ best + gt[n].mean(0)
            np.testing.assert_allclose(ours[n], reference, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
