"""Our evaluation code against glue-factory's, on the same inputs (CPU).

Run from the repository root:
    .venv/bin/python -m unittest discover keypoint_detection/04_local_feature_detection/exp04002_evaluation/tests

glue-factory is read from ``vendor/glue-factory`` (shallow clone, tests only).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
REPOSITORY = TASK.parents[1]
GLUEFACTORY = REPOSITORY / "vendor" / "glue-factory"
DATASETS = REPOSITORY / "datasets"
sys.path.insert(0, str(TASK / "lib_common"))
sys.path.insert(0, str(GLUEFACTORY))
torch.set_num_threads(2)
if not hasattr(np, "trapz"):  # glue-factory still calls the name removed in NumPy 2.x
    np.trapz = np.trapezoid

from local_features import metrics  # noqa: E402
from local_features.homography import sample_homography  # noqa: E402

RNG = np.random.default_rng(0)


def random_homography() -> np.ndarray:
    """A mild random homography."""
    h = np.eye(3) + RNG.normal(0, [[0.05, 0.05, 5], [0.05, 0.05, 5], [1e-4, 1e-4, 0]])
    return h / h[2, 2]


def random_pose() -> tuple[np.ndarray, np.ndarray]:
    """Random rotation (up to ~30 deg) and translation."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(RNG.normal(0, 0.3, 3)).as_matrix(), RNG.normal(0, 1, 3)


@unittest.skipUnless(GLUEFACTORY.exists(), "vendor/glue-factory missing")
class MetricTests(unittest.TestCase):
    """Per-function equivalence."""

    def test_homography_errors_and_auc(self) -> None:
        """Transfer error, corner error and AUC equal glue-factory's."""
        from gluefactory.geometry.homography import homography_corner_error, sym_homography_error
        from gluefactory.utils.tools import cal_error_auc

        h, h_est = random_homography(), random_homography()
        pts0 = RNG.uniform(0, 400, (50, 2))
        pts1 = metrics.apply_homography(pts0, h) + RNG.normal(0, 2, (50, 2))
        ours = metrics.symmetric_transfer_error(pts0, pts1, h)
        ref = sym_homography_error(torch.tensor(pts0), torch.tensor(pts1), torch.tensor(h)).numpy()
        np.testing.assert_allclose(ours, ref, rtol=1e-6)
        size = np.array([640, 480])
        ref_c = homography_corner_error(torch.tensor(h_est), torch.tensor(h), torch.tensor(size)).item()
        self.assertAlmostEqual(metrics.corner_error(h_est, h, (640, 480)), ref_c, places=4)
        errors = list(RNG.exponential(3, 200)) + [float("inf")] * 5
        self.assertEqual(metrics.error_auc(errors, (1, 3, 5)), cal_error_auc(np.array(errors), [1, 3, 5]))

    def test_pose_and_epipolar_errors(self) -> None:
        """Pose error and epipolar distance equal glue-factory's."""
        from gluefactory.geometry.epipolar import relative_pose_error, sym_epipolar_distance

        r, t = random_pose()
        r_est, t_est = random_pose()
        ours = metrics.pose_error(r_est, t_est, r, t)
        t_err, r_err = relative_pose_error(torch.tensor(np.c_[r, t]), torch.tensor(r_est), torch.tensor(t_est))
        self.assertAlmostEqual(ours, max(float(t_err), float(r_err)), places=4)
        k = np.array([[800.0, 0, 320], [0, 790.0, 240], [0, 0, 1]])
        pts0, pts1 = RNG.uniform(0, 640, (40, 2)), RNG.uniform(0, 640, (40, 2))
        mine = metrics.epipolar_error(pts0, pts1, k, k, r, t)
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        n0 = (pts0 - k[:2, 2]) / k[[0, 1], [0, 1]]
        n1 = (pts1 - k[:2, 2]) / k[[0, 1], [0, 1]]
        ref = sym_epipolar_distance(torch.tensor(n0), torch.tensor(n1), torch.tensor(tx @ r), squared=False).numpy()
        np.testing.assert_allclose(mine, ref, rtol=1e-6)

    def test_mutual_nearest_neighbour(self) -> None:
        """Mutual NN equals glue-factory's find_nn + mutual_check."""
        from gluefactory.models.matchers.nearest_neighbor_matcher import find_nn, mutual_check

        d0 = torch.nn.functional.normalize(torch.randn(300, 64), dim=-1)
        d1 = torch.nn.functional.normalize(torch.randn(250, 64), dim=-1)
        d1[:100] = d0[:100] + 0.05 * torch.randn(100, 64)
        d1 = torch.nn.functional.normalize(d1, dim=-1)
        sim = d0 @ d1.T
        m0, _ = mutual_check(find_nn(sim[None], None, None), find_nn(sim.T[None], None, None))
        torch.testing.assert_close(metrics.mutual_nearest_neighbours(d0, d1), m0[0])

    def test_estimators_with_same_seed(self) -> None:
        """OpenCV homography / essential estimates equal glue-factory's with the same RNG seed."""
        from gluefactory.geometry.wrappers import Camera
        from gluefactory.robust_estimators.homography.opencv import OpenCVHomographyEstimator
        from gluefactory.robust_estimators.relative_pose.opencv import OpenCVRelativePoseEstimator

        h = random_homography()
        pts0 = RNG.uniform(0, 400, (200, 2))
        pts1 = metrics.apply_homography(pts0, h) + RNG.normal(0, 0.5, (200, 2))
        pts1[:60] = RNG.uniform(0, 400, (60, 2))  # outliers
        cv2.setRNGSeed(0)
        ours = metrics.homography_ransac(pts0, pts1, 0.5)
        cv2.setRNGSeed(0)
        ref = OpenCVHomographyEstimator({"ransac_th": 0.5})({"m_kpts0": torch.tensor(pts0), "m_kpts1": torch.tensor(pts1)})
        np.testing.assert_allclose(ours, ref["M_0to1"].numpy(), rtol=1e-6, atol=1e-9)
        # Essential matrix from 3D points seen by two cameras.
        r, t = random_pose()
        k = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
        world = RNG.uniform(-1, 1, (200, 3)) + [0, 0, 5]
        cam1 = world @ r.T + t
        p0 = world @ k.T
        p1 = cam1 @ k.T
        pts0, pts1 = p0[:, :2] / p0[:, 2:], p1[:, :2] / p1[:, 2:] + RNG.normal(0, 0.3, (200, 2))
        cv2.setRNGSeed(0)
        r_ours, t_ours = metrics.essential_ransac(pts0, pts1, k, k, 0.5)
        camera = Camera.from_calibration_matrix(torch.tensor(k))
        cv2.setRNGSeed(0)
        ref = OpenCVRelativePoseEstimator({"ransac_th": 0.5})({"m_kpts0": torch.tensor(pts0), "m_kpts1": torch.tensor(pts1),
                                                              "camera0": camera, "camera1": camera})
        np.testing.assert_allclose(r_ours, ref["M_0to1"].R.numpy(), atol=1e-6)
        np.testing.assert_allclose(t_ours, ref["M_0to1"].t.numpy(), atol=1e-6)

    def test_homography_sampler(self) -> None:
        """Our sampler gives the official homography for the same random stream."""
        from gluefactory.geometry.homography import sample_homography_corners

        for seed in range(5):
            ours, _ = sample_homography((640, 427), (640, 480), np.random.RandomState(seed))
            ref = sample_homography_corners((640, 427), (640, 480), difficulty=0.7, translation=1.0,
                                            n_angles=10, max_angle=45, min_convexity=0.05,
                                            rng=np.random.RandomState(seed))[0]
            np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-8)


@unittest.skipUnless((DATASETS / "hpatches" / "hpatches-sequences-release").exists(), "HPatches missing")
class DataTests(unittest.TestCase):
    """Our loaders give the same images and ground truth as glue-factory's."""

    def test_hpatches_items(self) -> None:
        """Images (resized) and rescaled homographies of a few pairs."""
        from gluefactory.datasets.hpatches import HPatches as Reference
        from gluefactory.settings import DATA_PATH

        from local_features.benchmarks import HPatches

        if not (DATA_PATH / "hpatches-sequences-release").exists():
            self.skipTest("glue-factory data/ link to HPatches missing")
        ours = HPatches(DATASETS / "hpatches" / "hpatches-sequences-release")
        ref = Reference({"batch_size": 1, "preprocessing": {"resize": 480, "side": "short"}})
        self.assertEqual(len(ours), len(ref))
        for i in (0, 137, 539):
            a, b = ours[i], ref[i]
            self.assertEqual(a.name.split("/")[0], b["scene"])
            torch.testing.assert_close(a.image0, b["view0"]["image"])
            torch.testing.assert_close(a.image1, b["view1"]["image"])
            np.testing.assert_allclose(a.homography, b["H_0to1"], rtol=1e-5, atol=1e-6)

    def test_megadepth_items(self) -> None:
        """Images (long side 1600), scaled intrinsics and relative pose of a few pairs.

        glue-factory's ``*+NN`` configs put ``resize: 1600`` at the wrong indentation, so
        they resize nothing; the reference here uses the setting of its LightGlue configs.
        """
        from gluefactory.datasets.posed_images import PosedImageDataset as Reference
        from gluefactory.settings import DATA_PATH

        from local_features.benchmarks import MegaDepth1500

        if not (DATA_PATH / "megadepth1500").exists():
            self.skipTest("glue-factory data/ link to MegaDepth-1500 missing")
        ours = MegaDepth1500(DATASETS / "megadepth1500" / "megadepth1500")
        ref = Reference({
            "root": "", "image_dir": "{scene}/images", "depth_dir": None, "views": "{scene}/views.txt",
            "view_groups": "{scene}/pairs.txt", "scene_list": ["megadepth1500"], "batch_size": 1,
            "preprocessing": {"resize": 1600, "side": "long"},
        })
        self.assertEqual(len(ours), len(ref))
        for i in (0, 700, 1499):
            a, b = ours[i], ref[i]
            torch.testing.assert_close(a.image0, b["view0"]["image"])
            torch.testing.assert_close(a.image1, b["view1"]["image"])
            for k, view in ((a.intrinsics0, b["view0"]), (a.intrinsics1, b["view1"])):
                np.testing.assert_allclose(k, view["camera"].calibration_matrix().numpy(), rtol=1e-5)
            np.testing.assert_allclose(a.rotation, b["T_0to1"].R.numpy(), atol=1e-5)
            np.testing.assert_allclose(a.translation, b["T_0to1"].t.numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
