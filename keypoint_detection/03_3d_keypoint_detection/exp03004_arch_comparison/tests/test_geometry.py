"""Shared geometry: rotations, mirrored SMPL poses, crop intrinsics, translation."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from common import REPOSITORY, smpl_schema
from scipy.spatial.transform import Rotation

from keypoints3d.camera import crop_intrinsics, project, rotation_to_axis, solve_translation
from keypoints3d.models.hmr2 import matrix_to_rot6d
from keypoints3d.rotations import axis_angle_to_matrix, flip_axis_angle, rot6d_to_matrix

BODY_MODELS = REPOSITORY / "datasets" / "body_models"


class GeometryTests(unittest.TestCase):
    """Cases with a known answer."""

    def test_rotations(self) -> None:
        """Rodrigues = scipy; 6D round trip is exact for rotations."""
        rotvec = torch.tensor(Rotation.random(5, random_state=0).as_rotvec(), dtype=torch.float64)
        matrix = axis_angle_to_matrix(rotvec)
        torch.testing.assert_close(matrix, torch.tensor(Rotation.from_rotvec(rotvec.numpy()).as_matrix()))
        torch.testing.assert_close(rot6d_to_matrix(matrix_to_rot6d(matrix)), matrix)

    @unittest.skipUnless((BODY_MODELS / "smpl").exists(), "SMPL model missing")
    def test_flipped_pose_gives_mirrored_joints(self) -> None:
        """SMPL(flip_axis_angle(pose)) = mirror of SMPL(pose), partners swapped."""
        from keypoints3d.body_model import SMPLPoints

        schema = smpl_schema()
        smpl = SMPLPoints(BODY_MODELS)
        rng = np.random.default_rng(0)
        pose = rng.normal(0, 0.3, (24, 3))
        flipped = flip_axis_angle(pose, schema.flip_indices)
        zero = torch.zeros(1, 10)
        with torch.no_grad():
            joints = smpl(axis_angle_to_matrix(torch.tensor(pose, dtype=torch.float32))[None], zero)[0]
            mirrored = smpl(axis_angle_to_matrix(torch.tensor(flipped, dtype=torch.float32))[None], zero)[0]
            rest = smpl(torch.eye(3).expand(1, 24, 3, 3), zero)[0]
        rel = lambda j: j - j[[1, 2]].mean(0)  # noqa: E731
        mirror = lambda j: rel(j)[list(schema.flip_indices)] * torch.tensor([-1.0, 1.0, 1.0])  # noqa: E731
        # The SMPL rest joints are not exactly symmetric (about 12 mm), so
        # the mirrored pose can only match up to that asymmetry.
        asymmetry = (rel(rest) - mirror(rest)).abs().max()
        self.assertLess(float((rel(mirrored) - mirror(joints)).abs().max()), float(asymmetry) + 1e-3)
        # A wrong flip (pose unchanged) is off by far more.
        self.assertGreater(float((rel(joints) - mirror(joints)).abs().max()), 10 * float(asymmetry))

    def test_crop_intrinsics_and_translation(self) -> None:
        """Projection after cropping = cropping the projection; LSQ recovers t."""
        k = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
        points = np.random.default_rng(0).normal(0, 0.3, (24, 3)) + [0.2, -0.1, 4.0]
        full = project(torch.tensor(points)[None], torch.tensor(k)[None])[0].numpy()
        left, top, width, height, size = 500.0, 100.0, 400.0, 400.0, (256, 256)
        kc = crop_intrinsics(k, left, top, width, height, size)
        cropped = project(torch.tensor(points)[None], torch.tensor(kc)[None])[0].numpy()
        # Pixel-center convention: u' = (u - left + 0.5) * s - 0.5.
        np.testing.assert_allclose(cropped, (full - [left, top] + 0.5) * 256 / 400 - 0.5, atol=1e-9)
        relative = points - points[[1, 2]].mean(0)
        t = solve_translation(torch.tensor(relative)[None], torch.tensor(cropped)[None], torch.tensor(kc)[None])
        np.testing.assert_allclose(t[0].numpy(), points[[1, 2]].mean(0), atol=1e-8)

    def test_rotation_to_axis(self) -> None:
        """The box-center ray is sent to the optical axis."""
        k = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
        r = rotation_to_axis(k, np.array([600.0, 50.0]))
        ray = np.linalg.solve(k, [600.0, 50.0, 1.0])
        rotated = r @ ray
        np.testing.assert_allclose(rotated[:2] / rotated[2], 0, atol=1e-12)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
