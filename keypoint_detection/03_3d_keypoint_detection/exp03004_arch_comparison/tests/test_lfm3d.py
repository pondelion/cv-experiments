"""P8 3D-LFM (paper-only): alignment steps on cases with a known answer."""

from __future__ import annotations

import unittest

import torch
from common import smpl_schema
from scipy.spatial.transform import Rotation

from keypoints3d.models.lfm3d import LiftingFoundationModel, orthographic_rotation, rotation_procrustes


def random_rotations(n: int) -> torch.Tensor:
    """(n, 3, 3) random rotations."""
    return torch.tensor(Rotation.random(n, random_state=0).as_matrix(), dtype=torch.float32)


class LFMTests(unittest.TestCase):
    """CPU checks."""

    def test_procrustes_undoes_rotation(self) -> None:
        """A rotated copy of the target aligns back to it exactly."""
        target = torch.randn(4, 24, 3)
        mask = torch.ones(4, 24, dtype=torch.bool)
        source = target @ random_rotations(4)
        aligned = rotation_procrustes(source, target, mask, scale=False)
        torch.testing.assert_close(aligned, target, atol=1e-4, rtol=0)
        aligned = rotation_procrustes(source * 2.5, target, mask, scale=True)
        torch.testing.assert_close(aligned, target, atol=1e-4, rtol=0)

    def test_orthographic_rotation_recovers_camera(self) -> None:
        """Given 2D = x, y of shape @ R^T, the fitted rotation is R."""
        shape = torch.randn(4, 24, 3)
        shape = shape - shape.mean(1, keepdim=True)
        rotation = random_rotations(4)
        points_2d = (shape @ rotation.transpose(1, 2))[..., :2] * 0.3  # any scale
        fitted = orthographic_rotation(shape, points_2d, torch.ones(4, 24, dtype=torch.bool))
        torch.testing.assert_close(fitted, rotation, atol=1e-4, rtol=0)

    def test_forward_backward(self) -> None:
        """Loss and output on the SMPL schema."""
        model = LiftingFoundationModel(smpl_schema(), {"dim": 64, "heads": 4, "layers": 2})
        batch = {"coordinates": torch.rand(3, 24, 2), "relative": torch.randn(3, 24, 3) * 0.2,
                 "inside": torch.ones(3, 24, dtype=torch.bool)}
        model.train()
        loss = model.compute_loss(model(batch), batch)["total"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        model.eval()
        with torch.no_grad():
            self.assertEqual(model(batch)["relative"].shape, (3, 24, 3))


if __name__ == "__main__":
    unittest.main()
