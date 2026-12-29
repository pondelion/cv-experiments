"""Exchangeable parametric body model for the parameter-regression methods.

The methods only need "rotations + shape -> point positions". SMPL is the
first model; another category would plug in its own model (e.g. SMAL for
quadrupeds) behind the same interface.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class SMPLPoints(nn.Module):
    """SMPL (neutral) joints from rotation matrices and shape coefficients.

    Attributes:
        num_joints: Rotations per body including the root (24).
        num_betas: Shape coefficients (10).
    """

    num_joints = 24
    num_betas = 10

    def __init__(self, model_dir: Path) -> None:
        """Load the body model with the smplx library.

        Args:
            model_dir: Folder holding ``smpl/SMPL_NEUTRAL.pkl``.
        """
        super().__init__()
        import smplx

        self.smpl = smplx.create(
            str(model_dir), "smpl", gender="neutral", batch_size=1
        )
        self.smpl.requires_grad_(False)

    def forward(self, rotations: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
        """Posed joint positions with the root at the body model's origin.

        Args:
            rotations: (B, 24, 3, 3) root orientation then 23 body rotations,
                in the camera frame.
            betas: (B, 10) shape coefficients.

        Returns:
            (B, 24, 3) joints in meters (camera axes, no translation).
        """
        output = self.smpl(
            global_orient=rotations[:, :1],
            body_pose=rotations[:, 1:],
            betas=betas,
            pose2rot=False,
        )
        # smplx appends extra vertex-based joints after the 24 SMPL ones.
        return output.joints[:, : self.num_joints]

    def rest_height(self, betas: torch.Tensor) -> torch.Tensor:
        """Standing height of each body: vertical extent of the rest-pose mesh.

        Args:
            betas: (B, 10) shape coefficients.

        Returns:
            (B,) heights in meters.
        """
        b = betas.shape[0]
        eye = torch.eye(3, device=betas.device, dtype=betas.dtype).expand(b, 24, 3, 3)
        vertices = self.smpl(
            global_orient=eye[:, :1], body_pose=eye[:, 1:], betas=betas, pose2rot=False
        ).vertices
        return vertices[..., 1].amax(1) - vertices[..., 1].amin(1)
