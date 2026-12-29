"""P6: PersPose (official: KenAdamsJoseph/PersPose), joint (UVD) branch.

Perspective encoding: the ray (x/z, y/z) of every stride-4 cell, computed
with the crop intrinsics, goes through a 1x1 convolution and is added to
the stride-4 backbone features. A 2D heatmap gives (u, v) by soft-argmax;
the global feature gives each point's depth relative to the root and the
root's metric size per pixel. With the focal length, (u, v, depth) becomes
metric root-relative 3D. The image-centering rotation (perspective
rotation) is a dataset option (``perspective_center``).

The official mesh branch (twist, shape, leaf rotations + inverse
kinematics) is not used: the outputs here are points.
Shapes: B batch, K points, C channels, h x w map.
"""

from __future__ import annotations

import torch
from torch import nn

from ..body_model import SMPLPoints
from ..camera import pixel_rays
from ..schema import PointSchema
from ..shared2d import UNetDecoder
from .base import PointModel, build_backbone, to_relative


class PersPose(PointModel):
    """PersPose UVD head on the common backbone."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone, camera layer, heatmap and global heads.

        Args:
            schema: Point definition (tree root = depth origin).
            config: Run configuration (width, body_model_dir for heights).
        """
        super().__init__(schema)
        self.backbone = build_backbone(config, (4, 8, 16, 32))
        self.side = config["input_size"][0]
        self.root = schema.parents.index(-1)
        self.decoder = UNetDecoder(self.backbone.channels, config.get("width", 128))
        self.hm_layer = nn.Conv2d(config.get("width", 128), self.num_points, 1)
        c4, c32 = self.backbone.channels[0], self.backbone.channels[-1]
        self.depth_layer = nn.Linear(c32, self.num_points)
        self.rho0_layer = nn.Linear(c32, 1)
        self.cam_layer = nn.Conv2d(2, c4, 1, bias=False)
        nn.init.normal_(self.cam_layer.weight, mean=0.0, std=0.01)
        self.use_camera = config.get("camera_encoding", True)
        self._camera_map: torch.Tensor | None = None
        # Add the camera map to the stride-4 stage output (official: after
        # HRNet's layer1, also 256 channels at stride 4).
        stage = dict(self.backbone.body.named_children())[config.get("stride4_module", "layer1")]
        stage.register_forward_hook(self._add_camera)
        self.body = SMPLPoints(config["body_model_dir"])
        self.flip_test = config.get("flip_test", False)

    def _add_camera(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        """Forward hook: features + encoded rays.

        Args:
            module: The stride-4 stage.
            inputs: Its inputs (unused).
            output: (B, C, h, w) its output.

        Returns:
            The sum.
        """
        if self._camera_map is None:
            return output
        return output + self._camera_map

    def predict(self, images: torch.Tensor, intrinsics: torch.Tensor) -> dict[str, torch.Tensor]:
        """One pass: uv (crop pixels), root-relative depth, root size per pixel.

        Args:
            images: (B, 3, S, S).
            intrinsics: (B, 3, 3) crop intrinsics.

        Returns:
            uv (B, K, 2), depth (B, K, 1), rho0 (B, 1, 1).
        """
        h = w = self.side // 4
        if self.use_camera:
            rays = pixel_rays(intrinsics, (h, w), (self.side, self.side))
            self._camera_map = self.cam_layer(rays)
        features = self.backbone(images)
        self._camera_map = None
        heat = self.hm_layer(self.decoder(features))  # (B, K, h', w')
        hh, ww = heat.shape[-2:]
        prob = heat.flatten(2).softmax(-1).unflatten(2, (hh, ww))
        # Cell centers in crop pixels. Official: (index + 0.5) * input / map
        # with pixel-corner intrinsics; ours are pixel-center intrinsics,
        # hence the -0.5 so that uv and K use the same convention.
        us = (torch.arange(ww, device=heat.device) + 0.5) * self.side / ww - 0.5
        vs = (torch.arange(hh, device=heat.device) + 0.5) * self.side / hh - 0.5
        uv = torch.stack((prob.sum(2) @ us, prob.sum(3) @ vs), -1)
        glob = features[-1].mean((2, 3))
        depth = 1.1 * (self.depth_layer(glob).sigmoid()[..., None] - 0.5) * 2
        depth = depth * (torch.arange(self.num_points, device=depth.device) != self.root)[:, None]
        rho0 = 1e-3 * 7 * torch.exp((self.rho0_layer(glob).sigmoid()[..., None] - 0.5) * 2 * 1.5)
        return {"uv": uv, "depth": depth, "rho0": rho0}

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Predict and lift to metric root-relative 3D.

        Args:
            batch: Batch with images and crop intrinsics.

        Returns:
            relative (B, K, 3) plus uv, depth, density for the loss.
        """
        k = batch["intrinsics"]
        out = self.predict(batch["images"], k)
        if self.flip_test and not self.training:
            flipped_k = k.clone()
            flipped_k[:, 0, 2] = self.side - 1 - k[:, 0, 2]
            mirror = self.predict(batch["images"].flip(-1), flipped_k)
            order = list(self.schema.flip_indices)
            mirror_uv = mirror["uv"][:, order]
            mirror_uv = torch.cat((self.side - 1 - mirror_uv[..., :1], mirror_uv[..., 1:]), -1)
            out = {"uv": (out["uv"] + mirror_uv) / 2,
                   "depth": (out["depth"] + mirror["depth"][:, order]) / 2,
                   "rho0": (out["rho0"] + mirror["rho0"]) / 2}
        f = ((k[:, 0, 0] + k[:, 1, 1]) / 2)[:, None, None]
        density = out["depth"] / f + out["rho0"]
        xy = (out["uv"] - k[:, None, :2, 2]) * density
        xyz = torch.cat((xy - xy[:, self.root : self.root + 1], out["depth"]), -1)
        return {"relative": to_relative(xyz, self.schema), "uv": out["uv"],
                "depth": out["depth"], "density": 1000 * density}

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Official uv / root density / depth terms (weights 1, 1, 1).

        Args:
            output: Forward outputs.
            batch: Batch with camera-frame points, intrinsics and SMPL shape
                (the height normalization uses the rest-pose height).

        Returns:
            Named losses.
        """
        k, points = batch["intrinsics"], batch["points"]
        uvz = torch.einsum("bij,bkj->bki", k, points)
        uv_gt = uvz[..., :2] / uvz[..., 2:]
        f = ((k[:, 0, 0] + k[:, 1, 1]) / 2)[:, None, None]
        density_gt = 1000 * uvz[..., 2:] / f
        valid = ((uv_gt > 0).all(-1) & (uv_gt[..., 0] < self.side) & (uv_gt[..., 1] < self.side)).float()
        with torch.no_grad():
            height = self.body.rest_height(batch["smpl_betas"])[:, None, None]
        loss_uv = masked((output["uv"] - uv_gt).norm(dim=-1), valid)
        r = self.root
        loss_rho0 = 1.8 * ((output["density"][:, r] - density_gt[:, r]) / height[:, 0]).abs().mean()
        depth_gt = points[..., 2:] - points[:, r : r + 1, 2:]
        loss_depth = 1.8 * masked((100 * (output["depth"] - depth_gt) / height)[..., 0].abs(), valid)
        total = loss_uv + loss_depth + loss_rho0
        return {"uv": loss_uv, "depth": loss_depth, "rho0": loss_rho0, "total": total}


def masked(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Official ``mask_mean`` for (B, K) values.

    Args:
        x: (B, K).
        mask: (B, K) weights.

    Returns:
        Weighted mean.
    """
    return (x * mask).sum() / mask.sum().clamp_min(1e-8)
