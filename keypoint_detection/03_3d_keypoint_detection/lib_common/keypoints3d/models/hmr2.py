"""P4: HMR 2.0 (official: shubham-goel/4D-Humans).

One zero token is embedded and passed through a 6-layer transformer
decoder (pre-norm self-attention, cross-attention to the image tokens,
feed-forward). Linear read-outs give SMPL rotations (6D), shape and a
weak-perspective camera as residuals from their training-set means. The
body model turns them into joints; losses are on 3D joints, their 2D
projection, the parameters and a pose/shape discriminator.

Shapes: B batch, N image tokens, D token width, J body-model joints (24).
"""

from __future__ import annotations

import numpy as np
import torch
from einops import rearrange
from torch import nn

from ..body_model import SMPLPoints
from ..rotations import axis_angle_to_matrix, rot6d_to_matrix
from ..schema import PointSchema
from .base import PointModel, build_backbone, to_relative


class Attention(nn.Module):
    """Multi-head attention with separate query / key-value inputs."""

    def __init__(self, dim: int, context_dim: int, heads: int, dim_head: int) -> None:
        """Projections without bias, output projection with bias (official).

        Args:
            dim: Query token width.
            context_dim: Key/value token width.
            heads: Number of heads.
            dim_head: Width per head.
        """
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.scale = dim_head**-0.5
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(context_dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Attend from x to context.

        Args:
            x: (B, T, D) queries.
            context: (B, N, Dc) keys and values.

        Returns:
            (B, T, D).
        """
        q = rearrange(self.to_q(x), "b t (h d) -> b h t d", h=self.heads)
        k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads)
                for t in self.to_kv(context).chunk(2, -1))
        attn = (q @ k.transpose(-1, -2) * self.scale).softmax(-1)
        return self.to_out(rearrange(attn @ v, "b h t d -> b t (h d)"))


class DecoderLayer(nn.Module):
    """Pre-norm self-attention, cross-attention and GELU feed-forward."""

    def __init__(self, dim: int, context_dim: int, heads: int, dim_head: int, mlp_dim: int) -> None:
        """Build one layer.

        Args:
            dim: Token width.
            context_dim: Image token width.
            heads: Attention heads.
            dim_head: Width per head.
            mlp_dim: Feed-forward hidden width.
        """
        super().__init__()
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = Attention(dim, dim, heads, dim_head)
        self.norm_cross = nn.LayerNorm(dim)
        self.cross_attn = Attention(dim, context_dim, heads, dim_head)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Residual updates.

        Args:
            x: (B, T, D) tokens.
            context: (B, N, Dc) image tokens.

        Returns:
            (B, T, D).
        """
        h = self.norm_self(x)
        x = x + self.self_attn(h, h)
        x = x + self.cross_attn(self.norm_cross(x), context)
        return x + self.ff(self.norm_ff(x))


class Discriminator(nn.Module):
    """HMR pose/shape discriminator: 23 per-joint scores, shape, all joints."""

    def __init__(self, num_joints: int = 23, num_betas: int = 10) -> None:
        """Xavier-uniform weights and zero biases, as official.

        Args:
            num_joints: Body joints without the root.
            num_betas: Shape coefficients.
        """
        super().__init__()
        self.num_joints = num_joints
        self.joint_net = nn.Sequential(
            nn.Conv2d(9, 32, 1), nn.ReLU(), nn.Conv2d(32, 32, 1), nn.ReLU()
        )
        self.joint_out = nn.ModuleList(nn.Linear(32, 1) for _ in range(num_joints))
        self.betas_net = nn.Sequential(
            nn.Linear(num_betas, 10), nn.ReLU(), nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 1)
        )
        self.all_net = nn.Sequential(
            nn.Linear(32 * num_joints, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, 1),
        )
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, body_pose: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
        """Score realism.

        Args:
            body_pose: (B, 23, 3, 3) rotations without the root.
            betas: (B, 10).

        Returns:
            (B, 25) scores (23 joints, shape, whole pose).
        """
        x = rearrange(body_pose, "b j r c -> b (r c) j 1")
        x = self.joint_net(x)[..., 0]  # (B, 32, 23)
        per_joint = torch.cat([head(x[:, :, i]) for i, head in enumerate(self.joint_out)], 1)
        whole = self.all_net(rearrange(x, "b c j -> b (c j)"))
        return torch.cat((per_joint, self.betas_net(betas), whole), 1)


def matrix_to_rot6d(matrix: torch.Tensor) -> torch.Tensor:
    """First two columns, in the layout ``rot6d_to_matrix`` reads.

    Args:
        matrix: (..., 3, 3).

    Returns:
        (..., 6).
    """
    return rearrange(matrix[..., :2], "... r c -> ... (c r)")


class HMR2(PointModel):
    """HMR 2.0 head on the common backbone with an SMPL body model."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone, decoder, read-outs, body model and discriminator.

        Args:
            schema: Point definition (must be the body model's joints).
            config: Run configuration (body_model_dir, loss weights, sizes).
        """
        super().__init__(schema)
        self.backbone = build_backbone(config, (32,))
        dim = config.get("dim", 1024)
        self.body = SMPLPoints(config["body_model_dir"])
        j = self.body.num_joints
        self.token_embedding = nn.Linear(1, dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, dim))
        self.layers = nn.ModuleList(
            DecoderLayer(dim, self.backbone.channels[0], config.get("heads", 8),
                         config.get("dim_head", 64), config.get("mlp_dim", 1024))
            for _ in range(config.get("depth", 6))
        )
        self.decpose = nn.Linear(dim, j * 6)
        self.decshape = nn.Linear(dim, self.body.num_betas)
        self.deccam = nn.Linear(dim, 3)
        self.register_buffer("init_pose", matrix_to_rot6d(torch.eye(3)).repeat(j))
        self.register_buffer("init_betas", torch.zeros(self.body.num_betas))
        self.register_buffer("init_cam", torch.tensor([0.9, 0.0, 0.0]))
        self.focal = config.get("focal_length", 5000.0)
        self.image_size = config["input_size"][0]
        self.weights = {
            "keypoints_3d": 0.05, "keypoints_2d": 0.01, "global_orient": 0.001,
            "body_pose": 0.001, "betas": 0.0005, "adversarial": 0.0005,
            **config.get("loss_weights", {}),
        }
        self.discriminator = Discriminator(j - 1, self.body.num_betas)
        # Real poses for the discriminator: the training pseudo annotations.
        self.register_buffer("real_pose", torch.zeros(0, j, 3), persistent=False)
        self.register_buffer("real_betas", torch.zeros(0, self.body.num_betas), persistent=False)
        self.disc_optimizer = torch.optim.AdamW(
            self.discriminator.parameters(), lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

    def optim_parameters(self) -> list[nn.Parameter]:
        """Generator parameters (the discriminator has its own optimizer).

        Returns:
            Parameters of backbone and head.
        """
        skip = {id(p) for p in self.discriminator.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in skip]

    def fit_statistics(self, data: dict) -> None:
        """Mean parameters (initial estimate) and real poses from training data.

        The official mean file belongs to its training data, so the means
        are taken from our pseudo annotations. The camera mean comes from a
        per-object least-squares fit of the weak-perspective scale and shift.

        Args:
            data: Stacked training arrays (smpl_pose, smpl_betas, relative,
                coordinates, inside).
        """
        pose = torch.as_tensor(data["smpl_pose"], dtype=torch.float32)  # (N, J, 3)
        rot = axis_angle_to_matrix(pose)
        mean6d = matrix_to_rot6d(rot).mean(0)  # (J, 6)
        self.init_pose.copy_(rearrange(mean6d, "j c -> (j c)"))
        self.init_betas.copy_(torch.as_tensor(data["smpl_betas"], dtype=torch.float32).mean(0))
        self.init_cam.copy_(torch.as_tensor(mean_camera(data), dtype=torch.float32))
        self.real_pose = pose
        self.real_betas = torch.as_tensor(data["smpl_betas"], dtype=torch.float32)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Regress parameters and run the body model.

        Args:
            batch: Batch with images.

        Returns:
            relative (B, J, 3), rotations, betas, camera and projected 2D.
        """
        feature = self.backbone(batch["images"])[0]
        context = rearrange(feature, "b c h w -> b (h w) c")
        b = context.shape[0]
        token = self.token_embedding(context.new_zeros(b, 1, 1)) + self.pos_embedding
        for layer in self.layers:
            token = layer(token, context)
        token = token[:, 0]
        pose6d = self.decpose(token) + self.init_pose
        betas = self.decshape(token) + self.init_betas
        cam = self.deccam(token) + self.init_cam
        rotations = rot6d_to_matrix(rearrange(pose6d, "b (j c) -> b j c", c=6))
        joints = self.body(rotations, betas)
        # Weak-perspective camera -> translation under a fixed focal length.
        translation = torch.stack(
            (cam[:, 1], cam[:, 2], 2 * self.focal / (self.image_size * cam[:, 0] + 1e-9)), -1
        )
        shifted = joints + translation[:, None]
        projected = shifted[..., :2] / shifted[..., 2:] * (self.focal / self.image_size)
        return {
            "relative": to_relative(joints, self.schema),
            "rotations": rotations,
            "betas": betas,
            "camera": cam,
            "projected": projected,
        }

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Official weighted sums (sum over joints and batch) plus adversarial.

        Args:
            output: Forward outputs.
            batch: Dataset batch with SMPL parameters.

        Returns:
            Named losses.
        """
        loss_3d = (output["relative"] - batch["relative"]).abs().sum()
        conf = batch["inside"].float()[..., None]
        target_2d = batch["coordinates"] - 0.5  # crop-normalized, centered
        loss_2d = (conf * (output["projected"] - target_2d).abs()).sum()
        has = batch["has_smpl"].float()[:, None, None, None]
        gt_rot = axis_angle_to_matrix(batch["smpl_pose"])
        sq = (output["rotations"] - gt_rot).square() * has
        loss_orient, loss_body = sq[:, :1].sum(), sq[:, 1:].sum()
        loss_betas = ((output["betas"] - batch["smpl_betas"]).square() * has[:, :, 0, 0]).sum()
        w = self.weights
        total = (w["keypoints_3d"] * loss_3d + w["keypoints_2d"] * loss_2d
                 + w["global_orient"] * loss_orient + w["body_pose"] * loss_body
                 + w["betas"] * loss_betas)
        losses = {"keypoints_3d": loss_3d, "keypoints_2d": loss_2d,
                  "global_orient": loss_orient, "body_pose": loss_body, "betas": loss_betas}
        if w["adversarial"] > 0:
            b = output["rotations"].shape[0]
            score = self.discriminator(output["rotations"][:, 1:], output["betas"])
            loss_adv = (score - 1.0).square().sum() / b
            total = total + w["adversarial"] * loss_adv
            losses["generator"] = loss_adv
        losses["total"] = total
        return losses

    def after_optimizer_step(self, output: dict) -> dict[str, float]:
        """Discriminator update (official ``training_step_discriminator``).

        Args:
            output: The generator's outputs of this step.

        Returns:
            Discriminator loss for logging.
        """
        if self.weights["adversarial"] <= 0 or len(self.real_pose) == 0:
            return {}
        b = output["rotations"].shape[0]
        index = torch.randint(len(self.real_pose), (b,), device=self.real_pose.device)
        real_rot = axis_angle_to_matrix(self.real_pose[index])[:, 1:]
        fake = self.discriminator(output["rotations"][:, 1:].detach(), output["betas"].detach())
        real = self.discriminator(real_rot, self.real_betas[index])
        loss = (fake.square().sum() + (real - 1.0).square().sum()) / b
        self.disc_optimizer.zero_grad()
        (self.weights["adversarial"] * loss).backward()
        self.disc_optimizer.step()
        return {"discriminator": float(loss.detach())}


def mean_camera(data: dict) -> np.ndarray:
    """Mean weak-perspective camera (s, tx, ty) of the training objects.

    With the fixed focal length, the projection is close to
    u = (s / 2) * (X + tx) in crop-normalized units. Per object, a = s / 2
    and a * t solve a linear least-squares problem on the visible points.

    Args:
        data: relative (N, K, 3), coordinates (N, K, 2), inside (N, K).

    Returns:
        (3,) mean camera.
    """
    rel = np.asarray(data["relative"], dtype=np.float64)
    uv = np.asarray(data["coordinates"], dtype=np.float64) - 0.5
    inside = np.asarray(data["inside"], dtype=bool)
    cams = []
    for r, u, m in zip(rel, uv, inside):
        if m.sum() < 3:
            continue
        # Unknowns [a, a*tx, a*ty]: u_x = a X + a tx, u_y = a Y + a ty.
        ones, zeros = np.ones(m.sum()), np.zeros(m.sum())
        design = np.concatenate((
            np.stack((r[m, 0], ones, zeros), 1), np.stack((r[m, 1], zeros, ones), 1)
        ))
        target = np.concatenate((u[m, 0], u[m, 1]))
        a, bx, by = np.linalg.lstsq(design, target, rcond=None)[0]
        cams.append((2 * a, bx / a, by / a))
    return np.mean(cams, 0)
