"""P5: SAM 3D Body's promptable body decoder (official: facebookresearch/sam-3d-body).

Structure follows the official inference code; the official training code
(losses) is not public, and the official decoder sizes live in a gated
model file, so sizes are run settings (``sam3db`` block of the config).

Tokens: [pose (from the initial estimate + crop position condition),
previous estimate, prompts, K point tokens for 2D, K point tokens for 3D].
Each decoder layer self-attends over tokens and cross-attends to image
features that carry a camera-ray encoding. After every layer but the last,
an intermediate body-model estimate updates the point tokens: the 2D
tokens get the image feature sampled at their predicted 2D position and a
position code; the 3D tokens get a code of their predicted 3D position.
The body model is SMPL here (the official one is MHR).

Shapes: B batch, T tokens, N image tokens, D token width, Dc image width,
K points, J body-model joints.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..body_model import SMPLPoints
from ..camera import pixel_rays
from ..rotations import axis_angle_to_matrix, rot6d_to_matrix
from ..schema import PointSchema
from .base import PointModel, build_backbone, to_relative
from .hmr2 import matrix_to_rot6d, mean_camera


def ffn(in_dim: int, hidden: int, out_dim: int, num_fcs: int, act: type = nn.ReLU) -> nn.Sequential:
    """Official ``FFN`` without identity: (Linear, act) x (n - 1), Linear.

    Args:
        in_dim: Input width.
        hidden: Hidden width.
        out_dim: Output width.
        num_fcs: Number of linear layers.
        act: Activation (official default ReLU).

    Returns:
        The network.
    """
    layers: list[nn.Module] = []
    width = in_dim
    for _ in range(num_fcs - 1):
        layers += [nn.Linear(width, hidden), act()]
        width = hidden
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


class RandomPositionCode(nn.Module):
    """SAM's random-frequency position code of [0, 1]^2 coordinates."""

    def __init__(self, num_feats: int) -> None:
        """Fixed Gaussian frequencies.

        Args:
            num_feats: Frequencies (output width is twice this).
        """
        super().__init__()
        self.register_buffer("gaussian", torch.randn(2, num_feats))

    def encode(self, coords: torch.Tensor) -> torch.Tensor:
        """Code of points.

        Args:
            coords: (..., 2) in [0, 1].

        Returns:
            (..., 2 * num_feats).
        """
        angle = 2 * math.pi * ((2 * coords - 1) @ self.gaussian)
        return torch.cat((angle.sin(), angle.cos()), -1)

    def dense(self, h: int, w: int) -> torch.Tensor:
        """Code of every cell center of an h x w grid.

        Args:
            h: Grid height.
            w: Grid width.

        Returns:
            (1, C, h, w).
        """
        ys = (torch.arange(h, device=self.gaussian.device) + 0.5) / h
        xs = (torch.arange(w, device=self.gaussian.device) + 0.5) / w
        grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1)  # (h, w, 2) as (x, y)
        return rearrange(self.encode(grid), "h w c -> 1 c h w")


def ray_fourier(rays: torch.Tensor, num_bands: int = 16, max_resolution: int = 64) -> torch.Tensor:
    """Official camera-ray Fourier features: [p, sin(pi p f), cos(pi p f)].

    Args:
        rays: (B, N, 3) rays (x/z, y/z, 1).
        num_bands: Linear frequencies from 1 to max_resolution / 2.
        max_resolution: Highest resolution.

    Returns:
        (B, N, 3 + 3 * 2 * num_bands).
    """
    bands = torch.linspace(1.0, max_resolution / 2, num_bands, device=rays.device)
    scaled = rearrange(rays[..., None] * bands, "b n c f -> b n (c f)")
    return torch.cat((rays, torch.sin(math.pi * scaled), torch.cos(math.pi * scaled)), -1)


class LayerNorm2d(nn.Module):
    """LayerNorm over channels of a (B, C, H, W) map."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        """Create the affine parameters.

        Args:
            channels: C.
            eps: Stability constant.
        """
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize.

        Args:
            x: (B, C, H, W).

        Returns:
            Same shape.
        """
        return rearrange(self.norm(rearrange(x, "b c h w -> b h w c")), "b h w c -> b c h w")


class CameraRayEncoder(nn.Module):
    """Concatenate ray features to the image map, 1x1 conv, LayerNorm."""

    def __init__(self, channels: int) -> None:
        """Build the fusion layer.

        Args:
            channels: Image feature width Dc.
        """
        super().__init__()
        self.conv = nn.Conv2d(channels + 99, channels, 1, bias=False)
        self.norm = LayerNorm2d(channels)

    def forward(self, features: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
        """Fuse.

        Args:
            features: (B, Dc, h, w) image features.
            rays: (B, 2, h, w) rays at the cell centers.

        Returns:
            (B, Dc, h, w).
        """
        h, w = features.shape[-2:]
        rays3 = torch.cat((rays, torch.ones_like(rays[:, :1])), 1)
        code = ray_fourier(rearrange(rays3, "b c h w -> b (h w) c"))
        code = rearrange(code, "b (h w) c -> b c h w", h=h, w=w)
        return self.norm(self.conv(torch.cat((features, code), 1)))


class MultiHeadAttention(nn.Module):
    """Attention with separate q/k/v projections (biases on)."""

    def __init__(self, inner: int, heads: int, q_dim: int, kv_dim: int) -> None:
        """Build projections.

        Args:
            inner: heads x head width.
            heads: Number of heads.
            q_dim: Query input width.
            kv_dim: Key/value input width.
        """
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(q_dim, inner)
        self.k = nn.Linear(kv_dim, inner)
        self.v = nn.Linear(kv_dim, inner)
        self.proj = nn.Linear(inner, q_dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Scaled dot-product attention.

        Args:
            q: (B, T, q_dim).
            k: (B, N, kv_dim).
            v: (B, N, kv_dim).

        Returns:
            (B, T, q_dim).
        """
        split = lambda x: rearrange(x, "b n (h d) -> b h n d", h=self.heads)  # noqa: E731
        out = F.scaled_dot_product_attention(split(self.q(q)), split(self.k(k)), split(self.v(v)))
        return self.proj(rearrange(out, "b h n d -> b n (h d)"))


class PromptableLayer(nn.Module):
    """Official decoder layer (SAM-style, optional two-way and repeated codes)."""

    def __init__(self, dim: int, context_dim: int, heads: int, head_dim: int, mlp_dim: int,
                 two_way: bool, repeat_pe: bool, skip_first_pe: bool) -> None:
        """Build norms, attentions and the GELU feed-forward.

        Args:
            dim: Token width D.
            context_dim: Image width Dc.
            heads: Attention heads.
            head_dim: Width per head.
            mlp_dim: Feed-forward hidden width.
            two_way: Also update image tokens from the tokens.
            repeat_pe: Add the position codes at every layer.
            skip_first_pe: Do not add the token code in self-attention here.
        """
        super().__init__()
        inner = heads * head_dim
        self.repeat_pe, self.skip_first_pe, self.two_way = repeat_pe, skip_first_pe, two_way
        if repeat_pe:
            self.ln_pe_tokens = nn.LayerNorm(dim, eps=1e-6)
            self.ln_pe_image = nn.LayerNorm(context_dim, eps=1e-6)
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.self_attn = MultiHeadAttention(inner, heads, dim, dim)
        self.ln2_tokens = nn.LayerNorm(dim, eps=1e-6)
        self.ln2_image = nn.LayerNorm(context_dim, eps=1e-6)
        self.cross_attn = MultiHeadAttention(inner, heads, dim, context_dim)
        self.ln3 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = ffn(dim, mlp_dim, dim, 2, nn.GELU)
        if two_way:
            self.ln4_image = nn.LayerNorm(context_dim, eps=1e-6)
            self.ln4_tokens = nn.LayerNorm(dim, eps=1e-6)
            self.cross_attn_image = MultiHeadAttention(inner, heads, context_dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor, x_pe: torch.Tensor,
                context_pe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One layer.

        Args:
            x: (B, T, D) tokens.
            context: (B, N, Dc) image tokens.
            x_pe: (B, T, D) token codes.
            context_pe: (B, N, Dc) image position codes.

        Returns:
            Updated tokens and image tokens.
        """
        if self.repeat_pe:
            x_pe, context_pe = self.ln_pe_tokens(x_pe), self.ln_pe_image(context_pe)
        h = self.ln1(x)
        qk = h + x_pe if (self.repeat_pe and not self.skip_first_pe) else h
        x = x + self.self_attn(qk, qk, h)
        h, c = self.ln2_tokens(x), self.ln2_image(context)
        if self.repeat_pe:
            x = x + self.cross_attn(h + x_pe, c + context_pe, c)
        else:
            x = x + self.cross_attn(h, c, c)
        x = x + self.ffn(self.ln3(x))
        if self.two_way:
            c, h = self.ln4_image(context), self.ln4_tokens(x)
            if self.repeat_pe:
                context = context + self.cross_attn_image(c + context_pe, h + x_pe, h)
            else:
                context = context + self.cross_attn_image(c, h, h)
        return x, context


class PromptableBodyDecoder(PointModel):
    """SAM 3D Body (body branch) on the common backbone with SMPL."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build all token sources, the decoder, heads and the body model.

        Args:
            schema: Point definition (the body model's joints).
            config: Run configuration with a ``sam3db`` block of sizes.
        """
        super().__init__(schema)
        sizes = {"dim": 1024, "depth": 6, "heads": 8, "head_dim": 64, "mlp_dim": 1024,
                 "two_way": False, "repeat_pe": True, "head_fcs": 2, "head_div": 8,
                 **config.get("sam3db", {})}
        self.backbone = build_backbone(config, (32,))
        c, d = self.backbone.channels[0], sizes["dim"]
        self.body = SMPLPoints(config["body_model_dir"])
        j = self.body.num_joints
        self.npose, self.ncam = j * 6 + self.body.num_betas, 3
        self.side = config["input_size"][0]
        self.init_pose = nn.Embedding(1, self.npose)
        self.init_camera = nn.Embedding(1, self.ncam)
        nn.init.zeros_(self.init_camera.weight)
        self.init_to_token = nn.Linear(self.npose + self.ncam + 3, d)
        self.prev_to_token = nn.Linear(self.npose + self.ncam, d)
        self.position = RandomPositionCode(c // 2)
        self.point_embeddings = nn.Embedding(self.num_points, c)
        self.not_a_point = nn.Embedding(1, c)
        self.invalid_point = nn.Embedding(1, c)
        self.prompt_to_token = nn.Linear(c, d)
        self.ray_encoder = CameraRayEncoder(c)
        self.keypoint_embedding = nn.Embedding(self.num_points, d)
        self.keypoint3d_embedding = nn.Embedding(self.num_points, d)
        self.keypoint_posemb = ffn(2, d, d, 2)
        self.keypoint_feat = nn.Linear(c, d)
        self.keypoint3d_posemb = ffn(3, d, d, 2)
        self.layers = nn.ModuleList(
            PromptableLayer(d, c, sizes["heads"], sizes["head_dim"], sizes["mlp_dim"],
                            sizes["two_way"], sizes["repeat_pe"], i == 0)
            for i in range(sizes["depth"])
        )
        self.norm_final = nn.LayerNorm(d, eps=1e-6)
        self.head_pose = ffn(d, d // sizes["head_div"], self.npose, sizes["head_fcs"])
        self.head_camera = ffn(d, d // sizes["head_div"], self.ncam, sizes["head_fcs"])
        self.prompt_probability = config.get("prompt_probability", 0.0)
        self.weights = {"keypoints_3d": 0.05, "keypoints_2d": 0.01, "params": 0.001,
                        **config.get("loss_weights", {})}
        # Learnable per-point uncertainty (log scale) of the point losses.
        self.log_sigma_2d = nn.Parameter(torch.zeros(self.num_points))
        self.log_sigma_3d = nn.Parameter(torch.zeros(self.num_points))

    def fit_statistics(self, data: dict) -> None:
        """Initial estimate = training-set mean pose, shape and camera.

        Args:
            data: Stacked training arrays.
        """
        rot = axis_angle_to_matrix(torch.as_tensor(data["smpl_pose"], dtype=torch.float32))
        pose = rearrange(matrix_to_rot6d(rot).mean(0), "j c -> (j c)")
        betas = torch.as_tensor(data["smpl_betas"], dtype=torch.float32).mean(0)
        with torch.no_grad():
            self.init_pose.weight.copy_(torch.cat((pose, betas))[None])
            self.init_camera.weight.copy_(torch.as_tensor(mean_camera(data), dtype=torch.float32)[None])

    def prompts(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Point prompts: one dummy (label -2) or, when enabled, one true point.

        Args:
            batch: Dataset batch.

        Returns:
            Coordinates (B, 1, 2) in [0, 1] and labels (B, 1).
        """
        b = batch["images"].shape[0]
        device = batch["images"].device
        coords = torch.zeros(b, 1, 2, device=device)
        labels = torch.full((b, 1), -2, device=device, dtype=torch.long)
        if self.training and self.prompt_probability > 0:
            pick = torch.randint(self.num_points, (b,), device=device)
            rows = torch.arange(b, device=device)
            use = (torch.rand(b, device=device) < self.prompt_probability) & batch["inside"][rows, pick]
            coords[use, 0] = batch["coordinates"][rows, pick][use].clamp(0, 1)
            labels[use, 0] = pick[use]
        return coords, labels

    def embed_prompts(self, coords: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Official ``_embed_keypoints``.

        Args:
            coords: (B, P, 2) in [0, 1].
            labels: (B, P) point index, -1 (not a point) or -2 (invalid).

        Returns:
            (B, P, Dc).
        """
        code = self.position.encode(coords)
        code = torch.where((labels < 0)[..., None], torch.zeros_like(code), code)
        code = code + (labels == -2)[..., None] * self.invalid_point.weight
        code = code + (labels == -1)[..., None] * self.not_a_point.weight
        return code + self.point_embeddings(labels.clamp_min(0)) * (labels >= 0)[..., None]

    def estimate(self, token: torch.Tensor, batch: dict) -> dict[str, torch.Tensor]:
        """Body-model estimate from the pose token (residual to the init).

        Args:
            token: (B, D) normalized pose token.
            batch: Dataset batch (crop intrinsics).

        Returns:
            Rotations, betas, camera, relative points, crop 2D (centered,
            -0.5..0.5) and depth.
        """
        b = token.shape[0]
        params = self.head_pose(token) + self.init_pose.weight
        cam = self.head_camera(token) + self.init_camera.weight
        j = self.body.num_joints
        rotations = rot6d_to_matrix(rearrange(params[:, : j * 6], "b (j c) -> b j c", c=6))
        betas = params[:, j * 6:]
        joints = self.body(rotations, betas)
        k = batch["intrinsics"]
        # (s, tx, ty) -> translation with the crop's own focal length:
        # depth = 2 f / (crop * s); the shift accounts for the principal point.
        s = cam[:, 0] * self.side + 1e-8
        tz = 2 * k[:, 0, 0] / s
        center = (self.side - 1) / 2
        tx = cam[:, 1] + 2 * (center - k[:, 0, 2]) / s
        ty = cam[:, 2] + 2 * (center - k[:, 1, 2]) / s
        absolute = joints + torch.stack((tx, ty, tz), -1)[:, None]
        uvw = torch.einsum("bij,bkj->bki", k, absolute)
        depth = uvw[..., 2]
        pixels = uvw[..., :2] / depth[..., None].clamp_min(1e-6)
        return {
            "rotations": rotations, "betas": betas, "camera": cam,
            "relative": to_relative(joints, self.schema),
            "crop_2d": (pixels + 0.5) / self.side - 0.5, "depth": depth,
        }

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Run the promptable decoder with intermediate estimates.

        Args:
            batch: Batch with images and crop intrinsics.

        Returns:
            Final estimate plus ``all`` (list of per-layer estimates).
        """
        features = self.backbone(batch["images"])[0]  # (B, Dc, h, w)
        b, _, h, w = features.shape
        rays = pixel_rays(batch["intrinsics"], (h, w), (self.side, self.side))
        features = self.ray_encoder(features, rays)
        image_pe = rearrange(self.position.dense(h, w), "1 c h w -> 1 (h w) c").expand(b, -1, -1)
        context = rearrange(features, "b c h w -> b (h w) c")
        k = batch["intrinsics"]
        # CLIFF condition: crop center relative to the principal point / focal.
        center = (self.side - 1) / 2
        condition = torch.stack(
            ((center - k[:, 0, 2]) / k[:, 0, 0], (center - k[:, 1, 2]) / k[:, 1, 1],
             self.side / k[:, 0, 0]), -1
        )
        init = torch.cat((self.init_pose.weight, self.init_camera.weight), -1).expand(b, -1)
        pose_token = self.init_to_token(torch.cat((condition, init), -1))[:, None]
        prev_token = self.prev_to_token(init)[:, None]
        prompt_token = self.prompt_to_token(self.embed_prompts(*self.prompts(batch)))
        kp2d = self.keypoint_embedding.weight.expand(b, -1, -1)
        kp3d = self.keypoint3d_embedding.weight.expand(b, -1, -1)
        tokens = torch.cat((pose_token, prev_token, prompt_token, kp2d, kp3d), 1)
        start2d = 2 + prompt_token.shape[1]
        start3d = start2d + self.num_points
        augment = torch.zeros_like(tokens)
        augment[:, 1:2] = prev_token
        augment[:, 2:start2d] = prompt_token
        estimates = []
        for i, layer in enumerate(self.layers):
            tokens, context = layer(tokens, context, augment, image_pe)
            if i == len(self.layers) - 1:
                break
            est = self.estimate(self.norm_final(tokens)[:, 0], batch)
            estimates.append(est)
            # 2D point tokens: position code and the image feature there.
            xy = est["crop_2d"]
            invalid = ((xy + 0.5) < 0).any(-1) | ((xy + 0.5) > 1).any(-1) | (est["depth"] < 1e-5)
            keep = (~invalid)[..., None].to(tokens.dtype)
            augment = augment.clone()
            augment[:, start2d:start3d] = self.keypoint_posemb(xy) * keep
            # Official: sample the ray-conditioned map from before the
            # decoder (two-way layers do not change what is sampled).
            sampled = F.grid_sample(
                features, (xy * 2)[:, :, None],
                mode="bilinear", padding_mode="zeros", align_corners=False,
            )[..., 0]
            tokens = tokens.clone()
            tokens[:, start2d:start3d] = tokens[:, start2d:start3d] + self.keypoint_feat(
                rearrange(sampled, "b c k -> b k c") * keep
            )
            # 3D point tokens: code of the predicted relative 3D position.
            augment[:, start3d:] = self.keypoint3d_posemb(est["relative"])
        final = self.estimate(self.norm_final(tokens)[:, 0], batch)
        estimates.append(final)
        return {**final, "all": estimates}

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Point L1 with learned per-point uncertainty and parameter L2, every layer.

        The paper names these terms but not their weights; the HMR 2.0
        weights are used (see the experiment README).

        Args:
            output: Forward outputs.
            batch: Dataset batch.

        Returns:
            Named losses (summed over layers).
        """
        gt_rot = axis_angle_to_matrix(batch["smpl_pose"])
        has = batch["has_smpl"].float()
        conf = batch["inside"].float()
        target_2d = batch["coordinates"] - 0.5
        sig2, sig3 = self.log_sigma_2d, self.log_sigma_3d
        terms = {"keypoints_3d": 0.0, "keypoints_2d": 0.0, "params": 0.0}
        for est in output["all"]:
            e3 = (est["relative"] - batch["relative"]).abs().sum(-1)  # (B, K)
            terms["keypoints_3d"] = terms["keypoints_3d"] + (e3 * torch.exp(-sig3) + sig3).sum()
            e2 = (est["crop_2d"] - target_2d).abs().sum(-1)
            terms["keypoints_2d"] = terms["keypoints_2d"] + (conf * (e2 * torch.exp(-sig2) + sig2)).sum()
            rot = (est["rotations"] - gt_rot).square().sum((1, 2, 3))
            beta = (est["betas"] - batch["smpl_betas"]).square().sum(-1)
            terms["params"] = terms["params"] + (has * (rot + beta)).sum()
        total = sum(self.weights[name] * value for name, value in terms.items())
        return {**terms, "total": total}
