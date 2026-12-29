"""P3: Neural Localizer Fields (official: isarandi/nlf, PyTorch part).

Instead of one fixed output channel per point, an MLP (the "field") maps a
point's position on a canonical template to the weights of a 1x1
convolution. Applied to the image features, those weights give the point's
uncertainty map, a 2D metric (x, y) heatmap and a (depth, H, W) volume.
2D image positions and metric relative 3D are fused into camera-space
coordinates by least squares with the crop intrinsics (MeTRAbs). Points
are queried by position, so other categories only need a template.

Shapes: B batch, P queried points, C feature channels, D depth bins,
H x W map, E positional-encoding width.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..schema import PointSchema
from .base import PointModel, build_backbone, to_relative
from .metro import heatmap_to_metric

# --------------------------------------------------------------------------
# Localizer field
# --------------------------------------------------------------------------


class FourierFeatures(nn.Module):
    """Learnable random Fourier features: [sin(Wx), cos(Wx)], W ~ N(0, 12^2)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        """Create the projection.

        Args:
            in_features: Input coordinates (3).
            out_features: Output width (even).
        """
        super().__init__()
        self.linear = nn.Linear(in_features, out_features // 2, bias=False)
        nn.init.normal_(self.linear.weight, std=12.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode coordinates.

        Args:
            x: (..., 3) normalized positions.

        Returns:
            (..., out_features) features.
        """
        projected = self.linear(x)
        return torch.cat((projected.sin(), projected.cos()), -1)


class GPSNet(nn.Module):
    """Position -> approximate Laplacian eigenfunctions of the template.

    It is first fitted (``prepare_nlf_canonical.py``) to the eigenvectors
    of the template's graph Laplacian, a smooth "global point signature"
    that tells points apart by where they lie on the body.
    """

    def __init__(self, nodes: np.ndarray, pos_enc_dim: int = 512, hidden_dim: int = 2048,
                 output_dim: int = 1024) -> None:
        """Build the network and the normalization box of the template.

        Args:
            nodes: (N, 3) template node positions (m).
            pos_enc_dim: Fourier feature width.
            hidden_dim: Hidden width.
            output_dim: Number of eigenfunctions predicted.
        """
        super().__init__()
        low, high = nodes.min(0), nodes.max(0)
        self.register_buffer("center", torch.tensor((low + high) / 2, dtype=torch.float32))
        self.register_buffer("extent", torch.tensor(high - low, dtype=torch.float32))
        self.factor = 1.0 / np.sqrt(pos_enc_dim)
        self.fourier = FourierFeatures(3, pos_enc_dim)
        self.mlp = nn.Sequential(
            nn.Linear(pos_enc_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Encode template positions.

        Args:
            points: (..., 3) template positions.

        Returns:
            (..., output_dim) eigenfunction values.
        """
        normalized = (points - self.center) / self.extent
        return self.mlp(self.fourier(normalized) * self.factor)


class LocalizerField(nn.Module):
    """Template position -> 1x1 convolution weights of that point."""

    def __init__(self, gps: GPSNet, eigenvalues: np.ndarray, posenc_dim: int, hidden: int,
                 hidden_layers: int, link_dim: int, depth: int) -> None:
        """Build the weight-generating MLP.

        Args:
            gps: Template position encoder.
            eigenvalues: Laplacian eigenvalues (without the constant one).
            posenc_dim: Eigenfunctions used (E).
            hidden: Hidden width of the field MLP.
            hidden_layers: Number of hidden layers.
            link_dim: Feature channels C after the link layer.
            depth: Depth bins D.
        """
        super().__init__()
        self.gps = gps
        self.posenc_dim = posenc_dim
        # Higher eigenfunctions vary faster; 1/sqrt(eigenvalue) damps them.
        self.register_buffer(
            "r_sqrt_eigval",
            torch.rsqrt(torch.tensor(eigenvalues[:posenc_dim], dtype=torch.float32)),
        )
        sizes = [posenc_dim] + [hidden] * hidden_layers + [(link_dim + 1) * (depth + 2)]
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.append(nn.GELU())
        self.pred_mlp = nn.Sequential(*layers)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Generate weights.

        Args:
            points: (P, 3) template positions.

        Returns:
            (P, (C + 1) * (D + 2)) weights and biases.
        """
        code = self.gps(points)[..., : self.posenc_dim] * self.r_sqrt_eigval * 0.1
        return self.pred_mlp(code)


# --------------------------------------------------------------------------
# Absolute reconstruction (same logic as the official ``ptu3d``)
# --------------------------------------------------------------------------


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dims: list[int]) -> torch.Tensor:
    """Mean over ``dims`` counting only valid points (point mask broadcast).

    Like the official ``reduce_mean_masked``, the count is the number of
    valid points, not points times coordinates.

    Args:
        x: (B, P, ...) values.
        mask: (B, P) validity.
        dims: Dimensions to reduce (kept with size 1).

    Returns:
        Reduced tensor.
    """
    m = mask.reshape(mask.shape + (1,) * (x.ndim - mask.ndim))
    total = torch.where(m, x, torch.zeros_like(x)).sum(dims, keepdim=True)
    count = m.to(x.dtype).sum(dims, keepdim=True)
    return torch.nan_to_num(total / count)


def within_fov(pixels: torch.Tensor, side: int, stride: int, border: float) -> torch.Tensor:
    """Points inside the crop shrunk by ``border`` strides (centered stride).

    Args:
        pixels: (B, P, 2) crop pixels.
        side: Crop side.
        stride: Map stride.
        border: Border width in strides.

    Returns:
        (B, P) flags.
    """
    low, high = stride * border, side - stride * border
    return ((pixels >= low) & (pixels <= high)).all(-1)


def project_points(points: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Official ``project_pose``: depth clamped at 0.1 m.

    Args:
        points: (B, P, 3) camera frame.
        intrinsics: (B, 3, 3).

    Returns:
        (B, P, 2) pixels.
    """
    rays = points / points[..., 2:].clamp_min(0.1)
    return torch.einsum("bpk,bjk->bpj", rays, intrinsics[:, :2])


def reference_full_perspective(rays: torch.Tensor, relative: torch.Tensor,
                               valid: torch.Tensor) -> torch.Tensor:
    """Translation from the perspective equations, RMS-normalized LSQ.

    Unknown t: for each point, t_xy - ray * t_z = ray * z_rel - xy_rel.
    Both sides are divided by their RMS over valid points for conditioning
    and the normal equations get a 1e-4 ridge (Cholesky solve).

    Args:
        rays: (B, P, 2) normalized image coordinates.
        relative: (B, P, 3) metric offsets from the unknown reference.
        valid: (B, P) points used.

    Returns:
        (B, 3) reference position.
    """
    b, p, _ = rays.shape
    scale_2d = torch.sqrt(masked_mean(rays.square(), valid, [1, 2]) + 1e-10)
    target = rays * relative[..., 2:] - relative[..., :2]
    scale_target = torch.sqrt(masked_mean(target.square(), valid, [1, 2]) + 1e-10)
    eye = torch.eye(2, device=rays.device, dtype=rays.dtype).repeat(b, p, 1)  # (B, 2P, 2)
    design = torch.cat((eye, -(rays / scale_2d).reshape(b, p * 2, 1)), 2)  # (B, 2P, 3)
    rhs = (target / scale_target).reshape(b, p * 2, 1)
    weights = torch.repeat_interleave(valid.to(rays.dtype) + 1e-8, 2, 1)[..., None]
    gram = (weights * design).mT @ design
    gram = gram + 1e-4 * torch.eye(3, device=rays.device, dtype=rays.dtype)
    chol, _ = torch.linalg.cholesky_ex(gram)
    solution = torch.cholesky_solve((weights * design).mT @ rhs, chol)[..., 0]
    return torch.cat(
        (solution[:, :2] * scale_target[:, 0, 0, None],
         solution[:, 2:] * (scale_target / scale_2d)[:, 0, 0, None]), 1
    )


def reference_weak_perspective(rays: torch.Tensor, relative: torch.Tensor,
                               valid: torch.Tensor) -> torch.Tensor:
    """Translation from matching the 2D and 3D spreads (early training).

    Args:
        rays: (B, P, 2) normalized image coordinates.
        relative: (B, P, 3) metric offsets.
        valid: (B, P) points used.

    Returns:
        (B, 3) reference position.
    """

    def mean_std(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = masked_mean(x, valid, [1])
        sq = torch.where(valid[..., None], (x - mean).square(), torch.zeros_like(x))
        count = valid.to(x.dtype).sum(1)[:, None, None]
        return mean, torch.sqrt(torch.nan_to_num(sq.sum((1, 2), keepdim=True) / count) + 1e-10)

    mean_3d, std_3d = mean_std(relative[..., :2])
    mean_2d, std_2d = mean_std(rays)
    std_2d, std_3d = std_2d.clamp_min(1e-5), std_3d.clamp_min(1e-5)
    old_mean = masked_mean(relative, valid, [1])
    depth = torch.nan_to_num(std_3d / std_2d)
    new_mean = torch.cat((mean_2d, torch.ones_like(mean_2d[..., :1])), -1) * depth
    return (new_mean - old_mean)[:, 0]


def reconstruct_absolute(pixels: torch.Tensor, relative: torch.Tensor, intrinsics: torch.Tensor,
                         side: int, stride: int, mix_3d: torch.Tensor | float,
                         weak: bool, valid: torch.Tensor | None, border1: float,
                         border2: float, mix_based_on_3d: bool) -> torch.Tensor:
    """Camera-space points from 2D pixels and metric relative 3D.

    Inside the field of view the result mixes "translate the 3D shape" and
    "back-project the 2D point at its depth"; outside it uses the 3D shape.

    Args:
        pixels: (B, P, 2) predicted crop pixels.
        relative: (B, P, 3) predicted metric offsets.
        intrinsics: (B, 3, 3) crop intrinsics.
        side: Crop side.
        stride: Map stride.
        mix_3d: Weight of the 3D-based estimate inside the view.
        weak: Use the weak-perspective reference.
        valid: Optional (B, P) points trusted for the reference.
        border1: Border (strides) for points used in the reference.
        border2: Border (strides) for the final mix decision.
        mix_based_on_3d: Decide the mix from the 3D-based projection.

    Returns:
        (B, P, 3) camera-space points (m).
    """
    homogeneous = torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1)
    rays = (homogeneous @ torch.linalg.inv(intrinsics.to(pixels.dtype)).mT)[..., :2]
    use = within_fov(pixels, side, stride, border1)
    if valid is not None:
        use = use & valid
    solve = reference_weak_perspective if weak else reference_full_perspective
    ref = solve(rays, relative, use)
    from_3d = relative + ref[:, None]
    depth = relative[..., 2] + ref[:, 2:]
    from_2d = torch.cat((rays, torch.ones_like(rays[..., :1])), -1) * depth[..., None]
    from_2d = mix_3d * from_3d + (1 - mix_3d) * from_2d
    decide = project_points(from_3d if mix_based_on_3d else from_2d, intrinsics)
    inside = within_fov(decide, side, stride, border2) & (from_3d[..., 2] > 0.001)
    return torch.where(inside[..., None], from_2d, from_3d)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def soft_argmax_2d(logits: torch.Tensor) -> torch.Tensor:
    """Expected (x, y) in [0, 1] of a softmax over (H, W).

    Args:
        logits: (B, P, H, W).

    Returns:
        (B, P, 2).
    """
    h, w = logits.shape[-2:]
    prob = logits.flatten(2).softmax(-1).unflatten(2, (h, w))
    xs = torch.linspace(0, 1, w, device=logits.device, dtype=prob.dtype)
    ys = torch.linspace(0, 1, h, device=logits.device, dtype=prob.dtype)
    return torch.stack((prob.sum(2) @ xs, prob.sum(3) @ ys), -1)


class NeuralLocalizerField(PointModel):
    """NLF head on the common backbone, joints queried at template positions."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build backbone, link layer and the localizer field.

        Args:
            schema: Point definition with ``canonical`` template positions.
            config: Run configuration (nlf_canonical file, sizes, schedule).

        Raises:
            ValueError: The schema has no template positions.
        """
        super().__init__(schema)
        if schema.canonical is None:
            raise ValueError("NLF queries points by template position (schema.canonical)")
        self.backbone = build_backbone(config, (32,))
        self.side = config["input_size"][0]
        self.stride = 32
        self.depth = config.get("depth", 8)
        self.box_size = config.get("box_size_m", 2.2)
        self.link_dim = config.get("link_dim", 512)
        self.uncert_bias = config.get("uncert_bias", 0.0)
        self.uncert_bias2 = config.get("uncert_bias2", 0.001)
        self.mix_3d_test = config.get("mix_3d_inside_fov", 0.5)
        self.absloss_factor = config.get("absloss_factor", 0.1)
        self.eigval_regul = config.get("lbo_eigval_regul", 1e-4)
        # Step counts of the official schedule, rescaled by the run length.
        self.full_perspective_start = config.get("full_perspective_start_step", 5000)
        self.absloss_start = config.get("absloss_start_step", 5000)
        self.uncertainty_gate_start = config.get("uncertainty_gate_start_step", 0)
        self.register_buffer("step", torch.zeros((), dtype=torch.long))
        self.link = nn.Sequential(
            nn.Conv2d(self.backbone.channels[0], self.link_dim, 1, bias=False),
            nn.BatchNorm2d(self.link_dim),
            nn.SiLU(),
        )
        canonical = np.load(config["nlf_canonical"]) if "nlf_canonical" in config else None
        nodes = canonical["nodes"] if canonical is not None else np.asarray(schema.canonical)
        eigenvalues = (
            canonical["eigenvalues"][1:] if canonical is not None
            else np.ones(config.get("posenc_dim", 1024))
        )
        gps = GPSNet(nodes, output_dim=config.get("posenc_dim", 1024))
        if "nlf_gps" in config:
            # Fitted to the template's Laplacian eigenvectors beforehand.
            gps.load_state_dict(torch.load(config["nlf_gps"], map_location="cpu", weights_only=True))
        self.field = LocalizerField(
            gps, eigenvalues, config.get("posenc_dim", 1024), config.get("field_hidden", 384),
            config.get("field_hidden_layers", 1), self.link_dim, self.depth,
        )
        # Query positions must live in the same canonical space as the GPS
        # (prepare_nlf_canonical.py stores them); else the schema template.
        queries = canonical["queries"] if canonical is not None and "queries" in canonical else schema.canonical
        self.register_buffer("queries", torch.tensor(np.asarray(queries), dtype=torch.float32))

    def update_state(self) -> None:
        """Count optimizer steps (the schedule switches depend on it)."""
        self.step += 1

    def heads(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Apply the generated 1x1 convolution and decode.

        Args:
            images: (B, 3, H, W).

        Returns:
            Pixels (B, P, 2), metric relative (B, P, 3), uncertainty (B, P).
        """
        features = self.link(self.backbone(images)[0])  # (B, C, h, w)
        weights = self.field(self.queries)  # (P, (C + 1) * (D + 2))
        weights = rearrange(weights, "p (c o) -> p c o", o=self.depth + 2)
        logits = torch.einsum("bchw,pco->bpohw", features, weights[:, :-1]) + rearrange(
            weights[:, -1], "p o -> 1 p o 1 1"
        )
        logits = logits.float()
        uncertainty_map = logits[:, :, 0]
        metric_xy = soft_argmax_2d(logits[:, :, 1])
        volume = rearrange(logits[:, :, 2:], "b p d h w -> b p (d h w)").softmax(-1)
        volume = volume.unflatten(2, (self.depth, *logits.shape[-2:]))  # (B, P, D, h, w)
        heatmap = volume.sum(2)
        uncertainty = torch.einsum("bphw,bphw->bp", uncertainty_map, heatmap.detach())
        uncertainty = F.softplus(uncertainty + self.uncert_bias) + self.uncert_bias2
        h, w = logits.shape[-2:]
        axes = [torch.linspace(0, 1, n, device=logits.device) for n in (w, h, self.depth)]
        coords25d = torch.stack(
            (heatmap.sum(2) @ axes[0], heatmap.sum(3) @ axes[1], volume.sum((3, 4)) @ axes[2]), -1
        )
        last_center = (self.side - 1) - ((self.side - 1) % self.stride)
        pixels = coords25d[..., :2] * last_center + self.stride // 2
        relative = heatmap_to_metric(
            torch.cat((metric_xy, coords25d[..., 2:]), -1), self.side, self.stride, self.box_size
        )
        return pixels, relative, uncertainty

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Predict camera-space points.

        Args:
            batch: Batch with images, intrinsics and (training) points.

        Returns:
            relative (B, P, 3), absolute (B, P, 3) and uncertainty (B, P).
        """
        pixels, relative, uncertainty = self.heads(batch["images"])
        step = int(self.step)
        if self.training:
            mix = torch.rand(pixels.shape[0], 1, 1, device=pixels.device)
            true_pixels = project_points(batch["points"], batch["intrinsics"])
            valid = within_fov(true_pixels, self.side, self.stride, 0.0)
            if step >= self.uncertainty_gate_start:
                valid = valid & (uncertainty < 0.3)
            absolute = reconstruct_absolute(
                pixels, relative, batch["intrinsics"], self.side, self.stride, mix,
                step < self.full_perspective_start, valid, 1.0, 0.55, False,
            )
        else:
            absolute = reconstruct_absolute(
                pixels, relative, batch["intrinsics"], self.side, self.stride, self.mix_3d_test,
                False, uncertainty < 0.3, 1.0, 0.6, True,
            )
        return {
            "relative": to_relative(absolute, self.schema),
            "absolute": absolute,
            "uncertainty": uncertainty,
        }

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Official 3D-annotated loss: relative + 2D + delayed absolute, NLL.

        Args:
            output: Forward outputs.
            batch: Dataset batch (camera-space ``points``).

        Returns:
            Named losses.
        """
        true, pred, uncert = batch["points"], output["absolute"], output["uncertainty"]
        diff = true - pred
        loss3d = nll_norm(diff - diff.mean(1, keepdim=True), uncert).mean()
        absdiff = diff.abs()
        far_scale = (5.0 / true[..., 2:].abs()).clamp_max(1.0)
        absdiff = torch.cat((absdiff[..., :2], absdiff[..., 2:] * far_scale), -1)
        far = true[..., 2] > 0.3
        loss_abs = masked_select_mean(nll_norm(absdiff, uncert * 4.0), far)
        pred_2d = project_points(pred, batch["intrinsics"])
        true_2d = project_points(true, batch["intrinsics"])
        border = -20 * (self.side / 256)
        near = (
            within_fov(pred_2d, self.side, self.stride, border) & (pred[..., 2] > 0.001)
            & within_fov(true_2d, self.side, self.stride, border) & (true[..., 2] > 0.001)
        )
        scale_2d = self.box_size / self.side
        loss2d = masked_select_mean(nll_norm((true_2d - pred_2d) * scale_2d, uncert), far & near)
        if int(self.step) < self.absloss_start:
            loss_abs = loss_abs.detach() if torch.isfinite(loss_abs) else torch.zeros_like(loss_abs)
        regul = self.field.pred_mlp[0].weight.square().sum(0).mean()
        total = loss3d + loss2d + self.absloss_factor * loss_abs
        total = torch.nan_to_num(total) + self.eigval_regul * regul
        return {"loss3d": loss3d, "loss2d": loss2d, "loss3d_abs": loss_abs,
                "eigval_regul": regul, "total": total}


def nll_norm(x: torch.Tensor, uncert: torch.Tensor) -> torch.Tensor:
    """Official ``custom_norm`` with nll_loss, beta_nll = 1, charb_eps = 0.

    (||x / u|| / dim + sqrt(dim) * log u) * u.detach(): a Laplace-like
    negative log-likelihood, re-weighted by the detached uncertainty
    (beta-NLL) so that uncertain points do not dominate.

    Args:
        x: (B, P, dim) errors.
        uncert: (B, P) uncertainties.

    Returns:
        (B, P) per-point loss.
    """
    dim = x.shape[-1]
    charbonnier = torch.linalg.norm(x / uncert[..., None], dim=-1) / dim
    return (charbonnier + dim**0.5 * torch.log(uncert)) * uncert.detach()


def masked_select_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the selected entries (NaN when none, as official).

    Args:
        x: (B, P) values.
        mask: (B, P) selection.

    Returns:
        Scalar.
    """
    return torch.masked_select(x, mask).mean()
