"""2D stage S0 and the 2D -> 3D lifting models O3 and P1.

Lifting models read 2D points, not pixels. They are trained on the
ground-truth 2D points of the training crops (the 2D stage was trained on
the same images, so its training-set predictions would be unrealistically
good), and evaluated either on the frozen 2D stage's predictions (the real
setting) or on ground-truth 2D (the upper bound of the lifting part).
Shapes: B batch, K points.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from ..schema import PointSchema
from ..shared2d import OffsetKeypointModel, OffsetLoss
from .base import PointModel, build_backbone, to_relative


class TwoDStage(PointModel):
    """S0: the 2D experiments' Gaussian map + local offset model (exp01004 O4).

    Trained on the 2D projections of the training points; produces the 2D
    input of every lifting method.
    """

    task = "2d"

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build the 2D model and its loss.

        Args:
            schema: Point definition.
            config: Run configuration (width, sigma_pixels, input_size).
        """
        super().__init__(schema)
        backbone = build_backbone(config, (4, 8, 16, 32))
        self.model = OffsetKeypointModel(
            backbone, backbone.channels, self.num_points, config.get("width", 128)
        )
        h, w = config["input_size"]
        sigma = config.get("sigma_pixels", 8.0)
        self.criterion = OffsetLoss((sigma / w, sigma / h))

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Predict 2D points.

        Args:
            batch: Batch with images.

        Returns:
            coordinates (B, K, 2) in [0, 1] plus the maps for the loss.
        """
        return self.model(batch["images"])

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """2D map and offset losses on points inside the crop.

        Args:
            output: Forward outputs.
            batch: Dataset batch.

        Returns:
            Named losses.
        """
        targets = {
            "coordinates": batch["coordinates"],
            "known": torch.ones_like(batch["inside"]),
            "inside": batch["inside"],
        }
        return self.criterion(output, targets)


def load_two_d_stage(schema: PointSchema, config: dict, checkpoint: Path) -> TwoDStage:
    """Frozen S0 from its best checkpoint.

    Args:
        schema: Point definition.
        config: The S0 run configuration.
        checkpoint: Path of S0's ``best.pt``.

    Returns:
        The model in eval mode without gradients.
    """
    stage = TwoDStage(schema, {**config, "pretrained": False})
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    stage.load_state_dict(state["model"])
    stage.requires_grad_(False)
    return stage.eval()


class LiftingModel(PointModel):
    """Base of the lifting methods: chooses the 2D input.

    Attributes:
        stage: Frozen 2D stage used when evaluating on predicted 2D.
        use_stage: Whether evaluation reads the stage's predictions.
    """

    needs_images = False

    def __init__(self, schema: PointSchema) -> None:
        """No 2D stage until ``attach_stage`` is called.

        Args:
            schema: Point definition.
        """
        super().__init__(schema)
        self.stage: TwoDStage | None = None
        self.use_stage = False

    def attach_stage(self, stage: TwoDStage) -> None:
        """Evaluate on the stage's predicted 2D points from now on.

        Args:
            stage: Frozen 2D model.
        """
        self.stage = stage
        self.use_stage = True
        self.needs_images = True

    def train(self, mode: bool = True) -> LiftingModel:
        """Keep the frozen stage in eval mode.

        Args:
            mode: Training mode of the lifting network.

        Returns:
            This model.
        """
        super().train(mode)
        if self.stage is not None:
            self.stage.eval()
        return self

    def input_2d(self, batch: dict) -> torch.Tensor:
        """2D points in [0, 1] crop coordinates.

        Args:
            batch: Dataset batch.

        Returns:
            (B, K, 2) ground truth while training, else the stage's output
            if one is attached.
        """
        if self.use_stage and not self.training:
            with torch.no_grad():
                return self.stage(batch)["coordinates"]
        return batch["coordinates"]


class MLPLifter(LiftingModel):
    """O3: centered 2D points -> MLP -> relative 3D (L1)."""

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build the MLP.

        Args:
            schema: Point definition.
            config: Run configuration (hidden width).
        """
        super().__init__(schema)
        width = config.get("hidden", 1024)
        k = self.num_points
        self.net = nn.Sequential(
            nn.Linear(k * 2, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, k * 3),
        )

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Lift the 2D points.

        Args:
            batch: Dataset batch.

        Returns:
            relative (B, K, 3).
        """
        points = self.input_2d(batch)
        # Remove the 2D position of the origin; the crop already fixes scale.
        centered = points - points[:, list(self.schema.root_indices)].mean(1, keepdim=True)
        out = self.net(rearrange(centered, "b k c -> b (k c)"))
        return {"relative": to_relative(rearrange(out, "b (k c) -> b k c", c=3), self.schema)}


class MaxNormLinear(nn.Linear):
    """Linear layer whose whole weight is rescaled to Frobenius norm <= 1.

    Same as the official ``tf.clip_by_norm(w, 1)`` inside the graph: the
    stored weight is free, the used weight is ``w * min(1, 1 / ||w||)``.
    """

    def __init__(self, in_features: int, out_features: int, max_norm: bool) -> None:
        """Kaiming truncated-normal init of weight and bias, as official.

        Args:
            in_features: Input width.
            out_features: Output width.
            max_norm: Apply the norm clip.
        """
        super().__init__(in_features, out_features)
        self.max_norm = max_norm
        # Official: truncated_normal(shape) * sqrt(2 / shape[0]); shape[0]
        # is the input width for weights and the output width for biases.
        with torch.no_grad():
            nn.init.trunc_normal_(self.weight, std=1.0, a=-2.0, b=2.0)
            self.weight.mul_((2.0 / in_features) ** 0.5)
            nn.init.trunc_normal_(self.bias, std=1.0, a=-2.0, b=2.0)
            self.bias.mul_((2.0 / out_features) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the (clipped) affine map.

        Args:
            x: (B, in) input.

        Returns:
            (B, out) output.
        """
        weight = self.weight
        if self.max_norm:
            weight = weight * torch.clamp(1.0 / weight.norm(), max=1.0)
        return F.linear(x, weight, self.bias)


class SimpleBaseline3D(LiftingModel):
    """P1: Martinez et al. 2017 (official: una-dinosauria/3d-pose-baseline).

    z-scored 2D -> Linear(1024)+BN+ReLU+Dropout -> 2 residual blocks of two
    such layers -> Linear -> z-scored 3D, MSE on the z-scored 3D. The
    official run uses residual, batch norm, max-norm, dropout 0.5.
    """

    def __init__(self, schema: PointSchema, config: dict) -> None:
        """Build the network with the official sizes.

        Args:
            schema: Point definition.
            config: Run configuration (linear_size, num_layers, dropout).
        """
        super().__init__(schema)
        size = config.get("linear_size", 1024)
        self.dropout = config.get("dropout", 0.5)
        self.max_norm = config.get("max_norm", True)
        k = self.num_points
        self.inner = MaxNormLinear(k * 2, size, self.max_norm)
        self.inner_norm = nn.BatchNorm1d(size, momentum=0.01, eps=1e-3)
        self.blocks = nn.ModuleList()
        for _ in range(config.get("num_layers", 2)):
            self.blocks.append(nn.ModuleList([
                MaxNormLinear(size, size, self.max_norm), nn.BatchNorm1d(size, momentum=0.01, eps=1e-3),
                MaxNormLinear(size, size, self.max_norm), nn.BatchNorm1d(size, momentum=0.01, eps=1e-3),
            ]))
        self.outer = MaxNormLinear(size, k * 3, self.max_norm)
        # z-score statistics of the training data (set by fit_statistics).
        self.register_buffer("mean_2d", torch.zeros(k * 2))
        self.register_buffer("std_2d", torch.ones(k * 2))
        self.register_buffer("mean_3d", torch.zeros(k * 3))
        self.register_buffer("std_3d", torch.ones(k * 3))

    def fit_statistics(self, data: dict) -> None:
        """Per-dimension mean and std of the training 2D and 3D points.

        Args:
            data: Stacked training arrays; uses coordinates (N, K, 2) and
                relative (N, K, 3).
        """
        coordinates = torch.as_tensor(data["coordinates"])
        relative = torch.as_tensor(data["relative"])
        flat_2d = rearrange(coordinates, "n k c -> n (k c)").double()
        flat_3d = rearrange(relative, "n k c -> n (k c)").double()
        self.mean_2d.copy_(flat_2d.mean(0))
        self.std_2d.copy_(flat_2d.std(0).clamp_min(1e-8))
        self.mean_3d.copy_(flat_3d.mean(0))
        # The origin is exactly zero in every sample; keep its std at 1.
        std = flat_3d.std(0)
        self.std_3d.copy_(torch.where(std < 1e-8, torch.ones_like(std), std))

    def _layer(self, x: torch.Tensor, linear: nn.Module, norm: nn.Module) -> torch.Tensor:
        """Linear -> BN -> ReLU -> dropout.

        Args:
            x: (B, C) input.
            linear: Affine layer.
            norm: Batch norm.

        Returns:
            (B, C') output.
        """
        return F.dropout(F.relu(norm(linear(x))), self.dropout, self.training)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Lift z-scored 2D points.

        Args:
            batch: Dataset batch.

        Returns:
            relative (B, K, 3) in meters and the z-scored output for the loss.
        """
        x = rearrange(self.input_2d(batch), "b k c -> b (k c)")
        y = self._layer((x - self.mean_2d) / self.std_2d, self.inner, self.inner_norm)
        for first, first_norm, second, second_norm in self.blocks:
            y = y + self._layer(self._layer(y, first, first_norm), second, second_norm)
        z = self.outer(y)
        points = rearrange(z * self.std_3d + self.mean_3d, "b (k c) -> b k c", c=3)
        return {"relative": to_relative(points, self.schema), "normalized": z}

    def compute_loss(self, output: dict, batch: dict) -> dict[str, torch.Tensor]:
        """Official objective: MSE of the z-scored 3D points.

        Args:
            output: Forward outputs.
            batch: Dataset batch.

        Returns:
            Named losses.
        """
        target = (rearrange(batch["relative"], "b k c -> b (k c)") - self.mean_3d) / self.std_3d
        loss = F.mse_loss(output["normalized"], target)
        return {"normalized_mse": loss, "total": loss}
