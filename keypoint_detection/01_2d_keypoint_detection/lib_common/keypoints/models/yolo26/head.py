"""YOLO26 pose head: two identical prediction branches and a shared residual flow.

Every anchor (feature cell) predicts one box, one person score, and K points.

- ``one_to_many``: trained with several positive anchors per person (dense
  supervision). Used only during training.
- ``one_to_one``: trained with one positive anchor per person, so its top
  scores need no NMS. It starts as an exact copy of ``one_to_many`` and sees
  detached features, so it does not change the shared neck. Used at inference.

Raw outputs (cell units, before strides): box side distances, score logits,
point offsets from the anchor plus a visibility logit, and per-point scale
logits for the residual log-likelihood loss.

Shapes: B = batch, A = anchors over all levels, K = points, C = channels.
"""

from __future__ import annotations

import copy
import math

import torch
from einops import rearrange
from torch import nn

from ..blocks.flow import ResidualFlow
from .geometry import make_anchors
from .layers import ConvBN, depthwise


class PoseBranch(nn.Module):
    """Per-level box, score, and point predictors of one branch."""

    def __init__(self, channels: tuple[int, ...], num_keypoints: int):
        """Create the per-level predictors.

        Args:
            channels: Channels of each neck level.
            num_keypoints: Points per person K.
        """
        super().__init__()
        box_width = max(16, channels[0] // 4, 4)
        score_width = max(channels[0], 1)
        pose_width = max(channels[0] // 4, num_keypoints * 5)
        self.num_keypoints = num_keypoints
        self.box = nn.ModuleList(
            nn.Sequential(ConvBN(c, box_width, 3), ConvBN(box_width, box_width, 3), nn.Conv2d(box_width, 4, 1))
            for c in channels
        )
        self.score = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(depthwise(c, c, 3), ConvBN(c, score_width)),
                nn.Sequential(depthwise(score_width, score_width, 3), ConvBN(score_width, score_width)),
                nn.Conv2d(score_width, 1, 1),
            )
            for c in channels
        )
        self.pose = nn.ModuleList(
            nn.Sequential(ConvBN(c, pose_width, 3), ConvBN(pose_width, pose_width, 3)) for c in channels
        )
        self.point = nn.ModuleList(nn.Conv2d(pose_width, num_keypoints * 3, 1) for _ in channels)
        self.scale = nn.ModuleList(nn.Conv2d(pose_width, num_keypoints * 2, 1) for _ in channels)

    def init_biases(self, strides: tuple[float, ...]) -> None:
        """Start box distances at 2 cells and scores at about 5 people per 640^2 image.

        Args:
            strides: Pixel stride of each level.
        """
        for box, score, stride in zip(self.box, self.score, strides):
            nn.init.constant_(box[-1].bias, 2.0)
            nn.init.constant_(score[-1].bias, math.log(5 / (640 / stride) ** 2))

    def forward(self, features: list[torch.Tensor], with_scales: bool) -> dict[str, torch.Tensor]:
        """Predict raw values on all levels.

        Args:
            features: Neck maps, (B, C_l, H_l, W_l) per level.
            with_scales: Also predict point scale logits (training only).

        Returns:
            boxes (B, A, 4), scores (B, A), points (B, A, K, 3), and optionally
            scales (B, A, K, 2).
        """
        flat = lambda maps, pattern, **axes: torch.cat([rearrange(m, pattern, **axes) for m in maps], dim=1)
        poses = [pose(x) for pose, x in zip(self.pose, features)]
        # Point channels are point-major: (x, y, visibility) of point 0, then point 1, ...
        per_point = dict(pattern="b (k c) h w -> b (h w) k c", k=self.num_keypoints)
        output = {
            "boxes": flat([box(x) for box, x in zip(self.box, features)], "b c h w -> b (h w) c"),
            "scores": flat([score(x) for score, x in zip(self.score, features)], "b 1 h w -> b (h w)"),
            "points": flat([point(p) for point, p in zip(self.point, poses)], **per_point),
        }
        if with_scales:
            output["scales"] = flat([scale(p) for scale, p in zip(self.scale, poses)], **per_point)
        return output


REFERENCE_NAMES = {"cv2": "box", "cv3": "score", "cv4": "pose", "cv4_kpts": "point", "cv4_sigma": "scale"}
REFERENCE_FLOW_NAMES = {"s": "scales", "t": "translations", "mask": "masks"}


def rename_reference_keys(state: dict, prefix: str = "") -> None:
    """Rename head keys of the official layout (also used by runs before 2026-12-25) in place.

    ``cv2/cv3/cv4/cv4_kpts/cv4_sigma`` (with ``one2one_`` for the second branch)
    become the branch modules here; ``flow_model.s/t/mask`` become the flow's
    ``scales/translations/masks``; the unused prior buffers ``loc/cov`` are dropped.

    Args:
        state: State dict to edit.
        prefix: Prefix of the head inside ``state`` (e.g. "head.").
    """
    for key in [key for key in state if key.startswith(prefix)]:
        module, rest = key[len(prefix) :].split(".", 1)
        if module == "flow_model":
            first, dot, tail = rest.partition(".")
            if first in REFERENCE_FLOW_NAMES:
                state[f"{prefix}flow.{REFERENCE_FLOW_NAMES[first]}{dot}{tail}"] = state[key]
            del state[key]
        elif module.removeprefix("one2one_") in REFERENCE_NAMES:
            branch = "one_to_one" if module.startswith("one2one_") else "one_to_many"
            state[f"{prefix}{branch}.{REFERENCE_NAMES[module.removeprefix('one2one_')]}.{rest}"] = state.pop(key)


class Pose26Head(nn.Module):
    """Both branches, the anchor grid, and the residual flow used by the loss."""

    def __init__(self, channels: tuple[int, ...], num_keypoints: int, strides: tuple[float, ...] = (8.0, 16.0, 32.0)):
        """Create the branches.

        Args:
            channels: Channels of each neck level.
            num_keypoints: Points per person K.
            strides: Pixel stride of each level.
        """
        super().__init__()
        self.strides = strides
        self.num_keypoints = num_keypoints
        self.one_to_many = PoseBranch(channels, num_keypoints)
        self.one_to_many.init_biases(strides)
        self.one_to_one = copy.deepcopy(self.one_to_many)
        self.flow = ResidualFlow(activation=nn.SiLU, small_init=True)

    def forward(self, features: list[torch.Tensor]) -> dict:
        """Run the branches.

        Args:
            features: Neck maps at ``self.strides``.

        Returns:
            ``one_to_one`` raw outputs (and ``one_to_many`` in training), the
            anchor ``points`` (A, 2) in cell units, ``anchor_strides`` (A, 1),
            and ``image_size`` (height, width) in pixels.
        """
        sizes = [tuple(x.shape[-2:]) for x in features]
        points, anchor_strides = make_anchors(sizes, self.strides, features[0].device)
        output = {
            "points": points,
            "anchor_strides": anchor_strides,
            "image_size": (sizes[0][0] * self.strides[0], sizes[0][1] * self.strides[0]),
        }
        if self.training:
            output["one_to_many"] = self.one_to_many(features, with_scales=True)
            output["one_to_one"] = self.one_to_one([x.detach() for x in features], with_scales=True)
        else:
            output["one_to_one"] = self.one_to_one(features, with_scales=False)
        return output
