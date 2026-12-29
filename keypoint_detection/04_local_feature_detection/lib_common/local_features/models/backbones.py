"""Shared pretrained timm backbones of the 04xxx learned methods (exp04004).

For a fair comparison every learned method reads its features from the same
pretrained timm backbone instead of its official one (ResNet-50, VGG19-BN,
small scratch CNNs):

* ``DINOV3`` (DINOv3 ConvNeXt-T) for every method except the ones whose
  selling point is being light;
* ``LIGHT`` (MobileNetV4-Conv-S, ImageNet) for the light methods (P2 ALIKED,
  P3 XFeat), so that they stay light.

The heads and losses stay as in the official methods. A method asks for the
feature maps its official backbone gave (strides and channels) and
``Pyramid`` builds them from the backbone stages:

* a map at stride s >= the finest backbone stride = sum of all backbone
  stages with stride >= s, each reduced by a 1x1 convolution and upsampled
  (bilinear) to stride s, then a 3x3 conv + BatchNorm + ReLU;
* a map at stride s < the finest backbone stride (ConvNeXt starts at 1/4,
  MobileNetV4 at 1/2) also adds a shallow CNN on the image (two 3x3 conv
  blocks per level, max-pool between levels), since the backbone has no
  features that fine.

Shapes: B = batch, C = channels, H x W = image size (any size; the image is
padded to a multiple of 32 and the maps are cropped back to ceil(H / s)).
"""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import nn

DINOV3 = "convnext_tiny.dinov3_lvd1689m"
LIGHT = "mobilenetv4_conv_small.e2400_r224_in1k"


def conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    """3x3 conv (no bias) + BatchNorm + ReLU."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class TimmStages(nn.Module):
    """All stages of a timm backbone (``features_only``) with its own input normalisation.

    Args:
        name: timm model name.
        pretrained: Load the timm weights.
        frozen: No gradients and no BatchNorm updates (e.g. P7, official frozen backbone).
    """

    def __init__(self, name: str, pretrained: bool, frozen: bool = False) -> None:
        super().__init__()
        self.model = timm.create_model(name, pretrained=pretrained, features_only=True)
        self.strides = tuple(self.model.feature_info.reduction())
        self.channels = tuple(self.model.feature_info.channels())
        cfg = self.model.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)
        self.frozen = frozen
        if frozen:
            self.model.requires_grad_(False)

    def train(self, mode: bool = True) -> "TimmStages":
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """(B, 3, H, W) RGB in [0, 1] -> one map per stage (B, C_i, ceil(H / s_i), ceil(W / s_i)).

        The image is padded (replicate, bottom / right) to a multiple of 32 and the maps are cropped back.
        """
        h, w = image.shape[-2:]
        pad_h, pad_w = (-h) % 32, (-w) % 32
        x = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else image
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            maps = self.model((x - self.mean) / self.std)
        return [m[..., :-(-h // s), :-(-w // s)] for m, s in zip(maps, self.strides)]


class Pyramid(nn.Module):
    """Feature maps at the strides and channels a method's head expects, built from a timm backbone.

    Args:
        name: timm model name.
        strides: Requested strides (powers of 2), e.g. (1, 2, 4, 8).
        channels: Channels of each requested map.
        pretrained: Load the timm weights.
        frozen: Freeze the backbone (the 1x1 / 3x3 layers stay trainable).
    """

    def __init__(self, name: str, strides: tuple[int, ...], channels: tuple[int, ...], pretrained: bool,
                 frozen: bool = False) -> None:
        super().__init__()
        self.backbone = TimmStages(name, pretrained, frozen)
        self.strides = tuple(strides)
        finest = self.backbone.strides[0]
        fine = [s for s in self.strides if s < finest]
        assert fine == [2 ** i for i in range(len(fine))], "fine strides must be 1, 2, ... below the backbone"
        # Shallow CNN on the image for the strides below the backbone (O original backbone style).
        stems, c_prev = [], 3
        for s in fine:
            c = channels[self.strides.index(s)]
            stems.append(nn.Sequential(conv_bn_relu(c_prev, c), conv_bn_relu(c, c)))
            c_prev = c
        self.stems = nn.ModuleList(stems)
        # One 1x1 reduction per (requested map, backbone stage with stride >= max(s, finest)).
        self.laterals = nn.ModuleList()
        self.outputs = nn.ModuleList()
        for s, c in zip(self.strides, channels):
            used = [c_b for s_b, c_b in zip(self.backbone.strides, self.backbone.channels) if s_b >= max(s, finest)]
            self.laterals.append(nn.ModuleList(nn.Conv2d(c_b, c, 1, bias=False) for c_b in used))
            self.outputs.append(conv_bn_relu(c, c))

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """(B, 3, H, W) RGB in [0, 1] -> requested maps [(B, c_k, ceil(H / s_k), ceil(W / s_k)), ...]."""
        h, w = image.shape[-2:]
        pad_h, pad_w = (-h) % 32, (-w) % 32
        x = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else image
        stages = self.backbone(x)
        finest = self.backbone.strides[0]
        stems, y = {}, (x - self.backbone.mean) / self.backbone.std
        for i, stem in enumerate(self.stems):
            y = stem(y if i == 0 else F.max_pool2d(y, 2))
            stems[2 ** i] = y
        maps = []
        for s, laterals, output in zip(self.strides, self.laterals, self.outputs):
            size = (x.shape[-2] // s, x.shape[-1] // s)
            used = [f for s_b, f in zip(self.backbone.strides, stages) if s_b >= max(s, finest)]
            fused = stems.get(s, 0)
            for lateral, f in zip(laterals, used):
                f = lateral(f.to(lateral.weight.dtype))
                fused = fused + (F.interpolate(f, size=size, mode="bilinear", align_corners=False)
                                 if f.shape[-2:] != size else f)
            fused = output(fused)
            maps.append(fused[..., :-(-h // s), :-(-w // s)])
        return maps
