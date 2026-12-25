"""ED-Pose (explicit box detection for multi-person pose) on a common backbone.

backbone (3 levels, strides 8/16/32) -> 1x1 projections (+ one stride-2 level)
-> :class:`Transformer` -> per-layer person scores, person boxes, and keypoints.
Before the group expansion each layer predicts one box per query and no
keypoints (zeros); after it, each group predicts a person box and K keypoint
centers. Keypoints carry no visibility prediction (the value is sigmoid(1)).

Training outputs follow the reference loss format: ``pred_logits`` (B, Q, 1),
``pred_boxes`` (B, Q, 4), ``pred_keypoints`` (B, Q, 3 K) laid out as
(x_1, y_1, ..., x_K, y_K, v_1, ..., v_K), plus ``aux_outputs`` (earlier layers),
``interm_outputs`` (encoder proposals), and denoising predictions.

Shapes: B = batch, Q = person predictions, T = denoising queries, K = keypoints, C = channels.
"""

from __future__ import annotations

import copy
import math

import torch
from einops import rearrange
from torch import nn

from ...interfaces import KeypointOutput
from ..base import KeypointModel
from .denoising import denoising_queries
from .layers import MLP, image_position_embedding, inverse_sigmoid
from .transformer import Transformer

HEAD_COPIES = ("bbox_embed", "class_embed", "pose_embed", "pose_hw_embed")


def instance_targets(batch: dict, input_size: tuple[int, int]) -> list[dict]:
    """Common padded targets -> per-image target dicts of the reference loss.

    Args:
        batch: Common targets with (B, M, ...) instance tensors.
        input_size: (height, width).

    Returns:
        Per image: ``labels`` (n,), ``boxes`` (n, 4) normalized centers/sizes,
        ``keypoints`` (n, 3 K) = normalized pixel-index positions (0 when
        unusable) then usable flags, ``area`` (n,).
    """
    height, width = input_size
    shift = batch["coordinates"].new_tensor([0.5 / width, 0.5 / height])  # pixel centers -> pixel indices
    targets = []
    for i, valid in enumerate(batch["instance_valid"]):
        boxes = batch["boxes"][i, valid]
        known = batch["known"][i, valid] & batch["inside"][i, valid]
        xy = torch.where(known[..., None], batch["coordinates"][i, valid] - shift, 0.0)
        area = batch["areas"][i, valid] if "areas" in batch else boxes[:, 2:].prod(-1)
        targets.append(
            {
                "labels": torch.zeros(len(boxes), dtype=torch.long, device=boxes.device),
                "boxes": boxes,
                "keypoints": torch.cat([xy.flatten(1), known.float()], -1),
                "area": area,
            }
        )
    return targets


class EDPoseKeypointModel(KeypointModel):
    """ED-Pose with the common backbone and output interface."""

    def __init__(
        self,
        backbone: nn.Module,
        channels: tuple[int, ...],
        num_keypoints: int,
        width: int = 256,
        queries: int = 900,
        input_size: tuple[int, int] = (256, 192),
    ):
        """Create the model (reference settings; widths below 256 use a small test configuration).

        Args:
            backbone: Module returning feature maps (the last three are used).
            channels: Channels of the backbone maps.
            num_keypoints: K.
            width: Transformer width C.
            queries: Person queries taken from the encoder proposals.
            input_size: Network input (height, width).
        """
        super().__init__()
        small = width < 256
        self.num_body_points, self.num_queries, self.num_group = num_keypoints, queries, min(100, queries)
        self.num_classes, self.nheads, self.num_box_decoder_layers = 1, 8, 2
        self.dn_number = 4 if small else 100
        self.dn_label_noise_ratio, self.dn_box_noise_scale, self.dn_labelbook_size = 0.5, 0.4, 100
        self.input_size = input_size
        decoder_layers = 3 if small else 6
        self.transformer = Transformer(
            width, self.nheads, queries,
            encoder_layers=1 if small else 6, decoder_layers=decoder_layers, ffn=width * 4 if small else 2048,
            levels=4, points=4, num_keypoints=num_keypoints,
            box_layers=self.num_box_decoder_layers, groups=self.num_group,
        )
        self.label_enc = nn.Embedding(self.dn_labelbook_size + 1, width)
        projection = lambda c, **conv: nn.Sequential(nn.Conv2d(c, width, **conv), nn.GroupNorm(min(32, width), width))
        self.input_proj = nn.ModuleList(
            [*(projection(c, kernel_size=1) for c in channels[-3:]),
             projection(channels[-1], kernel_size=3, stride=2, padding=1)]
        )
        for layer in self.input_proj:
            nn.init.xavier_uniform_(layer[0].weight)
            nn.init.zeros_(layer[0].bias)
        self.backbone = backbone

        score = nn.Linear(width, 1)
        nn.init.constant_(score.bias, -math.log((1 - 0.01) / 0.01))  # initial person probability 0.01
        box = MLP(width, width, 4, 3)
        point = MLP(width, width, 2, 3)
        for head in (box, point):  # start at the reference box / point
            nn.init.zeros_(head.layers[-1].weight)
            nn.init.zeros_(head.layers[-1].bias)
        size = MLP(width, width, 2, 3)
        point_layers = decoder_layers - self.num_box_decoder_layers
        self.bbox_embed = nn.ModuleList(copy.deepcopy(box) for _ in range(decoder_layers))
        self.class_embed = nn.ModuleList(copy.deepcopy(score) for _ in range(decoder_layers))
        # One more point head than point layers: the last is used for the group expansion.
        self.pose_embed = nn.ModuleList(copy.deepcopy(point) for _ in range(point_layers + 1))
        self.pose_hw_embed = nn.ModuleList([size] * point_layers)  # one head shared by all point layers
        self.transformer.enc_out_bbox_embed = copy.deepcopy(box)
        self.transformer.enc_out_class_embed = copy.deepcopy(score)
        self._targets = None
        self._register_load_state_dict_pre_hook(self._rename_legacy_keys)

    @staticmethod
    def _rename_legacy_keys(state: dict, prefix: str, *args) -> None:
        """Map checkpoints of the earlier layout (runs before 2026-12-25) in place.

        That layout wrapped everything in ``core``, the backbone in
        ``backbone.extractor``, and registered the prediction heads a second time
        under ``transformer.decoder``.
        """
        for key in [key for key in state if key.startswith(prefix + "core.")]:
            name = key[len(prefix + "core.") :].replace("backbone.extractor.", "backbone.", 1)
            if not name.startswith(tuple(f"transformer.decoder.{head}." for head in HEAD_COPIES)):
                state[prefix + name] = state[key]
            del state[key]

    @property
    def point_box_head(self) -> nn.Module:
        """Last layer of the expansion keypoint head."""
        return self.pose_embed[-1].layers[-1]

    @property
    def box_head(self) -> nn.Module:
        """Last layer of the final person box head."""
        return self.bbox_embed[-1].layers[-1]

    def set_training_targets(self, batch: dict) -> None:
        """Store targets for the denoising queries of the next training forward.

        Args:
            batch: Common targets.
        """
        self._targets = instance_targets(batch, self.input_size)

    def image_maps(self, images: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Projected image maps (3 backbone levels + 1 extra) and their position embeddings.

        Args:
            images: (B, 3, H, W).

        Returns:
            maps and positions, each (B, C, H_l, W_l) per level.
        """
        features = self.backbone(images)[-3:]
        maps = [projection(x) for projection, x in zip(self.input_proj, features)]
        maps.append(self.input_proj[-1](features[-1]))
        width = maps[0].shape[1]
        like = [*features, maps[-1]]  # position dtype follows the map it is computed for
        positions = [image_position_embedding(*m.shape[-2:], width, x) for m, x in zip(maps, like)]
        return maps, positions

    def predictions(self, hidden: list[torch.Tensor], boxes: list[torch.Tensor], dn: int) -> tuple[list, list, list]:
        """Scores, person boxes, and keypoints of every decoder layer.

        Args:
            hidden: (B, T + ., C) normalized layer outputs.
            boxes: Input boxes of every layer (B, T + ., 4).
            dn: Denoising queries T.

        Returns:
            Lists of logits (B, T + Q, 1), boxes (B, T + Q, 4), keypoints (B, Q, 3 K).
        """
        group = self.num_body_points + 1
        scores, person_boxes, keypoints = [], [], []
        for index, (queries, reference) in enumerate(zip(hidden, boxes)):
            expanded = index >= self.num_box_decoder_layers
            person = lambda x: torch.cat([x[:, :dn], x[:, dn:][:, ::group]], 1) if expanded else x
            person_boxes.append((self.bbox_embed[index](person(queries)) + inverse_sigmoid(person(reference))).sigmoid())
            scores.append(self.class_embed[index](person(queries)))
            if not expanded:
                keypoints.append(queries.new_zeros(len(queries), self.num_queries, self.num_body_points * 3))
                continue
            members = lambda x: rearrange(x[:, dn:], "b (g m) c -> b g m c", m=group)[:, :, 1:]
            xy = self.pose_embed[index - self.num_box_decoder_layers](members(queries))
            xy = (xy + inverse_sigmoid(members(reference)[..., :2])).sigmoid()  # (B, G, K, 2)
            visibility = torch.ones_like(xy[..., 0]).sigmoid()
            keypoints.append(torch.cat([xy.flatten(2), visibility], -1))
        return scores, person_boxes, keypoints

    def reference_forward(self, images: torch.Tensor, targets: list[dict] | None) -> dict:
        """Forward pass returning the reference output format.

        Args:
            images: (B, 3, H, W).
            targets: Per-image targets for the denoising queries (training only).

        Returns:
            Prediction dict (see module docstring).
        """
        maps, positions = self.image_maps(images)
        targets = targets if self.training else [{} for _ in images]
        noise_queries, noise_logits, before, after, clean = denoising_queries(self, targets)
        dn = self.dn_number if self.training else 0
        decoded = self.transformer(maps, positions, self, noise_queries, noise_logits, (before, after))
        scores, boxes, keypoints = self.predictions(decoded["hidden"], decoded["boxes"][:-1], dn)

        def stage(index: int) -> dict:
            output = {
                "pred_logits": scores[index][:, dn:],
                "pred_boxes": boxes[index][:, dn:],
                "pred_keypoints": keypoints[index],
            }
            if clean is not None:
                output.update(
                    dn_class_input=clean["known_labels"], dn_bbox_input=clean["known_bboxs"],
                    dn_class_pred=scores[index][:, :dn], dn_bbox_pred=boxes[index][:, :dn], num_tgt=dn,
                )
            return output

        output = stage(-1)
        output["aux_outputs"] = [stage(index) for index in range(len(scores) - 1)]
        output["interm_outputs"] = {
            "pred_logits": self.transformer.enc_out_class_embed(decoded["encoder_queries"]),
            "pred_boxes": decoded["encoder_boxes"],
            "pred_keypoints": torch.zeros_like(keypoints[0]),
        }
        return output

    def forward(self, images: torch.Tensor, masks: torch.Tensor | None = None) -> KeypointOutput:
        """Predict people.

        Args:
            images: (B, 3, H, W) normalized images.
            masks: Unused (common interface).

        Returns:
            coordinates (B, Q, K, 2), confidence (B, Q, K), boxes (B, Q, 4),
            object_logits / instance_scores (B, Q), and ``reference_outputs``.
        """
        mode = self.training
        if self.training and self._targets is None:
            self.eval()  # training mode needs targets for the denoising queries; without them run as inference
        try:
            raw = self.reference_forward(images, self._targets)
        finally:
            self.train(mode)
        keypoints = raw["pred_keypoints"].float()
        k = self.num_body_points
        height, width = self.input_size
        xy = rearrange(keypoints[..., : 2 * k], "b q (k c) -> b q k c", c=2)
        logits = raw["pred_logits"][..., 0]
        return {
            "coordinates": xy + xy.new_tensor([0.5 / width, 0.5 / height]),
            "confidence": keypoints[..., 2 * k :],
            "boxes": raw["pred_boxes"],
            "object_logits": logits,
            "instance_scores": logits.sigmoid(),
            "reference_outputs": raw,
        }
