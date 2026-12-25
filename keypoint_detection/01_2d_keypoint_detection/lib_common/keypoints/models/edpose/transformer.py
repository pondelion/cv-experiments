"""ED-Pose transformer: deformable encoder, encoder proposals, and the box-then-keypoint decoder.

Decoder stages (``box_layers`` = 2 by default):

1. The first ``box_layers`` layers refine one box per query.
2. After the last box layer the ``groups`` highest-scoring queries are kept and
   each is expanded into a group of 1 + K queries: the person box and one small
   box per keypoint (center from a learned offset, size = learned fraction of
   the person box). Each keypoint query is the person query plus a learned
   per-keypoint embedding.
3. The remaining layers refine person boxes and keypoint boxes jointly.

Denoising queries (training only) come first and keep their single-box form.

Shapes: B = batch, N = image tokens, L = levels, Q = queries, G = kept groups,
K = keypoints, C = channels, T = denoising queries.
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import nn

from .layers import MLP, DecoderLayer, DeformableAttention, EncoderLayer, box_position_embedding, inverse_sigmoid


def token_centers(shapes: list[tuple[int, int]], like: torch.Tensor) -> torch.Tensor:
    """Normalized centers of all tokens, levels concatenated.

    Args:
        shapes: (height, width) of each level.
        like: Tensor giving the device.

    Returns:
        (N, 2) centers (x, y) in [0, 1].
    """
    centers = []
    for height, width in shapes:
        y, x = torch.meshgrid(
            (torch.arange(height, dtype=torch.float32, device=like.device) + 0.5) / height,
            (torch.arange(width, dtype=torch.float32, device=like.device) + 0.5) / width,
            indexing="ij",
        )
        centers.append(torch.stack([x, y], dim=-1).reshape(-1, 2))
    return torch.cat(centers)


def token_proposals(tokens: torch.Tensor, shapes: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """One proposal box per token: its center with side 0.05 * 2^level, as logits.

    Proposals with any value outside (0.01, 0.99) are disabled: their logits are
    +inf and their token features are zeroed.

    Args:
        tokens: (B, N, C) encoded image tokens.
        shapes: (height, width) of each level.

    Returns:
        features: (B, N, C) tokens with disabled proposals zeroed.
        logits: (1, N, 4) inverse-sigmoid proposal boxes.
    """
    sides = torch.cat(
        [torch.full((h * w, 2), 0.05 * 2.0**level, device=tokens.device) for level, (h, w) in enumerate(shapes)]
    )
    boxes = torch.cat([token_centers(shapes, tokens), sides], dim=-1)[None]  # (1, N, 4) float32
    usable = ((boxes > 0.01) & (boxes < 0.99)).all(-1, keepdim=True)
    logits = torch.log(boxes / (1 - boxes)).masked_fill(~usable, float("inf"))
    return tokens.masked_fill(~usable, 0.0), logits


class Decoder(nn.Module):
    """Decoder layers plus the query-position head and the keypoint query parameters."""

    def __init__(self, layers: nn.ModuleList, dim: int, num_keypoints: int, box_layers: int, groups: int):
        """Create the decoder.

        Args:
            layers: Decoder layers.
            dim: Channels C.
            num_keypoints: K.
            box_layers: Layers before the group expansion.
            groups: Groups G kept at the expansion.
        """
        super().__init__()
        self.layers = layers
        self.norm = nn.LayerNorm(dim)
        self.ref_point_head = MLP(2 * dim, dim, dim, 2)
        self.hw = nn.Embedding(num_keypoints, 2)  # keypoint box size logits (fraction of the person box)
        self.keypoint_embed = nn.Embedding(num_keypoints, dim)
        self.num_keypoints, self.box_layers, self.groups = num_keypoints, box_layers, groups

    def expand(self, queries: torch.Tensor, boxes: torch.Tensor, heads: nn.Module, dn: int) -> tuple[torch.Tensor, ...]:
        """Keep the best G person queries and expand each into 1 + K queries.

        Args:
            queries: (B, T + Q, C) outputs of the last box layer.
            boxes: (B, T + Q, 4) their refined boxes.
            heads: Model with ``class_embed`` and ``pose_embed``.
            dn: Number of denoising queries T.

        Returns:
            boxes (B, T + G (1 + K), 4) and queries (B, T + G (1 + K), C).
        """
        score = heads.class_embed[self.box_layers - 1](queries[:, dn:]).max(-1).values  # (B, Q)
        keep = score.topk(self.groups, dim=1).indices  # (B, G)
        pick = lambda x: x[:, dn:].gather(1, keep[..., None].expand(-1, -1, x.shape[-1]))
        person_boxes, person = pick(boxes), pick(queries)  # (B, G, 4), (B, G, C)
        point_queries = person[:, :, None] + self.keypoint_embed.weight  # (B, G, K, C)
        centers = (inverse_sigmoid(person_boxes[:, :, None, :2]) + heads.pose_embed[-1](point_queries)).sigmoid()
        sides = self.hw.weight.sigmoid() * person_boxes[:, :, None, 2:]  # (B, G, K, 2)
        group_boxes = torch.cat([person_boxes[:, :, None], torch.cat([centers, sides], -1)], dim=2)
        group_queries = torch.cat([person[:, :, None], point_queries], dim=2)  # (B, G, 1 + K, C)
        flat = lambda x: rearrange(x, "b g m c -> b (g m) c")
        return torch.cat([boxes[:, :dn], flat(group_boxes)], 1), torch.cat([queries[:, :dn], flat(group_queries)], 1)

    def refine(self, queries: torch.Tensor, boxes: torch.Tensor, heads: nn.Module, layer: int, dn: int) -> torch.Tensor:
        """Refine denoising, person, and keypoint boxes after the expansion.

        Args:
            queries: (B, T + G (1 + K), C) layer outputs.
            boxes: (B, T + G (1 + K), 4) input boxes.
            heads: Model with ``bbox_embed``, ``pose_embed``, ``pose_hw_embed``.
            layer: Decoder layer index.
            dn: Number of denoising queries T.

        Returns:
            (B, T + G (1 + K), 4) refined boxes.
        """
        logits = inverse_sigmoid(boxes)
        grouped = lambda x: rearrange(x[:, dn:], "b (g m) c -> b g m c", m=self.num_keypoints + 1)
        group_queries, group_logits = grouped(queries), grouped(logits)
        box_head = heads.bbox_embed[layer]
        noise_boxes = (box_head(queries[:, :dn]) + logits[:, :dn]).sigmoid()
        person_boxes = (box_head(group_queries[:, :, 0]) + group_logits[:, :, 0]).sigmoid()  # (B, G, 4)
        point_queries, point_logits = group_queries[:, :, 1:], group_logits[:, :, 1:]  # (B, G, K, .)
        stage = layer - self.box_layers
        point_boxes = torch.cat(
            [
                point_logits[..., :2] + heads.pose_embed[stage](point_queries),
                point_logits[..., 2:] + heads.pose_hw_embed[stage](point_queries),
            ],
            dim=-1,
        ).sigmoid()
        group_boxes = torch.cat([person_boxes[:, :, None], point_boxes], dim=2)
        return torch.cat([noise_boxes, rearrange(group_boxes, "b g m c -> b (g m) c")], 1)

    def forward(
        self,
        queries: torch.Tensor,
        box_logits: torch.Tensor,
        tokens: torch.Tensor,
        shapes: list[tuple[int, int]],
        heads: nn.Module,
        masks: tuple[torch.Tensor | None, torch.Tensor | None],
        dn: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run all layers.

        Args:
            queries: (B, T + Q, C) initial queries.
            box_logits: (B, T + Q, 4) initial boxes as logits.
            tokens: (B, N, C) encoded image tokens.
            shapes: (height, width) of each level.
            heads: Model owning the prediction heads.
            masks: Self-attention masks before and after the expansion.
            dn: Number of denoising queries T.

        Returns:
            Normalized outputs of every layer, and the input boxes of every
            layer plus the final boxes (boxes are detached between layers).
        """
        boxes = box_logits.sigmoid()
        history, outputs = [boxes], []
        mask = masks[0]
        for index, layer in enumerate(self.layers):
            reference = boxes[:, :, None].expand(-1, -1, len(shapes), -1)  # same box on every level
            position = self.ref_point_head(box_position_embedding(boxes, queries.shape[-1]))
            queries = layer(queries, position, reference, tokens, shapes, mask)
            outputs.append(self.norm(queries))
            if index < self.box_layers:
                updated = (heads.bbox_embed[index](queries) + inverse_sigmoid(boxes)).sigmoid()
                if index == self.box_layers - 1:
                    updated, queries = self.expand(queries, updated, heads, dn)
                    mask = masks[1]
            else:
                updated = self.refine(queries, boxes, heads, index, dn)
            boxes = updated.detach()
            history.append(updated)
        return outputs, history


class Transformer(nn.Module):
    """Deformable encoder, top-scoring encoder proposals as queries, ED-Pose decoder."""

    def __init__(
        self,
        dim: int,
        heads: int,
        queries: int,
        encoder_layers: int,
        decoder_layers: int,
        ffn: int,
        levels: int,
        points: int,
        num_keypoints: int,
        box_layers: int,
        groups: int,
    ):
        """Create the transformer.

        Args:
            dim: Channels C.
            heads: Attention heads.
            queries: Person queries Q taken from the encoder proposals.
            encoder_layers: Encoder depth.
            decoder_layers: Decoder depth.
            ffn: Feed-forward width.
            levels: Image levels L.
            points: Deformable sampling points per level and head.
            num_keypoints: K.
            box_layers: Decoder layers before the group expansion.
            groups: Groups G kept at the expansion.
        """
        super().__init__()
        self.d_model, self.num_queries = dim, queries
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(EncoderLayer(dim, ffn, levels, heads, points) for _ in range(encoder_layers))
        self.decoder = Decoder(
            nn.ModuleList(DecoderLayer(dim, ffn, levels, heads, points) for _ in range(decoder_layers)),
            dim, num_keypoints, box_layers, groups,
        )
        self.level_embed = nn.Parameter(torch.empty(levels, dim))
        self.enc_output = nn.Linear(dim, dim)
        self.enc_output_norm = nn.LayerNorm(dim)
        self.enc_out_class_embed: nn.Module | None = None  # set by the model (copies of its first heads)
        self.enc_out_bbox_embed: nn.Module | None = None
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        for module in self.modules():
            if isinstance(module, DeformableAttention):
                module.reset_parameters()
        nn.init.normal_(self.level_embed)

    def forward(
        self,
        maps: list[torch.Tensor],
        positions: list[torch.Tensor],
        heads: nn.Module,
        noise_queries: torch.Tensor | None,
        noise_logits: torch.Tensor | None,
        masks: tuple[torch.Tensor | None, torch.Tensor | None],
    ) -> dict:
        """Encode the image and decode people.

        Args:
            maps: (B, C, H_l, W_l) projected image maps per level.
            positions: (B, C, H_l, W_l) image position embeddings per level.
            heads: Model owning the prediction heads.
            noise_queries: (B, T, C) denoising queries, or None.
            noise_logits: (B, T, 4) denoising boxes as logits, or None.
            masks: Self-attention masks before and after the expansion.

        Returns:
            ``hidden`` and ``boxes`` from the decoder, ``encoder_queries``
            (B, Q, C) and ``encoder_boxes`` (B, Q, 4) of the selected proposals.
        """
        shapes = [tuple(m.shape[-2:]) for m in maps]
        tokens = torch.cat([rearrange(m, "b c h w -> b (h w) c") for m in maps], dim=1)
        position = torch.cat(
            [rearrange(p, "b c h w -> b (h w) c") + self.level_embed[i] for i, p in enumerate(positions)], dim=1
        )
        reference = token_centers(shapes, tokens)[None, :, None].expand(len(tokens), -1, len(shapes), -1)
        for layer in self.encoder.layers:
            tokens = layer(tokens, position, reference, shapes)

        features, proposal_logits = token_proposals(tokens, shapes)
        features = self.enc_output_norm(self.enc_output(features))
        box_logits = self.enc_out_bbox_embed(features) + proposal_logits
        keep = self.enc_out_class_embed(features).max(-1).values.topk(self.num_queries, dim=1).indices  # (B, Q)
        pick = lambda x: x.gather(1, keep[..., None].expand(-1, -1, x.shape[-1]))
        selected_logits, selected = pick(box_logits), pick(features)
        queries, logits = selected.detach(), selected_logits.detach()
        dn = 0
        if noise_queries is not None:
            dn = noise_queries.shape[1]
            queries, logits = torch.cat([noise_queries, queries], 1), torch.cat([noise_logits, logits], 1)
        hidden, boxes = self.decoder(queries, logits, tokens, shapes, heads, masks, dn)
        return {
            "hidden": hidden,
            "boxes": boxes,
            "encoder_queries": selected,
            "encoder_boxes": selected_logits.sigmoid(),
        }
