"""Denoising queries and self-attention masks of ED-Pose.

Training adds T denoising queries per image: the labeled boxes repeated to fill
T slots (randomly chosen extras when T is not a multiple), each with a noisy
copy of its box (center moved by up to 0.4 * half the side, size changed by up
to 0.4 * the side) and of its label (half are replaced by random labels).
They are decoded with the normal queries and supervised to recover the clean
box and label, which stabilizes matching-based training.

Masks (True = may not attend):

- Normal queries never see denoising queries.
- Denoising copies of different repetitions do not see each other.
- After the group expansion, queries of different groups do not see each
  other, except that person queries see all person queries.

Shapes: B = batch, T = denoising queries, Q = normal queries, G = groups, K = keypoints, H = heads.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from .layers import inverse_sigmoid


@lru_cache(maxsize=16)
def group_mask(groups: int, num_keypoints: int, device: torch.device) -> torch.Tensor:
    """Block attention between groups, except between their person queries.

    Args:
        groups: G.
        num_keypoints: K.
        device: Output device.

    Returns:
        (G (1 + K), G (1 + K)) bool.
    """
    size = num_keypoints + 1
    index = torch.arange(groups * size)
    person = index % size == 0
    other_group = index[:, None] // size != index[None] // size
    return (other_group & ~(person[:, None] & person[None])).to(device)


def attention_mask(
    counts: list[int], heads: int, dn: int, queries: int, device: torch.device, groups: torch.Tensor | None = None
) -> torch.Tensor:
    """Self-attention mask over denoising + normal queries.

    Args:
        counts: Labeled people per image (sets the repetition length).
        heads: Attention heads H.
        dn: Denoising queries T.
        queries: Normal queries.
        device: Output device.
        groups: Mask among normal queries (from :func:`group_mask`), or None.

    Returns:
        (B H, T + queries, T + queries) bool.
    """
    size = dn + queries
    mask = torch.zeros(len(counts), size, size, dtype=torch.bool, device=device)
    if dn:
        mask[:, dn:, :dn] = True
        count = torch.tensor(counts, device=device)[:, None, None]  # (B, 1, 1)
        repetition = torch.arange(dn, device=device)[None] // count.clamp_min(1)  # (B, 1, T)
        mask[:, :dn, :dn] = (repetition.transpose(1, 2) != repetition) & (count > 0)
    if groups is not None:
        mask[:, dn:, dn:] = groups
    return mask.repeat_interleave(heads, dim=0)


def denoising_queries(model: torch.nn.Module, targets: list[dict]) -> tuple:
    """Build the denoising queries and both attention masks.

    Args:
        model: ED-Pose model (uses its training flag, sizes, noise settings, ``label_enc``).
        targets: Per image ``boxes`` (n, 4), ``labels`` (n,), ``keypoints`` (n, 3 K).

    Returns:
        queries (B, T, C) or None, box logits (B, T, 4) or None, mask before
        and mask after the group expansion, and the clean targets (or None).
    """
    device = model.label_enc.weight.device
    groups = group_mask(model.num_group, model.num_body_points, device)
    if not model.training:
        expanded = attention_mask([0] * len(targets), model.nheads, 0, len(groups), device, groups)
        return None, None, None, expanded, None
    count = model.dn_number
    boxes, labels, points = [], [], []
    for target in targets:
        people = len(target["boxes"])
        if people:
            extra = torch.randint(0, people, (count % people,), device=device)
            index = torch.cat([torch.arange(people, device=device).repeat(count // people), extra])
            boxes.append(target["boxes"][index])
            labels.append(target["labels"][index])
            points.append(target["keypoints"][index])
        else:  # no person: random boxes labeled as background
            boxes.append(torch.rand(count, 4, device=device))
            labels.append(torch.full((count,), model.num_classes, dtype=torch.int64, device=device))
            points.append(torch.rand(count, model.num_body_points * 3, device=device))
    boxes, labels, points = torch.stack(boxes), torch.stack(labels), torch.stack(points)
    noisy_labels = labels.clone()
    replace = torch.rand_like(noisy_labels.float()) < model.dn_label_noise_ratio
    noisy_labels[replace] = torch.randint_like(noisy_labels[replace], 0, model.dn_labelbook_size)
    extent = torch.cat([boxes[..., 2:] / 2, boxes[..., 2:]], dim=-1)  # max shift of center / size
    noisy_boxes = (boxes + (torch.rand_like(boxes) * 2 - 1) * extent * model.dn_box_noise_scale).clamp(0, 1)
    counts = [len(target["boxes"]) for target in targets]
    before = attention_mask(counts, model.nheads, count, model.num_queries, device)
    after = attention_mask(counts, model.nheads, count, len(groups), device, groups)
    clean = {"known_bboxs": boxes, "known_labels": labels, "known_keypoints": points}
    return model.label_enc(noisy_labels), inverse_sigmoid(noisy_boxes), before, after, clean
