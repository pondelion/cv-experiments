"""Full-image set prediction, including negative images and all queries."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.full_image import FullImageDataset, collate_instances
from ..data.geometry import CropTransform
from ..models.base import KeypointModel
from ..postprocess import decode_points


@torch.no_grad()
def predict_full_image(
    model: KeypointModel,
    dataset: FullImageDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int = 0,
    amp: bool = False,
) -> tuple[list[dict], dict]:
    """Export every query for every image without using target boxes as input.

    Args:
        model: Full-image set predictor.
        dataset: Whole-image dataset including negative images.
        device: Explicit execution device.
        batch_size: Images per forward pass.
        num_workers: Parallel image loader processes.
        amp: Enable BF16 CUDA inference.

    Returns:
        COCO results and complete image-coverage metadata.
    """
    from scipy.optimize import linear_sum_assignment

    from .common import loader_options

    records, processed = [], []
    error_sum, point_count = 0.0, 0
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        **loader_options(device, num_workers),
        shuffle=False,
        collate_fn=collate_instances,
    )
    for batch in loader:
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=amp and device.type == "cuda",
        ):
            output = model(batch["images"].to(device, non_blocking=True))
        pixels, confidence = decode_points(output, dataset.input_size)
        scores = output.get(
            "instance_scores",
            output["object_logits"].sigmoid() * confidence.mean(-1),
        )
        for i in range(len(pixels)):
            image_id = int(batch["image_id"][i])
            left, top, width, height = batch["crop"][i].tolist()
            transform = CropTransform(
                left, top, width, height, dataset.input_size
            )
            original = transform.to_original(pixels[i].cpu().numpy())
            keypoints = np.concatenate(
                (original, confidence[i].cpu().numpy()[..., None]), -1
            )
            for query in range(len(original)):
                records.append(
                    {
                        "image_id": image_id,
                        "category_id": dataset.schema.category_id,
                        "keypoints": keypoints[query].reshape(-1).tolist(),
                        "score": float(scores[i, query]),
                    }
                )
            processed.append(image_id)
            # This auxiliary error uses Hungarian box assignment. It does not
            # replace detection-aware AP and never changes exported queries.
            valid = batch["instance_valid"][i]
            boxes = batch["boxes"][i][valid].to(device)
            if len(boxes):
                cost = torch.cdist(output["boxes"][i], boxes, p=1)
                rows, columns = linear_sum_assignment(cost.cpu().numpy())
                eligible = (
                    batch["known"][i][valid][columns]
                    & batch["inside"][i][valid][columns]
                ).to(device)
                reference = batch["coordinates"][i][valid][columns].to(device)
                delta = torch.linalg.vector_norm(
                    output["coordinates"][i, rows] - reference, dim=-1
                )
                error_sum += torch.where(eligible, delta, 0).sum().item()
                point_count += eligible.sum().item()
    if processed != dataset.image_ids:
        raise RuntimeError("Incomplete full-image prediction coverage")
    return records, {
        "evaluation_image_ids": processed,
        "images": len(processed),
        "box_source": "predicted",
        "mask_source": "none",
        "mean_normalized_error": error_sum / point_count
        if point_count
        else None,
        "error_normalization": "x/width, y/height; Hungarian box matching",
    }
