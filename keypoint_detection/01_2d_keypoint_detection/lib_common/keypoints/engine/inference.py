"""Complete split prediction and benchmark evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import input_provenance
from ..data.dataset import KeypointDataset
from ..data.full_image import FullImageDataset
from ..data.geometry import CropTransform
from ..models.base import KeypointModel
from ..postprocess import decode_points, instance_scores
from .common import loader_options, make_dataset, make_model, move_batch
from .full_image import predict_full_image
from .logging import log_record


@torch.no_grad()
def predict_dataset(
    model: KeypointModel,
    dataset: KeypointDataset,
    device: torch.device,
    batch_size: int = 2,
    num_workers: int = 0,
    amp: bool = False,
) -> tuple[list[dict], dict]:
    """Export all labeled crops in a split without accessing GPU implicitly.

    Args:
        model: Complete model already moved to the selected device.
        dataset: Instance-crop dataset without random augmentation.
        device: Explicit device.
        batch_size: Number of crops per forward pass.
        num_workers: Number of parallel image loaders.
        amp: Use BF16 CUDA inference when configured.

    Returns:
        COCO-format keypoint results and inference coverage/error metadata.
    """
    if isinstance(dataset, FullImageDataset):
        return predict_full_image(
            model, dataset, device, batch_size, num_workers, amp
        )
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        **loader_options(device, num_workers),
    )
    records: list[dict] = []
    error_sum, point_count = 0.0, 0
    processed: list[int] = []
    for cpu_batch in loader:
        batch = move_batch(cpu_batch, device)
        masks = batch["masks"] if dataset.mask_source != "none" else None
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=amp and device.type == "cuda",
        ):
            output = model(batch["images"], masks=masks)
        points, confidence = decode_points(output, dataset.input_size)
        scores = instance_scores(confidence, batch["box_score"])
        normalized = (points + 0.5) / points.new_tensor(
            [dataset.input_size[1], dataset.input_size[0]]
        )
        eligible = batch["known"] & batch["inside"]
        distance = torch.linalg.vector_norm(
            normalized - batch["coordinates"], dim=-1
        )
        error_sum += (
            torch.where(eligible, distance, torch.zeros_like(distance))
            .sum()
            .item()
        )
        point_count += int(eligible.sum().item())
        points, confidence, scores = (
            points.cpu().numpy(),
            confidence.cpu().numpy(),
            scores.cpu().numpy(),
        )
        for i in range(len(points)):
            left, top, width, height = cpu_batch["crop"][i].tolist()
            transform = CropTransform(
                left, top, width, height, dataset.input_size
            )
            original = transform.to_original(points[i])
            keypoints = (
                np.concatenate((original, confidence[i, :, None]), axis=-1)
                .reshape(-1)
                .tolist()
            )
            image_id = int(cpu_batch["image_id"][i])
            records.append(
                {
                    "image_id": image_id,
                    "category_id": dataset.schema.category_id,
                    "keypoints": keypoints,
                    "score": float(scores[i]),
                }
            )
            processed.append(int(cpu_batch["annotation_id"][i]))
    expected = [row["id"] for row in dataset.rows]
    if processed != expected:
        raise RuntimeError("Incomplete or reordered inference coverage")
    return records, {
        "processed_annotation_ids": processed,
        "instances": len(processed),
        "evaluation_image_ids": sorted(dataset.images),
        "box_source": "ground_truth",
        "mask_source": dataset.mask_source,
        "mean_normalized_error": error_sum / point_count
        if point_count
        else None,
        "error_normalization": (
            "x/input_width and y/input_height before Euclidean distance"
        ),
    }


def evaluate_predictions(
    root: Path, config: dict, split: str, records: list[dict]
) -> dict:
    """Apply the existing COCO adapter only for its exact supported schema.

    Args:
        root: Repository root.
        config: Experiment configuration.
        split: Evaluated split.
        records: Saved-result-compatible predictions.

    Returns:
        Official COCO metrics, or an empty dictionary for other point
            definitions.
    """
    from coco_evaluation import KEYPOINT_NAMES, evaluate

    if (
        tuple(config["schema"]["names"]) != KEYPOINT_NAMES
        or config["schema"].get("category_id", 1) != 1
    ):
        return {}
    references = json.loads((root / config["datasets"][split]).read_text())
    return evaluate(references, records)


def predict(
    root: Path,
    checkpoint: Path,
    output_dir: Path,
    split: str = "val",
    device_name: str = "cpu",
    batch_size: int = 2,
) -> None:
    """Restore a checkpoint and export predictions for all labeled crops.

    Args:
        root: Repository root.
        checkpoint: Saved model plus config and split provenance.
        output_dir: New output directory; never overwrite previous predictions.
        split: val or test.
        device_name: Explicit execution device.
        batch_size: Number of crops per forward pass.

    Raises:
        ValueError: Data provenance differs from the training checkpoint.
    """
    if split not in ("val", "test"):
        raise ValueError("Prediction split must be val or test")
    process_started = time.monotonic()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if input_provenance(root, config) != state["provenance"]:
        raise ValueError("Dataset identity differs from training")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            config.get("gpu_memory_fraction", 0.75), device
        )
    model = make_model(config, initialize_backbone=False)
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    dataset = make_dataset(root, config, split)
    records, coverage = predict_dataset(
        model,
        dataset,
        device,
        batch_size,
        num_workers=config.get("num_workers", 0),
        amp=config.get("amp", False),
    )
    metrics = evaluate_predictions(root, config, split, records)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "predictions.json").write_text(
        json.dumps(records, allow_nan=False) + "\n"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    (output_dir / "coverage.json").write_text(
        json.dumps(coverage, indent=2, allow_nan=False) + "\n"
    )
    log_record(
        "eval",
        {
            "epoch": state.get("epoch"),
            "split": split,
            "checkpoint": "best",
            **metrics.get("scores", {}),
            "instances": coverage.get("instances"),
            "mean_normalized_error": coverage.get("mean_normalized_error"),
        },
        process_started,
    )
