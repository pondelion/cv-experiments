"""Evaluate official weights on shared ground-truth instance crops."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from ...data.dataset import KeypointDataset
from ...data.geometry import CropTransform
from ...data.schema import schema_from_dict
from ...engine.inference import evaluate_predictions
from .pipeline import official_api


def target_index(boxes: np.ndarray, target: np.ndarray) -> int | None:
    """Select the detected box overlapping the supplied crop target most.

    Args:
        boxes: Predicted xyxy boxes in crop coordinates, confidence ordered.
        target: Supplied GT xyxy box in the same coordinates.

    Returns:
        Highest-IoU box index, or None when there is no overlapping detection.
    """
    if not len(boxes):
        return None
    intersection = np.maximum(
        np.minimum(boxes[:, 2:], target[2:])
        - np.maximum(boxes[:, :2], target[:2]),
        0,
    ).prod(axis=1)
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    target_area = np.maximum(target[2:] - target[:2], 0).prod()
    overlap = intersection / np.maximum(
        area + target_area - intersection, 1e-9
    )
    return int(overlap.argmax()) if overlap.max() > 0 else None


def evaluate_gt_crops(
    root: Path,
    run: Path,
    split: str,
    device: str = "cuda:0",
    batch_size: int = 16,
    destination: Path | None = None,
) -> dict:
    """Reuse official best weights and evaluate one shared crop per GT box.

    Args:
        root: Repository root.
        run: Completed official run containing config and weights/best.pt.
        split: Validation or test split.
        device: Explicit device for inference.
        batch_size: Maximum crops per forward pass.
        destination: Explicit output directory or the extra-evaluation default.

    Returns:
        Common COCO scores and coverage for this additional input condition.

    Raises:
        FileExistsError: This evaluation was already written.
        ValueError: Split is invalid or input normalization is incompatible.
    """
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    destination = destination or run / f"evaluation_{split}_gt_crops"
    if destination.exists():
        raise FileExistsError(destination)
    config = json.loads((run / "config.json").read_text())
    if config["image_mean"] != [0, 0, 0] or config["image_std"] != [1, 1, 1]:
        raise ValueError("Official crop export expects unnormalized RGB")
    crop_size = tuple(config.get("crop_size", [256, 192]))
    dataset = KeypointDataset(
        root / config["datasets"][split],
        root / config["image_root"],
        schema_from_dict(config["schema"]),
        input_size=crop_size,
        padding=config.get("padding", 1.25),
        image_mean=(0, 0, 0),
        image_std=(1, 1, 1),
    )
    model = official_api(root, config).YOLO(
        str(run / "weights/best.pt"), task="pose"
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    annotations = {row["id"]: row for row in dataset.rows}
    records, processed, missed = [], [], []
    started = time.monotonic()
    for batch in loader:
        # Official numpy inputs are BGR. The common crop dataset returns RGB.
        images = (
            (batch["images"] * 255).round().byte().permute(0, 2, 3, 1).numpy()
        )
        results = model.predict(
            source=[
                np.ascontiguousarray(image[:, :, ::-1]) for image in images
            ],
            imgsz=256,
            rect=False,
            conf=0.0,
            max_det=config.get("num_queries", 100),
            device=device.removeprefix("cuda:"),
            verbose=False,
        )
        if len(results) != len(images):
            raise RuntimeError("Official crop prediction coverage mismatch")
        for index, result in enumerate(results):
            annotation_id = int(batch["annotation_id"][index])
            processed.append(annotation_id)
            left, top, width, height = batch["crop"][index].tolist()
            transform = CropTransform(left, top, width, height, crop_size)
            x, y, w, h = annotations[annotation_id]["bbox"]
            target = transform.to_input(
                np.array([[x, y], [x + w, y + h]])
            ).reshape(-1)
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            selected = target_index(boxes, target)
            if selected is None:
                missed.append(annotation_id)
                continue
            points = (
                result.keypoints.data[selected].detach().cpu().numpy().copy()
            )
            points[:, :2] = transform.to_original(points[:, :2])
            records.append(
                {
                    "image_id": int(batch["image_id"][index]),
                    "category_id": dataset.schema.category_id,
                    "keypoints": points.reshape(-1).tolist(),
                    "score": float(result.boxes.conf[selected]),
                }
            )
        print(
            json.dumps(
                {
                    "split": split,
                    "crops": len(processed),
                    "total": len(dataset),
                    "missed": len(missed),
                    "seconds": round(time.monotonic() - started, 1),
                }
            ),
            flush=True,
        )
    if processed != [row["id"] for row in dataset.rows]:
        raise RuntimeError("Incomplete GT crop coverage")
    metrics = evaluate_predictions(root, config, split, records)
    coverage = {
        "box_source": "ground_truth",
        "input_size": list(crop_size),
        "official_network_input": [256, 256],
        "padding": dataset.padding,
        "processed_annotation_ids": processed,
        "missed_annotation_ids": missed,
        "checkpoint": "weights/best.pt",
        "training_input": config.get("official_input", "full_image"),
        "selection": (
            "Maximum box IoU with supplied GT box; no GT keypoints used"
        ),
        "confidence": "official detection score",
        "elapsed_seconds": time.monotonic() - started,
        "note": (
            "Official head still detects within each crop; "
            "missing targets remain false negatives."
        ),
    }
    destination.mkdir()
    for name, value in (
        ("predictions", records),
        ("metrics", metrics),
        ("coverage", coverage),
    ):
        (destination / f"{name}.json").write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
    return {
        "scores": metrics["scores"],
        "missed": len(missed),
        "crops": len(processed),
    }
