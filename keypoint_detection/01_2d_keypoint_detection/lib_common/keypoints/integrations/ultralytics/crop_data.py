"""Prepare official pose training data from the shared GT instance crops."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ...data.dataset import KeypointDataset
from ...data.geometry import instance_crop
from ...data.schema import schema_from_dict
from .data import label_lines


def crop_annotation(row: dict, size: tuple[int, int], padding: float) -> dict:
    """Transform one target annotation using the shared crop geometry.

    Args:
        row: Original COCO target annotation.
        size: Crop height and width.
        padding: Context multiplier around the aspect-adjusted box.

    Returns:
        Crop-local COCO annotation, omitting supervision outside the crop.
    """
    transform = instance_crop(row["bbox"], size, padding)
    h, w = size
    points = np.asarray(row["keypoints"], dtype=np.float64).reshape(-1, 3)
    points[:, :2] = transform.to_input(points[:, :2])
    inside = ((points[:, :2] >= 0) & (points[:, :2] < [w, h])).all(axis=1)
    points[~inside | (points[:, 2] == 0)] = 0
    x, y, bw, bh = row["bbox"]
    corners = transform.to_input(np.array([[x, y], [x + bw, y + bh]]))
    return {
        **row,
        "image_id": row["id"],
        "bbox": [*corners[0], *(corners[1] - corners[0])],
        "keypoints": points.reshape(-1).tolist(),
    }


def prepare_crop_data(root: Path, config: dict, destination: Path) -> Path:
    """Save lossless common crops and labels for official train/val loaders.

    Args:
        root: Repository root.
        config: Official configuration with shared splits and crop size.
        destination: New run-local data directory.

    Returns:
        Official data YAML path with one supplied target per crop.
    """
    schema = schema_from_dict(config["schema"])
    size = tuple(config["crop_size"])
    destination.mkdir(parents=True, exist_ok=False)
    coverage = {}
    for split in ("train", "val"):
        dataset = KeypointDataset(
            root / config["datasets"][split],
            root / config["image_root"],
            schema,
            input_size=size,
            padding=config["padding"],
            image_mean=(0, 0, 0),
            image_std=(1, 1, 1),
        )
        source = json.loads((root / config["datasets"][split]).read_text())
        transformed = {
            "images": [
                {"id": row["id"], "width": size[1], "height": size[0]}
                for row in dataset.rows
            ],
            "annotations": [
                crop_annotation(row, size, config["padding"])
                for row in dataset.rows
            ],
            "categories": source["categories"],
        }
        labels = label_lines(transformed, config)
        images_dir = destination / "images" / split
        labels_dir = destination / "labels" / split
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)
        for index, row in enumerate(dataset.rows):
            tensor = dataset[index]["images"]
            array = (tensor * 255).round().byte().permute(1, 2, 0).numpy()
            Image.fromarray(array).save(
                images_dir / f"{row['id']}.png", compress_level=3
            )
            (labels_dir / f"{row['id']}.txt").write_text(
                "\n".join(labels[row["id"]]) + "\n"
            )
        coverage[split] = [row["id"] for row in dataset.rows]
        print(f"Prepared {split}: {len(dataset)} GT crops", flush=True)
    definition = {
        "path": str(destination.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "target"},
        "kpt_shape": [schema.num_keypoints, 3],
        "flip_idx": list(schema.flip_indices),
    }
    (destination / "coverage.json").write_text(json.dumps(coverage) + "\n")
    path = destination / "data.yaml"
    path.write_text(json.dumps(definition, indent=2) + "\n")
    return path
