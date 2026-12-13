"""Convert shared COCO-format keypoint splits without copying images."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ...data.schema import schema_from_dict


def label_lines(data: dict, config: dict) -> dict[int, list[str]]:
    """Encode arbitrary K-point labels in official YOLO pose text format.

    Args:
        data: COCO-format dataset metadata.
        config: Dataset-specific ordered point schema.

    Returns:
        Image-ID to label lines, including empty lists for negative images.

    Raises:
        ValueError: Label ordering or geometry is invalid.
    """
    schema = schema_from_dict(config["schema"])
    category = next(
        c for c in data["categories"] if c["id"] == schema.category_id
    )
    if tuple(category["keypoints"]) != schema.names:
        raise ValueError("Official adapter point ordering differs from schema")
    images = {row["id"]: row for row in data["images"]}
    result = {image_id: [] for image_id in images}
    for row in data["annotations"]:
        if row["category_id"] != schema.category_id or row.get("iscrowd", 0):
            continue
        points = row["keypoints"]
        if len(points) != schema.num_keypoints * 3:
            raise ValueError("Invalid keypoint label length")
        if not any(v > 0 for v in points[2::3]):
            continue
        image = images[row["image_id"]]
        width, height = image["width"], image["height"]
        x, y, w, h = row["bbox"]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if min(x1 - x0, y1 - y0) <= 0:
            raise ValueError("Invalid object box")
        values = [
            (x0 + x1) / (2 * width),
            (y0 + y1) / (2 * height),
            (x1 - x0) / width,
            (y1 - y0) / height,
        ]
        for i in range(schema.num_keypoints):
            start, end = i * 3, i * 3 + 3
            px, py, visibility = points[start:end]
            if visibility == 0:
                values.extend((0.0, 0.0, 0))
            elif 0 <= px < width and 0 <= py < height:
                values.extend((px / width, py / height, visibility))
            else:
                raise ValueError("Known point lies outside the source image")
        result[row["image_id"]].append(
            "0 " + " ".join(f"{value:.10g}" for value in values)
        )
    return result


def prepare_data(root: Path, config: dict, destination: Path) -> Path:
    """Write train/val labels and symlinks only when explicitly executing.

    Args:
        root: Repository root.
        config: Shared split paths and arbitrary point definition.
        destination: New directory inside this run.

    Returns:
        Official data YAML path. JSON syntax is valid YAML.

    Raises:
        ValueError: An image path escapes the configured root.
    """
    schema = schema_from_dict(config["schema"])
    image_root = (root / config["image_root"]).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        data = json.loads((root / config["datasets"][split]).read_text())
        labels = label_lines(data, config)
        images_path, labels_path = (
            destination / "images" / split,
            destination / "labels" / split,
        )
        images_path.mkdir(parents=True)
        labels_path.mkdir(parents=True)
        for image in data["images"]:
            source = (image_root / image["file_name"]).resolve()
            if not source.is_relative_to(image_root):
                raise ValueError("Image path escapes image_root")
            name = str(image["id"]) + source.suffix
            link = images_path / name
            link.symlink_to(os.path.relpath(source, link.parent))
            (labels_path / f"{image['id']}.txt").write_text(
                "\n".join(labels[image["id"]])
                + ("\n" if labels[image["id"]] else "")
            )
    definition = {
        "path": str(destination.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "target"},
        "kpt_shape": [schema.num_keypoints, 3],
    }
    if schema.flip_indices is not None:
        definition["flip_idx"] = list(schema.flip_indices)
    data_path = destination / "data.yaml"
    data_path.write_text(json.dumps(definition, indent=2) + "\n")
    return data_path
