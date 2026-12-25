"""Whole-image data with variable instance counts and padded batch targets."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageOps

from .dataset import KeypointDataset
from .geometry import CropTransform


class FullImageDataset(KeypointDataset):
    """Keep every image, including images without eligible point instances."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Reuse COCO metadata validation and group instance targets by image.

        Args:
            *args: Arguments forwarded to KeypointDataset.
            **kwargs: Keyword arguments forwarded to KeypointDataset.
        """
        super().__init__(*args, **kwargs)
        self.by_image = defaultdict(list)
        for row in self.rows:
            self.by_image[row["image_id"]].append(row)
        self.image_ids = sorted(self.images)

    def __len__(self) -> int:
        """Return all images, including negative images.

        Returns:
            Image count.
        """
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Resize one whole image and transform all its eligible instances.

        Args:
            index: Image index in sorted image-ID order.

        Returns:
            Image tensor, variable-size target tensors, and inverse geometry.

        Raises:
            ValueError: The image path escapes the configured image root.
        """
        image_id = self.image_ids[index]
        info = self.images[image_id]
        rows = self.by_image[image_id]
        h, w = self.input_size
        source_h, source_w = info["height"], info["width"]
        path = (self.image_root / info["file_name"]).resolve()
        if not path.is_relative_to(self.image_root):
            raise ValueError("Image path escapes image_root")
        with Image.open(path) as source:
            original = source.convert("RGB")
            if self.resize_mode == "letterbox":
                scale = min(w / source_w, h / source_h)
                rw, rh = round(source_w * scale), round(source_h * scale)
                pad_x, pad_y = (w - rw) // 2, (h - rh) // 2
                image = Image.new("RGB", (w, h), (114, 114, 114))
                image.paste(
                    original.resize((rw, rh), Image.Resampling.BILINEAR),
                    (pad_x, pad_y),
                )
                sx, sy = rw / source_w, rh / source_h
                transform = CropTransform(
                    -pad_x / sx, -pad_y / sy, w / sx, h / sy, self.input_size
                )
            else:
                image = original.resize((w, h), Image.Resampling.BILINEAR)
                transform = CropTransform(
                    0, 0, source_w, source_h, self.input_size
                )
        n, k = len(rows), self.schema.num_keypoints
        points = np.asarray(
            [row["keypoints"] for row in rows], dtype=np.float32
        ).reshape(n, k, 3)
        coordinates = (transform.to_input(points[..., :2]) + 0.5) / np.array(
            [w, h]
        )
        known, visible = points[..., 2] > 0, points[..., 2] == 2
        boxes = np.asarray(
            [row["bbox"] for row in rows], dtype=np.float32
        ).reshape(n, 4)
        boxes[:, :2] += boxes[:, 2:] / 2
        boxes[:, :2] = (boxes[:, :2] - [transform.left, transform.top]) / [
            transform.width,
            transform.height,
        ]
        boxes[:, 2:] /= [transform.width, transform.height]
        tolerance = np.full(
            (n, k, 2), self.uniform_tolerance, dtype=np.float32
        )
        areas = np.asarray([row["area"] for row in rows], dtype=np.float32)
        if self.schema.sigmas is not None:
            tolerance = (
                2
                * np.asarray(self.schema.sigmas)[None, :, None]
                * np.sqrt(areas)[:, None, None]
                / np.array([transform.width, transform.height])[None, None]
            )
        if self.training and random.random() < self.flip_probability:
            image = ImageOps.mirror(image)
            order = list(self.schema.flip_indices)
            coordinates[..., 0] = 1 - coordinates[..., 0]
            coordinates = coordinates[:, order]
            known, visible = known[:, order], visible[:, order]
            tolerance = tolerance[:, order]
            boxes[:, 0] = 1 - boxes[:, 0]
        tensor = (
            torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
            / 255
        )
        tensor = (
            tensor - tensor.new_tensor(self.image_mean)[:, None, None]
        ) / tensor.new_tensor(self.image_std)[:, None, None]
        return {
            "images": tensor,
            "coordinates": torch.tensor(coordinates, dtype=torch.float32),
            "known": torch.from_numpy(known),
            "visible": torch.from_numpy(visible),
            "inside": torch.from_numpy(
                ((coordinates >= 0) & (coordinates < 1)).all(-1)
            ),
            "tolerance": torch.tensor(tolerance, dtype=torch.float32),
            "boxes": torch.from_numpy(boxes),
            "areas": torch.from_numpy(
                areas / (transform.width * transform.height)
            ),
            "instance_valid": torch.ones(n, dtype=torch.bool),
            "image_id": torch.tensor(image_id),
            "crop": torch.tensor(
                [
                    transform.left,
                    transform.top,
                    transform.width,
                    transform.height,
                ]
            ),
            "masks": torch.zeros(1, h, w),
            "box_score": torch.tensor(1.0),
        }


def collate_instances(
    rows: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Pad instance targets while keeping negative-image masks empty.

    Args:
        rows: Dataset samples with variable object counts.

    Returns:
        Stacked tensor batch with explicit instance-validity masks.
    """
    instance_fields = {
        "areas",
        "coordinates",
        "known",
        "visible",
        "inside",
        "tolerance",
        "boxes",
        "instance_valid",
    }
    maximum = max(len(row["boxes"]) for row in rows)
    result = {}
    for key in rows[0]:
        values = []
        for row in rows:
            value = row[key]
            if key in instance_fields:
                padded = value.new_zeros((maximum, *value.shape[1:]))
                padded[: len(value)] = value
                value = padded
            values.append(value)
        result[key] = torch.stack(values)
    return result
