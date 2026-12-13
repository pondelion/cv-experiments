"""COCO-format data adapter for generic keypoint models."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .geometry import instance_crop
from .schema import KeypointSchema


class KeypointDataset(Dataset):
    """Load labeled instances with reversible coordinate transforms."""

    def __init__(
        self,
        annotations: Path,
        image_root: Path,
        schema: KeypointSchema,
        input_size: tuple[int, int] = (256, 192),
        padding: float = 1.25,
        training: bool = False,
        flip_probability: float = 0.0,
        mask_source: str = "none",
        uniform_tolerance: float = 0.05,
        labeled_fraction: float = 1.0,
        image_mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        image_std: tuple[float, ...] = (0.229, 0.224, 0.225),
        resize_mode: str = "stretch",
    ) -> None:
        """Read metadata only; images are decoded lazily in __getitem__.

        Args:
            annotations: COCO-format keypoint JSON with arbitrary point count.
            image_root: Root relative to image file_name entries.
            schema: Dataset-specific point definition.
            input_size: Model input height/width.
            padding: Crop context multiplier.
            training: Enable training-only augmentations.
            flip_probability: Probability of horizontal reflection.
            mask_source: none or ground_truth; no implicit mask input is
                permitted.
            labeled_fraction: Train-only fraction of labeled instances.
            image_mean: Channel means for image normalization.
            image_std: Positive channel standard deviations.
            resize_mode: Whole-image stretch or letterbox padding.
            uniform_tolerance: Normalized fallback when the schema has no
                sigmas.

        Raises:
            ValueError: Metadata, mask settings, or augmentation labels are
                invalid.
        """
        if (
            mask_source not in ("none", "ground_truth")
            or not 0 <= flip_probability <= 1
        ):
            raise ValueError("Invalid mask_source or flip_probability")
        if flip_probability and schema.flip_indices is None:
            raise ValueError(
                "Horizontal reflection requires an explicit label permutation"
            )
        if uniform_tolerance <= 0:
            raise ValueError("uniform_tolerance must be positive")
        if not 0 < labeled_fraction <= 1:
            raise ValueError("labeled_fraction must be in (0, 1]")
        data = json.loads(annotations.read_text())
        category = next(
            c for c in data["categories"] if c["id"] == schema.category_id
        )
        if tuple(category["keypoints"]) != schema.names:
            raise ValueError(
                "Dataset point ordering differs from the configured schema"
            )
        self.images = {i["id"]: i for i in data["images"]}
        self.rows = []
        for row in data["annotations"]:
            if row["category_id"] != schema.category_id or row.get(
                "iscrowd", 0
            ):
                continue
            if len(row.get("keypoints", [])) != schema.num_keypoints * 3:
                raise ValueError("Invalid keypoint array length")
            if any(v > 0 for v in row["keypoints"][2::3]):
                if row["image_id"] not in self.images:
                    raise ValueError(
                        "Annotation references missing image metadata"
                    )
                self.rows.append(row)
        self.rows.sort(key=lambda row: row["id"])
        if not self.rows:
            raise ValueError("No labeled instances in the selected dataset")
        self.image_root = image_root.resolve()
        self.schema = schema
        self.input_size = input_size
        self.padding = padding
        self.training = training
        self.flip_probability = flip_probability
        self.mask_source = mask_source
        if len(image_mean) != 3 or len(image_std) != 3 or min(image_std) <= 0:
            raise ValueError(
                "RGB normalization requires three positive scales"
            )
        if resize_mode not in ("stretch", "letterbox"):
            raise ValueError("Unsupported whole-image resize mode")
        self.resize_mode = resize_mode
        self.image_mean, self.image_std = image_mean, image_std
        self.uniform_tolerance = uniform_tolerance
        self.labeled_ids = {
            row["id"]
            for row in sorted(
                self.rows,
                key=lambda row: hashlib.sha256(
                    str(row["id"]).encode()
                ).digest(),
            )[: max(1, int(len(self.rows) * labeled_fraction))]
        }

    def __len__(self) -> int:
        """Return the number of labeled object instances.

        Returns:
            Number of eligible annotations, not number of images.
        """
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Decode and crop one object, transforming every point consistently.

        Args:
            index: Instance row index.

        Returns:
            Image, point coordinates/masks, tolerance, inverse map, and source
                IDs.

        Raises:
            ValueError: An image path escapes the root or mask labels are
                missing.
        """
        row = self.rows[index]
        info = self.images[row["image_id"]]
        path = (self.image_root / info["file_name"]).resolve()
        if not path.is_relative_to(self.image_root):
            raise ValueError("Image path must remain inside image_root")
        transform = instance_crop(row["bbox"], self.input_size, self.padding)
        h, w = self.input_size
        affine = (
            transform.width / w,
            0.0,
            transform.left,
            0.0,
            transform.height / h,
            transform.top,
        )
        with Image.open(path) as source:
            image = source.convert("RGB").transform(
                (w, h),
                Image.Transform.AFFINE,
                affine,
                resample=Image.Resampling.BILINEAR,
            )
        points = np.asarray(row["keypoints"], dtype=np.float32).reshape(-1, 3)
        coordinates = transform.to_input(points[:, :2]).astype(np.float32)
        known = points[:, 2] > 0
        visible = points[:, 2] == 2
        foreground = np.zeros((h, w), dtype=np.float32)
        if self.mask_source == "ground_truth":
            from pycocotools import mask as mask_utils

            segmentation = row.get("segmentation")
            if not segmentation:
                raise ValueError(
                    "A ground-truth mask was requested but is missing"
                )
            if isinstance(segmentation, list):
                rle = mask_utils.merge(
                    mask_utils.frPyObjects(
                        segmentation, info["height"], info["width"]
                    )
                )
            elif isinstance(segmentation.get("counts"), list):
                rle = mask_utils.frPyObjects(
                    segmentation, info["height"], info["width"]
                )
            else:
                rle = segmentation
            mask = Image.fromarray(
                mask_utils.decode(rle).astype(np.uint8) * 255
            )
            mask = mask.transform(
                (w, h),
                Image.Transform.AFFINE,
                affine,
                resample=Image.Resampling.NEAREST,
            )
            foreground = np.asarray(mask, dtype=np.float32) / 255.0
        if self.schema.sigmas is None:
            tolerance = np.full(
                (self.schema.num_keypoints, 2),
                self.uniform_tolerance,
                dtype=np.float32,
            )
        else:
            area = float(row["area"])
            if not np.isfinite(area) or area <= 0:
                raise ValueError(
                    "Point-specific tolerance requires a positive source area"
                )
            tolerance = (
                2
                * np.asarray(self.schema.sigmas)[:, None]
                * np.sqrt(area)
                / np.array([transform.width, transform.height])[None, :]
            ).astype(np.float32)
        if self.training and random.random() < self.flip_probability:
            order = list(self.schema.flip_indices)
            image = ImageOps.mirror(image)
            foreground = foreground[:, ::-1].copy()
            coordinates[:, 0] = w - 1 - coordinates[:, 0]
            coordinates = coordinates[order]
            known, visible, tolerance = (
                known[order],
                visible[order],
                tolerance[order],
            )
        normalized = (coordinates + 0.5) / np.array([w, h], dtype=np.float32)
        inside = ((normalized >= 0) & (normalized < 1)).all(-1)
        tensor = (
            torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
            / 255.0
        )
        tensor = (
            tensor - tensor.new_tensor(self.image_mean)[:, None, None]
        ) / tensor.new_tensor(self.image_std)[:, None, None]
        labeled = not self.training or row["id"] in self.labeled_ids
        if not labeled:
            # Remove labels before the batch enters any training objective.
            known = np.zeros_like(known)
            visible = np.zeros_like(visible)
            normalized = np.zeros_like(normalized)
            inside = np.zeros_like(inside)
        return {
            "labeled": torch.tensor(labeled),
            "images": tensor,
            "coordinates": torch.from_numpy(normalized.astype(np.float32)),
            "known": torch.from_numpy(known),
            "inside": torch.from_numpy(inside),
            "visible": torch.from_numpy(visible),
            "tolerance": torch.from_numpy(tolerance),
            "masks": torch.from_numpy(foreground.copy())[None],
            "crop": torch.tensor(
                [
                    transform.left,
                    transform.top,
                    transform.width,
                    transform.height,
                ]
            ),
            "image_id": torch.tensor(row["image_id"]),
            "annotation_id": torch.tensor(row["id"]),
            "box_score": torch.tensor(1.0),
        }
