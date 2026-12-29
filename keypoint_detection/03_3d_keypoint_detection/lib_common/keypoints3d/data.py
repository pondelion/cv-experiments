"""Crop dataset over the common 3D set format (see ``sets.py``)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from .camera import apply_homography, crop_intrinsics, flip_intrinsics, rotation_to_axis
from .rotations import flip_axis_angle
from .schema import PointSchema
from .shared2d import instance_crop


class PointCropDataset(Dataset):
    """One object per item: image crop, 3D/2D points and crop intrinsics.

    The only augmentation is the horizontal flip (as in the 2D experiments).
    Flipping mirrors the image, negates X of the camera-frame points, swaps
    left/right points, and mirrors the intrinsics, so that projection stays
    exact.
    """

    def __init__(
        self,
        set_path: Path,
        image_root: Path,
        schema: PointSchema,
        input_size: tuple[int, int],
        padding: float,
        image_mean: tuple[float, float, float],
        image_std: tuple[float, float, float],
        training: bool,
        flip_probability: float = 0.5,
        limit: int | None = None,
        load_images: bool = True,
        perspective_center: bool = False,
    ) -> None:
        """Read the set file once.

        Args:
            set_path: Set JSON.
            image_root: Folder the image file names are relative to.
            schema: Point definition (count and mirror partners).
            input_size: Crop height and width.
            padding: Context factor around the point box.
            image_mean: Normalization of the backbone.
            image_std: Normalization of the backbone.
            training: Enable random flips.
            flip_probability: Chance of a flip per item when training.
            limit: Use only the first N objects (smoke tests).
            load_images: Decode images (lifting models train without them).
            perspective_center: Rotate the camera so that the object's box
                center lies on the optical axis before cropping (PersPose's
                perspective rotation); labels are rotated with it.

        Raises:
            ValueError: The set's point count differs from the schema.
        """
        data = json.loads(Path(set_path).read_text())
        if len(data["joint_names"]) != schema.num_points:
            raise ValueError("Set and schema disagree on the number of points")
        self.images = {i["id"]: i for i in data["images"]}
        self.rows = data["annotations"][:limit]
        self.image_root = Path(image_root).resolve()
        self.schema = schema
        self.input_size = tuple(input_size)
        self.padding = padding
        self.mean = np.asarray(image_mean, dtype=np.float32)
        self.std = np.asarray(image_std, dtype=np.float32)
        self.training = training
        self.flip_probability = flip_probability
        self.load_images = load_images
        self.perspective_center = perspective_center

    def __len__(self) -> int:
        """Number of objects."""
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Crop one object and transform its labels consistently.

        Args:
            index: Row index.

        Returns:
            images (3, H, W), or an empty tensor when ``load_images`` is off;
            view (3, 3), the rotation (times the mirror when flipped) from
            the set's camera frame to the returned one, so predictions go back
            with ``view.T``; points (K, 3) camera frame, m; relative (K, 3)
            around the schema origin; coordinates (K, 2) in [0, 1] of the
            crop; inside (K,); intrinsics (3, 3) in crop pixels; smpl_pose
            (24, 3) and smpl_betas (10,) with has_smpl; annotation_id.
        """
        row = self.rows[index]
        info = self.images[row["image_id"]]
        h, w = self.input_size
        source_k = np.asarray(row.get("K", info.get("K")), dtype=np.float64)
        points = np.asarray(row["joints_3d"], dtype=np.float64)
        pixels = np.asarray(row["joints_2d"], dtype=np.float64)
        has_smpl = "smpl_pose" in row
        pose = np.asarray(row.get("smpl_pose", np.zeros(72)), dtype=np.float64).reshape(-1, 3)
        betas = np.asarray(row.get("smpl_betas", np.zeros(10)), dtype=np.float64)
        view = np.eye(3)  # output camera-frame points = view @ source camera-frame points
        if self.perspective_center:
            # Crop pixel q (pixel centers) -> source pixel p:  p ~ K R^T K_crop^-1 q.
            x, y, bw, bh = row["bbox"]
            view = rotation_to_axis(source_k, np.array([x + bw / 2 - 0.5, y + bh / 2 - 0.5]))
            # Virtual camera with the same focal and the principal point at 0.
            virtual = np.diag([source_k[0, 0], source_k[1, 1], 1.0])
            to_virtual = virtual @ view @ np.linalg.inv(source_k)
            corners = np.array([[x, y], [x + bw, y], [x, y + bh], [x + bw, y + bh]]) - 0.5
            half = np.abs(apply_homography(to_virtual, corners)).max(0)  # (2,) symmetric box
            crop = instance_crop([-half[0], -half[1], 2 * half[0], 2 * half[1]],
                                 self.input_size, self.padding)
            k = crop_intrinsics(virtual, crop.left, crop.top, crop.width, crop.height,
                                self.input_size)
            to_crop = k @ view @ np.linalg.inv(source_k)
            points = points @ view.T
            pixels = apply_homography(to_crop, pixels)
            if has_smpl:
                orient = view @ Rotation.from_rotvec(pose[0]).as_matrix()
                pose[0] = Rotation.from_matrix(orient).as_rotvec()
            # PIL works on pixel-corner coordinates: corner = center + 0.5.
            shift = np.array([[1.0, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
            inverse = shift @ np.linalg.inv(to_crop) @ np.linalg.inv(shift)
            method = Image.Transform.PERSPECTIVE
            coefficients = tuple((inverse / inverse[2, 2]).reshape(-1)[:8])
        else:
            crop = instance_crop(row["bbox"], self.input_size, self.padding)
            pixels = crop.to_input(pixels)
            k = crop_intrinsics(source_k, crop.left, crop.top, crop.width, crop.height,
                                self.input_size)
            method = Image.Transform.AFFINE
            coefficients = (crop.width / w, 0.0, crop.left, 0.0, crop.height / h, crop.top)
        image = None
        if self.load_images:
            with Image.open(self.image_root / info["file_name"]) as source:
                image = source.convert("RGB").transform(
                    (w, h), method, coefficients, resample=Image.Resampling.BILINEAR
                )
        if self.training and random.random() < self.flip_probability:
            order = list(self.schema.flip_indices)
            image = None if image is None else ImageOps.mirror(image)
            points = points[order] * [-1.0, 1.0, 1.0]
            pixels = (pixels * [-1.0, 1.0] + [w - 1, 0.0])[order]
            k = flip_intrinsics(k, w)
            view = np.diag([-1.0, 1.0, 1.0]) @ view
            if has_smpl:
                pose = flip_axis_angle(pose, order)
        relative = points - points[list(self.schema.root_indices)].mean(0)
        normalized = (pixels + 0.5) / [w, h]
        inside = ((normalized >= 0) & (normalized < 1)).all(-1)
        as_float = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))  # noqa: E731
        if image is None:
            images = torch.zeros(0)  # lifting models: nothing decoded
        else:
            array = (np.asarray(image, dtype=np.float32) / 255.0 - self.mean) / self.std
            images = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return {
            "images": images,
            "view": as_float(view),
            "points": as_float(points),
            "relative": as_float(relative),
            "coordinates": as_float(normalized),
            "inside": torch.from_numpy(inside),
            "intrinsics": as_float(k),
            "smpl_pose": as_float(pose),
            "smpl_betas": as_float(betas),
            "has_smpl": torch.tensor(has_smpl),
            "annotation_id": torch.tensor(row["id"]),
        }
