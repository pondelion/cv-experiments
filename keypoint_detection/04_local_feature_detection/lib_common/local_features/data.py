"""Training data: random homography views of COCO images (no annotations).

Each item is ``n_views`` warps of one COCO image (two for pair methods, more
for sequence methods such as TraqPoint). The homography from the image to
every view is known, so the correspondence between any two views is
``H_j @ inv(H_i)``. Photometric changes are applied to each view
independently after the warp.

Shapes: V = views, H x W = view size (rows x columns), 3 = RGB.
"""

from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch

from .homography import sample_homography


def photometric_augmentation() -> A.Compose:
    """Per-view appearance changes (brightness, contrast, gamma, blur, noise, JPEG).

    The set follows SuperPoint / glue-factory homography training: the
    geometry stays exact, only the appearance changes.
    """
    return A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.8),
        A.RandomGamma(gamma_limit=(70, 150), p=0.3),
        A.OneOf([A.MotionBlur(blur_limit=(3, 7)), A.GaussianBlur(blur_limit=(3, 5))], p=0.2),
        A.GaussNoise(std_range=(0.0, 0.04), p=0.3),
        A.ImageCompression(quality_range=(50, 95), p=0.2),
    ])


class CocoHomographyTrain(torch.utils.data.Dataset):
    """Random homography views of the 20k COCO training images.

    Args:
        set_path: ``coco_homography_train_20k_v1.json`` (exp04001).
        datasets_root: Folder the file names are relative to.
        view_size: (W, H) of every view.
        n_views: Views per image.
        photometric: Apply per-view appearance changes.
        difficulty / max_angle: Homography range (exp04001 val settings by default).
        limit: Use only the first N images (smoke tests).
        source_crop: (W, H) random crop of the image taken before the
            homographies (keeps the original scale for small training views,
            e.g. SiLK's 164 x 164); None warps the whole image.
    """

    def __init__(self, set_path: Path, datasets_root: Path, view_size: tuple[int, int] = (640, 480),
                 n_views: int = 2, photometric: bool = True, difficulty: float = 0.7,
                 max_angle: float = 45.0, limit: int | None = None,
                 source_crop: tuple[int, int] | None = None) -> None:
        self.source_crop = tuple(source_crop) if source_crop else None
        self.names = json.loads(Path(set_path).read_text())["file_names"][:limit]
        self.root = Path(datasets_root)
        self.view_size = tuple(view_size)
        self.n_views = n_views
        self.augment = photometric_augmentation() if photometric else None
        self.difficulty, self.max_angle = difficulty, max_angle

    def __len__(self) -> int:
        """Number of source images."""
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        """Views and the homographies image -> view.

        Returns:
            images (V, 3, H, W) float in [0, 1], homographies (V, 3, 3) float64
            (source image pixels -> view pixels), source_size (2,) = (W, H) of the
            source image (after ``source_crop``), name.
        """
        rng = np.random.default_rng()
        image = cv2.cvtColor(cv2.imread(str(self.root / self.names[index])), cv2.COLOR_BGR2RGB)
        if self.source_crop is not None:
            cw, ch = self.source_crop
            image = cv2.copyMakeBorder(image, 0, max(0, ch - image.shape[0]), 0, max(0, cw - image.shape[1]),
                                       cv2.BORDER_CONSTANT)
            x0 = int(rng.integers(0, image.shape[1] - cw + 1))
            y0 = int(rng.integers(0, image.shape[0] - ch + 1))
            image = image[y0:y0 + ch, x0:x0 + cw]
        shape = (image.shape[1], image.shape[0])
        views, homographies = [], []
        for _ in range(self.n_views):
            homography, _ = sample_homography(shape, self.view_size, rng, self.difficulty, max_angle=self.max_angle)
            view = cv2.warpPerspective(image, homography, self.view_size, flags=cv2.INTER_LINEAR)
            if self.augment is not None:
                view = self.augment(image=view)["image"]
            views.append(torch.from_numpy(view).permute(2, 0, 1).float() / 255.0)  # (H, W, 3) -> (3, H, W)
            homographies.append(homography)
        return {"images": torch.stack(views), "homographies": torch.from_numpy(np.stack(homographies)),
                "source_size": torch.tensor(shape), "name": self.names[index]}


def relative_homography(homographies: torch.Tensor, i: int, j: int) -> torch.Tensor:
    """Homography from view i pixels to view j pixels.

    Args:
        homographies: (B, V, 3, 3) source image -> view.

    Returns:
        (B, 3, 3) float32.
    """
    return (homographies[:, j] @ torch.linalg.inv(homographies[:, i])).float()
