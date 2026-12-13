"""Pixel-center coordinate transforms for instance crops."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CropTransform:
    """Map original-image coordinates to a resized rectangular crop.

    Attributes:
        left: Crop boundary in original-image coordinates.
        top: Crop boundary in original-image coordinates.
        width: Crop width before resizing.
        height: Crop height before resizing.
        output_size: Model input height and width.
    """

    left: float
    top: float
    width: float
    height: float
    output_size: tuple[int, int]

    def __post_init__(self) -> None:
        """Validate crop dimensions.

        Raises:
            ValueError: Coordinates or dimensions are invalid.
        """
        if not np.isfinite(
            [self.left, self.top, self.width, self.height]
        ).all():
            raise ValueError("Crop coordinates must be finite")
        if min(self.width, self.height, *self.output_size) <= 0:
            raise ValueError("Crop dimensions must be positive")

    def to_input(self, points: np.ndarray) -> np.ndarray:
        """Map original pixel centers to input pixel centers.

        Args:
            points: Array with final dimension two, ordered x/y.

        Returns:
            Input-space coordinates with the same shape.
        """
        h, w = self.output_size
        return (np.asarray(points) - [self.left, self.top] + 0.5) * [
            w / self.width,
            h / self.height,
        ] - 0.5

    def to_original(self, points: np.ndarray) -> np.ndarray:
        """Invert the crop transform without rounding or clipping.

        Args:
            points: Input-space coordinates with final dimension two.

        Returns:
            Original-image coordinates.
        """
        h, w = self.output_size
        return (
            (np.asarray(points) + 0.5) * [self.width / w, self.height / h]
            + [self.left, self.top]
            - 0.5
        )


def instance_crop(
    bbox: list[float], output_size: tuple[int, int], padding: float = 1.25
) -> CropTransform:
    """Expand a box to the input aspect ratio, preserving out-of-image padding.

    Args:
        bbox: Original-image x, y, width, height.
        output_size: Input height and width.
        padding: Multiplicative context around the aspect-adjusted box.

    Returns:
        Transform for the expanded crop.

    Raises:
        ValueError: The box or padding is invalid.
    """
    x, y, width, height = bbox
    if (
        not np.isfinite(bbox).all()
        or min(width, height) <= 0
        or not np.isfinite(padding)
        or padding < 1
    ):
        raise ValueError("Expected a valid box and padding >= 1")
    ratio = output_size[1] / output_size[0]
    crop_w = max(width, height * ratio) * padding
    crop_h = crop_w / ratio
    return CropTransform(
        x + width / 2 - crop_w / 2,
        y + height / 2 - crop_h / 2,
        crop_w,
        crop_h,
        output_size,
    )
