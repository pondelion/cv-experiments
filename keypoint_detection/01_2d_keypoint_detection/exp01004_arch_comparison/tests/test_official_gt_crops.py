"""Check target association without using ground-truth keypoint locations."""

from __future__ import annotations

import unittest
from importlib import import_module

import numpy as np
from test_components import TASK  # noqa: F401

instance_crop = import_module("keypoints.data.geometry").instance_crop
target_index = import_module(
    "keypoints.integrations.ultralytics.gt_crops"
).target_index


class OfficialCropTests(unittest.TestCase):
    """Protect GT crop association and original-coordinate recovery."""

    def test_selects_target_box_not_distractor(self) -> None:
        """Prefer the supplied target over another object in crop context."""
        boxes = np.array([[20, 20, 30, 30], [0, 0, 10, 10]])
        self.assertEqual(target_index(boxes, np.array([0, 0, 10, 10])), 1)
        self.assertIsNone(target_index(boxes, np.array([50, 50, 60, 60])))
        self.assertIsNone(
            target_index(np.empty((0, 4)), np.array([0, 0, 10, 10]))
        )

    def test_training_labels_preserve_unknown_and_occluded_points(
        self,
    ) -> None:
        """Leave unknown points unused while retaining labeled occluded points."""
        crop_annotation = import_module(
            "keypoints.integrations.ultralytics.crop_data"
        ).crop_annotation
        row = {
            "id": 7,
            "image_id": 1,
            "bbox": [10, 20, 20, 40],
            "keypoints": [20, 40, 1, 0, 0, 0, 1000, 1000, 2],
        }
        annotation = crop_annotation(row, (256, 192), 1.25)
        points = np.array(annotation["keypoints"]).reshape(-1, 3)
        self.assertEqual(annotation["image_id"], 7)
        self.assertEqual(points[0, 2], 1)
        np.testing.assert_equal(points[1:], np.zeros((2, 3)))
        self.assertEqual(row["keypoints"][-1], 2)

    def test_crop_round_trip_preserves_unclipped_coordinates(self) -> None:
        """Keep out-of-frame padding in the shared rectangular crop."""
        transform = instance_crop([-10, -20, 100, 200], (256, 192))
        points = np.array([[-10, -20], [90, 180], [30, 70]])
        np.testing.assert_allclose(
            transform.to_original(transform.to_input(points)), points
        )
