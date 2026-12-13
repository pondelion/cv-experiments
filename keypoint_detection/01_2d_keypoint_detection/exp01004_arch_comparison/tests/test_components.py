"""Tiny CPU checks without real backbones or images."""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "lib_common"))
load_config = import_module("keypoints.config").load_config
CropTransform = import_module("keypoints.data.geometry").CropTransform
instance_crop = import_module("keypoints.data.geometry").instance_crop
KeypointSchema = import_module("keypoints.data.schema").KeypointSchema
schema_from_dict = import_module("keypoints.data.schema").schema_from_dict
build_loss = import_module("keypoints.losses").build_loss
MODEL_NAMES = import_module("keypoints.models").MODEL_NAMES
build_model = import_module("keypoints.models").build_model
decode_points = import_module("keypoints.postprocess").decode_points
instance_scores = import_module("keypoints.postprocess").instance_scores
spatial_peak = import_module(
    "keypoints.models.blocks.coordinates"
).spatial_peak


class TinyBackbone(nn.Module):
    """Inject a tiny artificial feature pyramid instead of ResNet50."""

    def __init__(self) -> None:
        """Create four 1x1 projections with only a few channels."""
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Conv2d(3, c, 1) for c in (8, 16, 24, 32)]
        )

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Create bounded feature maps.

        Args:
            images: Small artificial input tensor.

        Returns:
            Four maps with the same stride pattern as the production backbone.
        """
        return [
            layer(F.avg_pool2d(images, 2 ** (i + 2)))
            for i, layer in enumerate(self.layers)
        ]


def synthetic_batch(k: int) -> dict[str, torch.Tensor]:
    """Create labeled points, including a missing label and out-of-crop point.

    Args:
        k: Arbitrary point count, independent of COCO.

    Returns:
        Small training target dictionary.
    """
    points = torch.full((2, k, 2), 0.4)
    points[0, -1] = float("nan")
    points[1, -1] = 1.2
    known = torch.ones((2, k), dtype=torch.bool)
    known[0, -1] = False
    inside = torch.ones_like(known)
    inside[:, -1] = False
    return {
        "coordinates": points,
        "known": known,
        "inside": inside,
        "visible": known.clone(),
        "tolerance": torch.full((2, k, 2), 0.05),
        "labeled": torch.tensor([True, False]),
    }


class ComponentTests(unittest.TestCase):
    """Test meaningful numerical contracts at a tiny artificial scale."""

    def test_arbitrary_point_counts_and_gradients(self) -> None:
        """Check all heads with non-COCO schemas, without building ResNet50."""
        for k in (3, 5):
            for name in MODEL_NAMES:
                if name in ("instances", "yolo26"):
                    continue
                with (
                    self.subTest(k=k, model=name),
                    mock.patch(
                        "keypoints.models.TimmBackbone",
                        side_effect=AssertionError("No full backbone allowed"),
                    ),
                ):
                    model = build_model(
                        name,
                        k,
                        (64, 64),
                        width=16,
                        backbone=TinyBackbone(),
                        channels=(8, 16, 24, 32),
                    )
                    images = torch.randn(2, 3, 64, 64)
                    masks = (
                        torch.ones(2, 1, 64, 64)
                        if name == "mask_probability"
                        else None
                    )
                    output = model(images, masks)
                    self.assertEqual(output["coordinates"].shape, (2, k, 2))
                    self.assertEqual(output["confidence"].shape, (2, k))
                    criterion = build_loss(name, (64, 64))
                    losses = criterion(output, synthetic_batch(k))
                    self.assertTrue(torch.isfinite(losses["total"]).item())
                    losses["total"].backward()
                    gradients = [
                        p.grad
                        for p in model.parameters()
                        if p.grad is not None
                    ]
                    self.assertTrue(gradients)
                    self.assertTrue(
                        all(torch.isfinite(g).all().item() for g in gradients)
                    )
                    points, confidence = decode_points(output, (64, 64))
                    self.assertEqual(points.shape, (2, k, 2))
                    self.assertTrue(torch.isfinite(points).all().item())
                    self.assertTrue(
                        ((confidence >= 0) & (confidence <= 1)).all().item()
                    )

    def test_missing_labels_do_not_change_loss(self) -> None:
        """Changing missing-point targets must not change the objective."""
        batch = synthetic_batch(3)
        logits = torch.randn(2, 3, 8, 8, requires_grad=True)
        loss = build_loss("unet_heatmap", (64, 64))
        before = loss({"heatmaps": logits}, batch)["total"]
        batch["coordinates"][0, -1] = 999.0
        after = loss({"heatmaps": logits}, batch)["total"]
        torch.testing.assert_close(before, after)

    def test_empty_labels_and_binary_targets(self) -> None:
        """Check disk loss gradients and empty-label behavior."""
        output = {"heatmaps": torch.randn(2, 3, 8, 8, requires_grad=True)}
        batch = synthetic_batch(3)
        loss = build_loss("unet_heatmap", (64, 64), target="disk")
        self.assertTrue(torch.isfinite(loss(output, batch)["total"]).item())
        batch["known"].fill_(False)
        empty = loss(output, batch)["total"]
        self.assertEqual(empty.item(), 0.0)
        empty.backward()
        self.assertEqual(output["heatmaps"].grad.abs().sum().item(), 0.0)

    def test_pixel_center_mapping_and_roundtrip(self) -> None:
        """Check non-square crop geometry without opening any image."""
        transform = instance_crop([12.0, 24.0, 80.0, 50.0], (64, 48))
        points = np.array([[0.0, 0.0], [55.5, 73.25], [199.0, -5.0]])
        np.testing.assert_allclose(
            transform.to_original(transform.to_input(points)),
            points,
            atol=1e-5,
        )
        resize = CropTransform(0, 0, 100, 50, (25, 50))
        np.testing.assert_allclose(
            resize.to_input(np.array([[0.0, 0.0]])), [[-0.25, -0.25]]
        )

    def test_peak_decoder_and_instance_scores(self) -> None:
        """A known grid peak must map to the correct input pixel center."""
        logits = torch.zeros(1, 2, 4, 4)
        logits[:, :, 1, 2] = 1.0
        coordinates, confidence = spatial_peak(logits)
        points, confidence = decode_points(
            {"coordinates": coordinates, "confidence": confidence}, (40, 80)
        )
        torch.testing.assert_close(points[0, 0], torch.tensor([49.5, 14.5]))
        torch.testing.assert_close(
            instance_scores(confidence, torch.tensor([0.5])),
            torch.tensor([0.5]),
        )

    def test_mask_is_explicit(self) -> None:
        """Mask-conditioned inference must fail instead of inventing a mask."""
        model = build_model(
            "mask_probability",
            3,
            (64, 64),
            width=16,
            backbone=TinyBackbone(),
            channels=(8, 16, 24, 32),
        )
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 3, 64, 64))
        with mock.patch.object(
            model.backbone, "forward", wraps=model.backbone.forward
        ) as forward:
            model(torch.zeros(2, 3, 64, 64), torch.zeros(2, 1, 64, 64))
            dimmed = forward.call_args.args[0]
            expected = -0.75 * model.input_mean / model.input_std
            torch.testing.assert_close(dimmed, expected.expand_as(dimmed))

    def test_schema_roundtrip_and_invalid_reflection(self) -> None:
        """Check schema serialization and invalid reflections."""
        schema = KeypointSchema(("corner", "center", "tip"), edges=((0, 1),))
        self.assertEqual(schema_from_dict(asdict(schema)), schema)
        with self.assertRaises(ValueError):
            KeypointSchema(("a", "b", "c"), flip_indices=(1, 2, 0))

    def test_backbone_uses_model_metadata_and_preserves_freezing(self) -> None:
        """Check metadata and layouts without importing real timm."""
        wrapper = import_module("keypoints.models.backbones").TimmBackbone

        class FakeFeatures(nn.Module):
            """Provide tiny features matching the timm adapter contract."""

            def __init__(self, channels: tuple[int, ...], nhwc: bool) -> None:
                """Store synthetic stage metadata and layout.

                Args:
                    channels: Five artificial stage channel counts.
                    nhwc: Return channel-last maps when true.
                """
                super().__init__()
                self.layers = nn.ModuleList(
                    [nn.Conv2d(3, c, 1) for c in channels]
                )
                self.feature_info = SimpleNamespace(
                    reduction=lambda: [2, 4, 8, 16, 32],
                    channels=lambda: list(channels),
                )
                self.nhwc = nhwc

            def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
                """Return synthetic stage features.

                Args:
                    images: Small CPU tensor.

                Returns:
                    Five feature maps with metadata-defined widths.
                """
                maps = [
                    layer(F.avg_pool2d(images, 2 ** (i + 1)))
                    for i, layer in enumerate(self.layers)
                ]
                return (
                    [m.permute(0, 2, 3, 1) for m in maps]
                    if self.nhwc
                    else maps
                )

        for name, widths, nhwc in (
            ("family_a", (4, 8, 16, 24, 32), False),
            ("family_b", (5, 7, 11, 13, 17), True),
        ):
            create = mock.Mock(return_value=FakeFeatures(widths, nhwc))
            with (
                self.subTest(name=name),
                mock.patch.dict(
                    sys.modules, {"timm": SimpleNamespace(create_model=create)}
                ),
            ):
                backbone = wrapper(name, frozen=True)
                create.assert_called_once_with(
                    name, features_only=True, pretrained=False, in_chans=3
                )
                self.assertEqual(backbone.channels, widths[1:])
                backbone.train()
                self.assertFalse(backbone.body.training)
                self.assertTrue(
                    all(not p.requires_grad for p in backbone.parameters())
                )
                maps = backbone(torch.zeros(1, 3, 64, 64))
                self.assertEqual([m.shape[1] for m in maps], list(widths[1:]))

    def test_config_accepts_a_different_backbone(self) -> None:
        """Library configuration must not restrict timm names to ResNet50."""
        import tempfile

        original = TASK / "exp01004_arch_comparison/configs/unet_heatmap.json"
        config = json.loads(original.read_text())
        config["backbone"] = "another_feature_pyramid"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(load_config(path)["backbone"], config["backbone"])

    def test_configs_share_the_same_backbone_and_data(self) -> None:
        """Check common experiment backbone and data splits."""
        configs = [
            load_config(p)
            for p in (TASK / "exp01004_arch_comparison/configs").glob("*.json")
        ]
        self.assertEqual(len(configs), 24)
        self.assertEqual({c["backbone"] for c in configs}, {"resnet50"})
        self.assertEqual(
            len({json.dumps(c["datasets"], sort_keys=True) for c in configs}),
            1,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main()
