"""Small CPU tests of self YOLO and mocked official train/export adapters."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import yaml
from PIL import Image
from test_components import TASK, CropTransform, KeypointSchema, build_loss
from test_methods import (
    ROOT,
    FullImageDataset,
    instance_batch,
    metadata_fixture,
    tiny_model,
)

configuration = import_module(
    "keypoints.integrations.ultralytics.configuration"
)
data_adapter = import_module("keypoints.integrations.ultralytics.data")
pipeline = import_module("keypoints.integrations.ultralytics.pipeline")
task_aligned_assignment = import_module(
    "keypoints.losses.yolo"
).task_aligned_assignment


def official_config() -> dict:
    """Read only the official comparison metadata.

    Returns:
        Official R50 configuration dictionary.
    """
    path = TASK / "exp01004_arch_comparison/configs/yolo26_official_r50.json"
    return json.loads(path.read_text())


class YoloTests(unittest.TestCase):
    """Verify mechanism boundaries and integration without real model loads."""

    def test_self_yolo_arbitrary_points_and_gradients(self) -> None:
        """Train both dense branches and the residual flow on tiny tensors."""
        for k in (3, 5):
            model = tiny_model("yolo26", k)
            criterion = build_loss("yolo26", (64, 64))
            criterion.set_progress(0.5)
            images = torch.randn(2, 3, 64, 64)
            output = model(images)
            losses = criterion(output, instance_batch(k))
            self.assertTrue(torch.isfinite(losses["total"]))
            losses["total"].backward()
            for module in (
                model.backbone,
                model.one_to_many,
                model.one_to_one,
                criterion.flow,
            ):
                gradients = [
                    p.grad for p in module.parameters() if p.grad is not None
                ]
                self.assertTrue(gradients)
                self.assertTrue(
                    all(torch.isfinite(g).all() for g in gradients)
                )
                self.assertTrue(any(g.abs().sum() > 0 for g in gradients))
            model.eval()
            with torch.no_grad():
                prediction = model(images)
            self.assertEqual(prediction["coordinates"].shape, (2, 4, k, 2))
            scores = prediction["instance_scores"]
            self.assertTrue((scores[:, :-1] >= scores[:, 1:]).all())
            self.assertNotIn("one_to_many", prediction)

    def test_one_to_one_branch_detaches_shared_features(self) -> None:
        """One-to-one supervision must not update the shared neck/backbone."""
        model = tiny_model("yolo26")
        output = model(torch.randn(2, 3, 64, 64))
        output["coordinates"].sum().backward()
        self.assertTrue(
            all(p.grad is None for p in model.backbone.parameters())
        )
        self.assertTrue(
            any(p.grad is not None for p in model.one_to_one.parameters())
        )
        self.assertTrue(
            all(p.grad is None for p in model.one_to_many.parameters())
        )

    def test_tal_small_box_surrogate_and_negative_targets(self) -> None:
        """Assign tiny boxes without changing regression targets."""
        anchors = torch.tensor(
            [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]
        )
        output = {
            "anchors": anchors,
            "anchor_strides": torch.full((4, 2), 0.5),
            "object_logits": torch.zeros(4),
            "boxes": torch.cat((anchors, torch.full_like(anchors, 0.4)), -1),
        }
        target = torch.tensor([[0.5, 0.5, 0.01, 0.01]])
        original = target.clone()
        one, _ = task_aligned_assignment(output, target, 1)
        many, _ = task_aligned_assignment(output, target, 10)
        self.assertEqual(len(one), 1)
        self.assertGreater(len(many), len(one))
        torch.testing.assert_close(target, original)
        empty, _ = task_aligned_assignment(output, target[:0], 1)
        self.assertEqual(len(empty), 0)
        model = tiny_model("yolo26")
        batch = instance_batch()
        batch["instance_valid"].fill_(False)
        losses = build_loss("yolo26", (64, 64))(
            model(torch.zeros(2, 3, 64, 64)), batch
        )
        self.assertTrue(torch.isfinite(losses["total"]))
        self.assertEqual(losses["one_point"].item(), 0)
        losses["total"].backward()

    def test_letterbox_geometry_roundtrip(self) -> None:
        """Preserve aspect ratio and invert padding without reading images."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            metadata_fixture(path)
            dataset = FullImageDataset(
                path,
                Path(directory),
                KeypointSchema(("a", "b", "c")),
                (64, 96),
                resize_mode="letterbox",
                image_mean=(0, 0, 0),
                image_std=(1, 1, 1),
            )
            with mock.patch(
                "PIL.Image.open",
                side_effect=lambda _: Image.new("RGB", (32, 32)),
            ):
                row = dataset[0]
            pixels = row["coordinates"][0].numpy() * [96, 64] - 0.5
            transform = CropTransform(*row["crop"].tolist(), (64, 96))
            np.testing.assert_allclose(
                transform.to_original(pixels),
                [[5, 6], [10, 11], [15, 16]],
                atol=1e-5,
            )
            torch.testing.assert_close(
                row["images"][:, :, 0], torch.full((3, 64), 114 / 255)
            )

    def test_official_definition_preserves_neck_head(self) -> None:
        """Only replace the backbone and graph references in official YAML."""
        config = official_config()
        source = (
            ROOT
            / config["official"]["source"]
            / config["official"]["model_yaml"]
        )
        original = yaml.safe_load(source.read_text())
        unchanged = copy.deepcopy(original)
        definition = configuration.model_definition(config, original)
        self.assertEqual(original, unchanged)
        self.assertEqual(definition["backbone"][0][2], "TimmBackbone")
        self.assertEqual(
            definition["backbone"][0][3][1:], ["resnet50", [2, 3, 4], False]
        )
        self.assertEqual(definition["backbone"][4:], original["backbone"][9:])
        for old, new in zip(original["head"], definition["head"]):
            self.assertEqual(old[1:], new[1:])
        self.assertEqual(definition["head"][-1][0], [11, 14, 17])
        config["schema"]["names"] = ["corner", "center", "tip"]
        self.assertEqual(
            configuration.model_definition(config, original)["kpt_shape"],
            [3, 3],
        )
        arguments = configuration.train_arguments(
            config, Path("data.yaml"), Path("run/yolo"), "cpu"
        )
        self.assertFalse(arguments["pretrained"])
        self.assertEqual(arguments["workers"], 0)
        self.assertFalse(arguments["amp"])
        self.assertNotIn("optimizer", arguments)
        self.assertNotIn("lr0", arguments)

    def test_official_labels_keep_arbitrary_schema_and_negative_images(
        self,
    ) -> None:
        """Convert labels and symlinks without reading pixels."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            metadata_fixture(source)
            config = official_config()
            config.update(
                schema={"names": ["a", "b", "c"], "category_id": 1},
                image_root="images",
                datasets={"train": "source.json", "val": "source.json"},
            )
            data = json.loads(source.read_text())
            data["annotations"][0]["keypoints"][-3:] = [999, 999, 0]
            lines = data_adapter.label_lines(data, config)
            self.assertEqual(lines[2], [])
            self.assertEqual(len(lines[1][0].split()), 14)
            self.assertEqual(lines[1][0].split()[-3:], ["0", "0", "0"])
            data_path = data_adapter.prepare_data(
                root, config, root / "converted"
            )
            definition = json.loads(data_path.read_text())
            self.assertEqual(definition["kpt_shape"], [3, 3])
            self.assertTrue(
                (root / "converted/images/train/1.png").is_symlink()
            )
            self.assertEqual(
                (root / "converted/labels/train/2.txt").read_text(), ""
            )
            self.assertFalse((root / "images/1.png").exists())

    def test_official_pipeline_train_then_common_export_with_mock_api(
        self,
    ) -> None:
        """Check official train delegation and common export."""
        config = official_config()
        config["schema"] = {"names": ["a", "b", "c"], "category_id": 1}
        trained = []

        class FakeYOLO:
            """Stand in for the official API without creating a model."""

            trainer = SimpleNamespace(args=SimpleNamespace(epochs=1))

            def train(self, **kwargs: object) -> None:
                """Record the official training delegation.

                Args:
                    **kwargs: Arguments passed to the official trainer.
                """
                trained.append(kwargs)

            def predict(self, **kwargs: object) -> list[SimpleNamespace]:
                """Return original-image coordinates without reading a file.

                Args:
                    **kwargs: Official prediction arguments.

                Returns:
                    An artificial positive or negative Results object.
                """
                if Path(kwargs["source"]).stem == "2":
                    return [SimpleNamespace(keypoints=None, boxes=None)]
                points = torch.tensor(
                    [[[5.0, 6.0, 0.9], [10.0, 11.0, 0.7], [15.0, 16.0, 0.5]]]
                )
                return [
                    SimpleNamespace(
                        keypoints=SimpleNamespace(data=points),
                        boxes=SimpleNamespace(conf=torch.tensor([0.8])),
                    )
                ]

        api = SimpleNamespace(YOLO=mock.Mock(return_value=FakeYOLO()))
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            source = temporary / "source.json"
            metadata_fixture(source)
            config.update(
                datasets={s: str(source) for s in ("train", "val", "test")},
                image_root=str(temporary),
            )
            run = temporary / "run"
            with (
                mock.patch.object(
                    pipeline,
                    "input_provenance",
                    return_value={"fixture": True},
                ),
                mock.patch.object(pipeline, "official_api", return_value=api),
                mock.patch(
                    "keypoints.engine.inference.evaluate_predictions",
                    return_value={"scores": {"AP": 1.0}},
                ),
            ):
                pipeline.train_official(ROOT, config, run)
                checkpoint = run / "weights/best.pt"
                checkpoint.parent.mkdir()
                checkpoint.write_text("mock checkpoint; never deserialized")
                destination = temporary / "evaluation"
                pipeline.predict_official(
                    ROOT, config, checkpoint, destination, split="test"
                )
                coverage = json.loads(
                    (destination / "coverage.json").read_text()
                )
                records = json.loads(
                    (destination / "predictions.json").read_text()
                )
            self.assertEqual(len(trained), 1)
            self.assertEqual(api.YOLO.call_count, 2)
            self.assertEqual(coverage["evaluation_image_ids"], [1, 2])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["keypoints"][:2], [5, 6])
            self.assertAlmostEqual(records[0]["score"], 0.8)
            self.assertTrue((run / "official_source.json").exists())

    def test_official_import_rejects_other_sources(self) -> None:
        """Check vendored imports using a mock module."""
        config = official_config()
        source = (
            ROOT / config["official"]["source"] / "ultralytics/__init__.py"
        )
        fake = SimpleNamespace(__file__=str(source), __version__="8.4.211")
        with (
            mock.patch.object(
                pipeline.importlib, "import_module", return_value=fake
            ),
            mock.patch.object(sys, "path", list(sys.path)),
        ):
            self.assertIs(pipeline.official_api(ROOT, config), fake)
            fake.__file__ = "/tmp/other_ultralytics/__init__.py"
            with self.assertRaises(RuntimeError):
                pipeline.official_api(ROOT, config)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main()
