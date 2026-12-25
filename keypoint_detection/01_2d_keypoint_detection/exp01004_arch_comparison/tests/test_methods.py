"""Bounded numerical tests of paper mechanisms and end-to-end adapters."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from test_components import (
    TASK,
    TinyBackbone,
    build_loss,
    build_model,
    synthetic_batch,
)

ROOT = TASK.parents[1]
sys.path.insert(0, str(TASK / "lib_common"))
sparsemax = import_module("keypoints.models.blocks.distributions").sparsemax
minimum_risk = import_module(
    "keypoints.models.blocks.distributions"
).minimum_risk
ResidualFlow = import_module("keypoints.losses.rle").ResidualFlow
FullImageDataset = import_module("keypoints.data.full_image").FullImageDataset
collate_instances = import_module(
    "keypoints.data.full_image"
).collate_instances
KeypointSchema = import_module("keypoints.data.schema").KeypointSchema
KeypointDataset = import_module("keypoints.data.dataset").KeypointDataset
predict_dataset = import_module("keypoints.engine.inference").predict_dataset
load_config = import_module("keypoints.config").load_config
MODEL_NAMES = import_module("keypoints.interfaces").MODEL_NAMES


def tiny_model(name: str, k: int = 3) -> torch.nn.Module:
    """Construct only tiny injected feature extractors.

    Args:
        name: Registered architecture.
        k: Arbitrary point count.

    Returns:
        Small CPU model without timm construction.
    """
    return build_model(
        name,
        k,
        (64, 64),
        width=16,
        backbone=TinyBackbone(),
        channels=(8, 16, 24, 32),
        num_queries=4,
        edges=((0, 1),),
    )


def instance_batch(k: int = 3) -> dict[str, torch.Tensor]:
    """Create two images, one with two objects and one negative image.

    Args:
        k: Point labels per object.

    Returns:
        Padded two-object target tensors.
    """
    batch = synthetic_batch(k)
    result = {
        key: value[:, None].expand(-1, 2, *value.shape[1:]).clone()
        for key, value in batch.items()
        if key != "labeled"
    }
    result["boxes"] = torch.tensor(
        [
            [[0.3, 0.3, 0.4, 0.4], [0.7, 0.7, 0.3, 0.3]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    )
    result["coordinates"][0, 1] = 0.7
    result["instance_valid"] = torch.tensor([[True, True], [False, False]])
    return result


def metadata_fixture(path: Path) -> None:
    """Write only tiny annotation metadata; no image files are created.

    Args:
        path: Temporary JSON destination.
    """
    path.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "keypoints": ["a", "b", "c"]}],
                "images": [
                    {
                        "id": i,
                        "file_name": f"{i}.png",
                        "height": 32,
                        "width": 32,
                    }
                    for i in (1, 2)
                ],
                "annotations": [
                    {
                        "id": i,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [1, 2, 20, 20],
                        "area": 400,
                        "keypoints": [5, 6, 2, 10, 11, 1, 15, 16, 2],
                    }
                    for i in (1, 2)
                ],
            }
        )
    )


class MethodTests(unittest.TestCase):
    """Test distinct computations, gradient paths, and train/eval wiring."""

    def test_catalog_configs_cover_every_registered_model(self) -> None:
        """Validate every comparison config and its implementation."""
        root = TASK / "exp01004_arch_comparison"
        catalog = json.loads((root / "comparisons.json").read_text())
        self.assertEqual(len(catalog), 26)
        self.assertEqual(len({row["id"] for row in catalog}), len(catalog))
        for row in catalog:
            config = load_config(root / row["config"])
            self.assertEqual(config["model"], row["model"])
            self.assertEqual(config["comparison_id"], row["id"])
            config.update(width=16, input_size=[64, 64], num_queries=4)
            if config.get("backend") == "ultralytics":
                continue
            backbone = TinyBackbone()
            backbone.channels = (8, 16, 24, 32)
            with mock.patch(
                "keypoints.models.TimmBackbone", return_value=backbone
            ):
                model = import_module("keypoints.engine.common").make_model(
                    config
                )
                masks = (
                    torch.ones(2, 1, 64, 64)
                    if row["model"] == "mask_probability"
                    else None
                )
                output = model(torch.zeros(2, 3, 64, 64), masks)
                self.assertEqual(output["coordinates"].shape[-2:], (17, 2))
        self.assertEqual(
            {row["model"] for row in catalog},
            set(MODEL_NAMES) | {"yolo26_official"},
        )
        self.assertEqual(
            {root / row["config"] for row in catalog},
            set((root / "configs").glob("*.json")),
        )

    def test_sparsemax_support_and_gradient(self) -> None:
        """Sparsemax must normalize, create exact zeros, and backpropagate."""
        logits = torch.tensor([[0.4, 0.2, -5.0]], requires_grad=True)
        probability = sparsemax(logits)
        torch.testing.assert_close(
            probability, torch.tensor([[0.6, 0.4, 0.0]])
        )
        (probability * torch.tensor([[1.0, 2.0, 9.0]])).sum().backward()
        torch.testing.assert_close(
            logits.grad, torch.tensor([[-0.5, 0.5, 0.0]])
        )

    def test_bayes_decode_prefers_a_cluster_over_isolated_maximum(
        self,
    ) -> None:
        """Select a cluster using expected risk."""
        probability = torch.zeros(1, 1, 1, 11)
        probability[..., 1] = 0.35
        probability[..., 8] = 0.34
        probability[..., 9] = 0.31
        coordinates, quality = minimum_risk(probability, radius=0.12)
        self.assertGreater(coordinates[0, 0, 0].item(), 0.7)
        self.assertGreater(quality.item(), 0.5)

    def test_residual_flow_has_correct_identity_density_and_gradients(
        self,
    ) -> None:
        """Check identity-coupling density and flow learning."""
        flow = ResidualFlow()
        for parameter in flow.parameters():
            torch.nn.init.zeros_(parameter)
        residual = torch.tensor([[0.1, 0.7], [1.2, -0.3]])
        expected = -0.5 * (residual.square() + math.log(2 * math.pi)).sum(-1)
        torch.testing.assert_close(flow.log_prob(residual), expected)
        (-flow.log_prob(residual).mean()).backward()
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in flow.parameters()
            )
        )

    def test_set_loss_is_permutation_invariant_and_trains_background(
        self,
    ) -> None:
        """Check permutation invariance and negative-image gradients."""
        model = tiny_model("instances")
        output = model(torch.randn(2, 3, 64, 64))
        batch = instance_batch()
        criterion = build_loss("instances", (64, 64))
        before = criterion(output, batch)
        reversed_batch = {key: value.flip(1) for key, value in batch.items()}
        after = criterion(output, reversed_batch)
        torch.testing.assert_close(before["total"], after["total"])
        output["object_logits"].retain_grad()
        before["total"].backward()
        self.assertTrue((output["object_logits"].grad[1] > 0).all())
        self.assertGreater(
            model.point_box_head.weight.grad.abs().sum().item(), 0
        )
        self.assertGreater(model.box_head.weight.grad.abs().sum().item(), 0)

    def test_negative_only_set_batch_is_finite(self) -> None:
        """Train objectness for all-negative batches."""
        model = tiny_model("instances")
        output = model(torch.randn(2, 3, 64, 64))
        batch = instance_batch()
        batch["instance_valid"].fill_(False)
        losses = build_loss("instances", (64, 64))(output, batch)
        self.assertTrue(torch.isfinite(losses["total"]))
        self.assertEqual(losses["point"].item(), 0)
        losses["total"].backward()

    def test_whole_image_adapter_preserves_negative_image_coverage(
        self,
    ) -> None:
        """Use generated pixels in memory, never read image files."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            metadata_fixture(path)
            dataset = FullImageDataset(
                path,
                Path(directory),
                KeypointSchema(("a", "b", "c")),
                (64, 64),
            )
            with mock.patch(
                "PIL.Image.open",
                side_effect=lambda _: Image.new("RGB", (32, 32)),
            ):
                first, negative = dataset[0], dataset[1]
                self.assertEqual(len(first["boxes"]), 2)
                self.assertEqual(len(negative["boxes"]), 0)
                padded = collate_instances([first, negative])
                self.assertFalse(padded["instance_valid"][1].any())
                records, coverage = predict_dataset(
                    tiny_model("instances"), dataset, torch.device("cpu"), 2
                )
            self.assertEqual(coverage["evaluation_image_ids"], [1, 2])
            self.assertEqual(len(records), 8)
            self.assertEqual(coverage["box_source"], "predicted")

    def test_hidden_labels_are_removed_before_training(self) -> None:
        """Remove hidden coordinates and visibility before loss computation."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            metadata_fixture(path)
            dataset = KeypointDataset(
                path,
                Path(directory),
                KeypointSchema(("a", "b", "c")),
                (64, 64),
                training=True,
                labeled_fraction=0.5,
            )
            with mock.patch(
                "PIL.Image.open",
                side_effect=lambda _: Image.new("RGB", (32, 32)),
            ):
                rows = [dataset[i] for i in range(len(dataset))]
            hidden = [row for row in rows if not row["labeled"]]
            self.assertEqual(len(hidden), 1)
            self.assertFalse(hidden[0]["known"].any())
            self.assertFalse(hidden[0]["visible"].any())
            self.assertEqual(hidden[0]["coordinates"].abs().sum().item(), 0)

    def test_reviewers_are_supervised_and_updated_by_ema(self) -> None:
        """Train both students/reviewers, then apply the paper EMA update."""
        model = tiny_model("teacher_reviewer")
        model.train()
        batch = synthetic_batch(3)
        batch["known"][1].fill_(False)
        batch["inside"][1].fill_(False)
        output = model(torch.randn(2, 3, 64, 64))
        losses = build_loss("teacher_reviewer", (64, 64))(output, batch)
        losses["total"].backward()
        for student in model.students:
            self.assertTrue(
                any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in student.parameters()
                )
            )
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.reviewers.parameters()
            )
        )
        reviewer = next(model.reviewers[0].parameters())
        student = next(model.students[0].parameters())
        before = reviewer.detach().clone()
        with torch.no_grad():
            student.add_(1)
        expected = before * model.decay + student.detach() * (1 - model.decay)
        model.update_state()
        torch.testing.assert_close(reviewer, expected)
        self.assertTrue(model.reviewers[0].training)

    def test_structured_loss_pushes_up_target_score(self) -> None:
        """Push GT scores up and incorrect scores down."""
        logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
        batch = {
            "coordinates": torch.tensor([[[0.375, 0.375]]]),
            "known": torch.ones(1, 1, dtype=torch.bool),
            "inside": torch.ones(1, 1, dtype=torch.bool),
        }
        loss = build_loss("structured", (64, 64), sigma_pixels=1)
        loss({"heatmaps": logits}, batch)["total"].backward()
        self.assertLess(logits.grad[0, 0, 1, 1].item(), 0)
        self.assertGreater(logits.grad[0, 0, 3, 3].item(), 0)

    def test_dsnt_regularizes_shape_even_with_equal_coordinates(self) -> None:
        """JS regularization distinguishes equal-mean spatial distributions."""
        grid = (torch.arange(4) + 0.5) / 4
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        good = (
            -0.5
            * (((xx - 0.5) / 0.15).square() + ((yy - 0.5) / 0.15).square())
        )[None, None]
        bad = -good
        coordinates = torch.tensor([[[0.5, 0.5]]])
        batch = {
            "coordinates": coordinates,
            "known": torch.ones(1, 1, dtype=torch.bool),
            "inside": torch.ones(1, 1, dtype=torch.bool),
        }
        criterion = build_loss("dsnt", (64, 64), sigma_pixels=9.6)
        before = criterion(
            {"coordinates": coordinates, "heatmaps": good}, batch
        )
        after = criterion({"coordinates": coordinates, "heatmaps": bad}, batch)
        self.assertEqual(before["coordinate"].item(), 0)
        self.assertGreater(after["js"].item(), before["js"].item() + 0.1)

    def test_spatial_regression_joint_objective(self) -> None:
        """Check the SAR quality mixture and selector gradient direction."""
        dense = torch.tensor(
            [[[[[0.3, 0.9]], [[0.4, 0.9]]]]], requires_grad=True
        )
        selection = torch.zeros(1, 1, 1, 2, requires_grad=True)
        batch = {
            "coordinates": torch.tensor([[[0.3, 0.4]]]),
            "known": torch.ones(1, 1, dtype=torch.bool),
            "inside": torch.ones(1, 1, dtype=torch.bool),
        }
        criterion = build_loss("spatial_regression", (64, 64))
        loss = criterion(
            {"dense_coordinates": dense, "selection_logits": selection}, batch
        )["total"]
        self.assertAlmostEqual(
            loss.item(), -math.log((1 + math.exp(-17.6)) / 2 + 1e-6), places=5
        )
        loss.backward()
        self.assertLess(selection.grad[0, 0, 0, 0].item(), 0)
        self.assertGreater(selection.grad[0, 0, 0, 1].item(), 0)

    def test_dark_subpixel_gaussian_and_border_fallback(self) -> None:
        """Taylor refinement reduces peak quantization error safely."""
        dark = import_module("keypoints.models.dark").dark_coordinates
        grid = torch.arange(9).float()
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        heatmap = (-((xx - 4.25).square() + (yy - 3.7).square()) / 2).exp()
        coordinates = dark(heatmap[None, None])[0, 0] * 9 - 0.5
        self.assertLess(
            torch.linalg.vector_norm(
                coordinates - torch.tensor([4.25, 3.7])
            ).item(),
            0.1,
        )
        border = torch.zeros(1, 1, 9, 9)
        border[..., 0, 0] = 1
        self.assertTrue(torch.isfinite(dark(border)).all())

    def test_learned_loss_state_is_optimized_and_saved(self) -> None:
        """Run one tiny artificial training step through the shared engine."""
        engine = import_module("keypoints.engine.trainer")
        config = load_config(
            TASK / "exp01004_arch_comparison/configs/rle.json"
        )
        config.update(
            epochs=1,
            batch_size=2,
            input_size=[64, 64],
            implementation_status="original",
        )
        batch = synthetic_batch(3)
        batch["coordinates"] = torch.nan_to_num(batch["coordinates"])
        batch["images"] = torch.randn(2, 3, 64, 64)
        batch["masks"] = torch.zeros(2, 1, 64, 64)

        class ArtificialDataset(torch.utils.data.Dataset):
            """Supply only in-memory tensors to the shared trainer."""

            mask_source = "none"

            def __len__(self) -> int:
                """Return the artificial batch size.

                Returns:
                    Two samples.
                """
                return 2

            def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
                """Select one artificial row.

                Args:
                    index: Sample index.

                Returns:
                    In-memory training tensors.
                """
                return {key: value[index] for key, value in batch.items()}

        model = tiny_model("rle")
        criterion = build_loss("rle", (64, 64))
        before = [p.detach().clone() for p in criterion.parameters()]
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(engine, "make_model", return_value=model),
            mock.patch.object(
                engine, "make_dataset", return_value=ArtificialDataset()
            ),
            mock.patch.object(engine, "input_provenance", return_value={}),
            mock.patch.object(engine, "build_loss", return_value=criterion),
            mock.patch.object(
                engine,
                "predict_dataset",
                return_value=([], {"mean_normalized_error": 0.1}),
            ),
            mock.patch.object(engine, "evaluate_predictions", return_value={}),
        ):
            destination = Path(directory) / "run"
            engine.train(ROOT, config, destination)
            state = torch.load(destination / "best.pt", weights_only=True)
        self.assertTrue(state["criterion"])
        self.assertTrue(
            any(
                not torch.equal(a, c)
                for a, c in zip(before, criterion.parameters())
            )
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main()
