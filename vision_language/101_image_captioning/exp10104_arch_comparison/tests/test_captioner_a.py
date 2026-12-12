"""CPU checks for causal decoding, image conditioning, data isolation and VRAM caps."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import torch

from vision_language.lib_common.runtime import configure_device
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.dataset import load_coco_caption_split
from captioning.models.blocks.decoder.transformer import DecoderConfig, TransformerCaptionDecoder
from captioning.data.tokenizer import Vocabulary
from captioning.losses import CaptionCrossEntropy

from captioning.data.dataset import collate_captions


def fixture_loader(dataset, features):
    """Build one complete CPU epoch for loss and checkpoint fixtures.

    Args:
        dataset: Fixture with unpadded image-caption rows.
        features: Tensor inputs supplied to the test identity encoder.

    Returns:
        Finite DataLoader with a single effective batch.
    """
    rows = [(features[image_id], torch.tensor(tokens), image_id)
            for image_id, tokens in dataset.rows]
    return torch.utils.data.DataLoader(rows, batch_size=len(rows), collate_fn=collate_captions)

from helpers import decoder_outputs, fixture_captioner


class CaptionerTests(unittest.TestCase):
    """Verify model behavior without downloading weights or initializing CUDA."""

    def setUp(self) -> None:
        """Create a tiny deterministic decoder and spatial image features."""
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.model = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 2, 2, 2, 10, 0.0))
        self.model.eval()
        self.features = torch.randn(2, 4, 8)
        self.tokens = torch.tensor([[1, 4, 5, 2], [1, 6, 7, 2]])

    def test_causal_mask_and_image_conditioning(self) -> None:
        """Future text must not change past logits; swapped images must change logits."""
        original = self.model(self.features, self.tokens)
        changed = self.tokens.clone()
        changed[:, 2:] = 9
        mutated = self.model(self.features, changed)
        torch.testing.assert_close(original[:, :2], mutated[:, :2])
        swapped = self.model(self.features.flip(0), self.tokens)
        self.assertGreater(float((original - swapped).abs().mean().detach()), 1e-5)

    def test_shift_padding_and_gradient(self) -> None:
        """PAD targets have no loss and the image cross-attention receives gradients."""
        short = self.tokens[:, :3]
        padded = torch.nn.functional.pad(short, (0, 2))
        a = CaptionCrossEntropy()(
            decoder_outputs(self.model, {'features': self.features, 'tokens': short}),
            {},
        )
        b = CaptionCrossEntropy()(
            decoder_outputs(self.model, {'features': self.features, 'tokens': padded}),
            {},
        )
        torch.testing.assert_close(a, b)
        a.backward()
        gradient = self.model.blocks[0].cross_attention.k.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0)

    def test_eos_and_generation_bound(self) -> None:
        """Generation stops on EOS and never emits PAD/BOS as an active next token."""
        with torch.no_grad():
            self.model.head.weight.zero_()
            self.model.head.bias.zero_()
            self.model.head.bias[0] = 100
            self.model.head.bias[1] = 100
            self.model.head.bias[2] = 50
        ids = self.model.generate(self.features)
        self.assertEqual(ids.tolist(), [[1, 2], [1, 2]])
        with torch.no_grad():
            self.model.head.bias[4] = 60
        ids = self.model.generate(self.features)
        self.assertEqual(ids.shape[1], 10)
        self.assertTrue(ids[:, 1:].eq(4).all())

    def test_vocabulary_and_checkpoint_roundtrip(self) -> None:
        """Unknown val words stay UNK; a serialized decoder reproduces predictions."""
        vocabulary = Vocabulary.build(["a dog.", "a cat."], max_size=20, min_count=1)
        self.assertEqual(vocabulary.encode("unseen", 3), [1, 3, 2])
        self.assertEqual(vocabulary.encode("a dog and cat", 3)[-1], 2)
        expected = self.model(self.features, self.tokens)
        clone = TransformerCaptionDecoder(self.model.config).eval()
        clone.load_state_dict(self.model.state_dict())
        torch.testing.assert_close(expected, clone(self.features, self.tokens))

    def test_split_subset_keeps_all_references(self) -> None:
        """Subset selection is deterministic and retains every caption for selected IDs."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.json"
            path.write_text(json.dumps({"images": [{"id": i, "file_name": f"{i}.jpg"}
                                                    for i in range(6)],
                "annotations": [{"image_id": i, "caption": f"caption {j}"}
                                for i in range(6) for j in range(5)]}))
            images, captions = load_coco_caption_split(path, 3, 42)
            self.assertEqual(load_coco_caption_split(path, 3, 42), (images, captions))
            self.assertEqual(len(images), 3)
            self.assertTrue(all(len(c) == 5 for c in captions.values()))
            with self.assertRaises(ValueError):
                load_coco_caption_split(path, 7)

    def test_memory_limit_order_and_free_memory_guard(self) -> None:
        """Set the allocator fraction before device activation or memory queries."""
        events = []
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties") as properties, \
             patch(
                 'torch.cuda.set_per_process_memory_fraction',
                 side_effect=lambda *a: events.append('cap'),
             ) as cap, \
             patch("torch.cuda.set_device", side_effect=lambda *a: events.append("device")), \
             patch(
                 'torch.cuda.mem_get_info',
                 side_effect=lambda *a: events.append('free') or (12 * 2 ** 30, 16 * 2 ** 30),
             ), \
             patch("torch.cuda.reset_peak_memory_stats"):
            properties.return_value.total_memory = 16 * 2**30
            _, report = configure_device("cuda:0", 4, 2, 1)
        self.assertEqual(events, ["cap", "device", "free"])
        self.assertEqual(cap.call_args.args[0], 0.25)
        self.assertEqual(report["allocator_limit_bytes"], 4 * 2**30)
        with self.assertRaises(ValueError):
            configure_device("cpu", 0)
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties") as properties, \
             patch("torch.cuda.set_per_process_memory_fraction"), patch("torch.cuda.set_device"), \
             patch("torch.cuda.mem_get_info", return_value=(5 * 2**30, 16 * 2**30)):
            properties.return_value.total_memory = 16 * 2**30
            with self.assertRaises(RuntimeError):
                configure_device("cuda:0", 4, 2, 1)

    def test_tiny_batch_can_be_learned(self) -> None:
        """The custom decoder can reduce loss on a fixed synthetic training batch."""
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        before = float(
            CaptionCrossEntropy()(
                decoder_outputs(self.model, {'features': self.features, 'tokens': self.tokens}),
                {},
            ).detach(),
        )
        for _ in range(35):
            optimizer.zero_grad()
            loss = CaptionCrossEntropy()(
                decoder_outputs(self.model, {'features': self.features, 'tokens': self.tokens}),
                {},
            )
            loss.backward()
            optimizer.step()
        after = float(
            CaptionCrossEntropy()(
                decoder_outputs(self.model, {'features': self.features, 'tokens': self.tokens}),
                {},
            ).detach(),
        )
        self.assertLess(after, before / 3)


class ConvergenceTests(unittest.TestCase):
    """Check early stopping boundaries and meaningful validation improvements."""

    @staticmethod
    def history(epochs: int) -> list[dict]:
        """Create a constant-score validation history.

        Args:
            epochs: Number of completed validation epochs.

        Returns:
            Ordered validation records.
        """
        return [{"epoch": epoch, "scores": {"CIDEr_D": 1.0}}
                for epoch in range(1, epochs + 1)]

    def test_patience_boundary(self) -> None:
        """Stop on exactly twenty epochs without improvement, without a minimum budget."""
        from captioning.engine.trainer import early_stopping_status
        self.assertFalse(early_stopping_status([])["should_stop"])
        self.assertFalse(early_stopping_status(self.history(20))["should_stop"])
        self.assertTrue(early_stopping_status(self.history(21))["should_stop"])

    def test_improvement_resets_patience(self) -> None:
        """A meaningful improvement restarts the patience window."""
        from captioning.engine.trainer import early_stopping_status
        history = self.history(40)
        for point in history[19:]:
            point["scores"]["CIDEr_D"] = 1.02
        self.assertFalse(early_stopping_status(history[:39])["should_stop"])
        self.assertTrue(early_stopping_status(history)["should_stop"])

    def test_small_fluctuations_do_not_reset_patience(self) -> None:
        """Subthreshold noise does not prolong a validation plateau."""
        from captioning.engine.trainer import early_stopping_status
        history = self.history(21)
        for point in history[1:]:
            point["scores"]["CIDEr_D"] += 0.004
        status = early_stopping_status(history)
        self.assertTrue(status["should_stop"])
        self.assertEqual(status["best_epoch"], 2)
        self.assertEqual(status["last_improvement_epoch"], 1)
        self.assertEqual(status["epochs_without_improvement"], 20)
        self.assertEqual(status["remaining_epochs"], 0)
        self.assertEqual(status["stop_epoch_if_no_improvement"], 21)

    def test_lr_reduction_precedes_early_stopping(self) -> None:
        """Give the reduced LR two training epochs before the unchanged patience-five stop."""
        from captioning.engine.trainer import build_lr_scheduler, early_stopping_status

        for patience, expected_reduction in ((5, None), (2, 4)):
            optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=3e-4)
            configuration = {"name": "ReduceLROnPlateau", "mode": "max", "factor": .5,
                             "patience_epochs": patience, "threshold_raw": .005, "min_lr": 1e-6}
            scheduler = build_lr_scheduler(optimizer, configuration)
            first_reduction = None
            for epoch in range(1, 7):
                optimizer.step()
                scheduler.step(1.0)
                if optimizer.param_groups[0]["lr"] < 3e-4 and first_reduction is None:
                    first_reduction = epoch
                stopping = early_stopping_status(self.history(epoch), patience=5)
                self.assertEqual(stopping["should_stop"], epoch == 6)
            self.assertEqual(first_reduction, expected_reduction)

    def test_plateau_resume_retains_bad_epoch_count_and_group_minimum(self) -> None:
        """Continue the same LR trajectory after restoring scheduler and optimizer state."""
        from captioning.engine.trainer import build_lr_scheduler

        configuration = {"name": "ReduceLROnPlateau", "mode": "max", "factor": .5,
                         "patience_epochs": 2, "threshold_raw": .005, "min_lr": 1e-6}
        optimizer = torch.optim.SGD([{"params": [torch.nn.Parameter(torch.ones(1))],
                                      "lr": 3e-4, "min_lr": 5e-5}])
        scheduler = build_lr_scheduler(optimizer, configuration)
        for score in (1.0, .99, .99):
            optimizer.step()
            scheduler.step(score)
        restored_optimizer = torch.optim.SGD([{"params": [torch.nn.Parameter(torch.ones(1))],
                                               "lr": 3e-4, "min_lr": 5e-5}])
        restored = build_lr_scheduler(restored_optimizer, configuration)
        restored_optimizer.load_state_dict(optimizer.state_dict())
        restored.load_state_dict(scheduler.state_dict())
        for score in [.99] * 15:
            optimizer.step()
            scheduler.step(score)
            restored_optimizer.step()
            restored.step(score)
            self.assertEqual(optimizer.param_groups[0]["lr"], restored_optimizer.param_groups[0]["lr"])
        self.assertEqual(optimizer.param_groups[0]["lr"], 5e-5)


class BackbonePolicyTests(unittest.TestCase):
    """Confirm that update policy changes real gradients, not just labels."""

    def test_freeze_policy_and_gradients(self) -> None:
        """Frozen features have no gradient; unfrozen features update encoder weights."""
        from torch import nn
        from captioning.models.blocks.backbone.timm_backbone import TimmBackbone

        class TinyVision(nn.Module):
            """Small patch encoder to test policy without external weights."""

            def __init__(self):
                """Create trainable image patches and the minimal timm interface."""
                super().__init__()
                self.projection = nn.Conv2d(3, 8, 16, 16)
                self.num_features, self.num_prefix_tokens = 8, 1

            def forward_features(self, images):
                """Create ordered patch features with an unused CLS prefix.

                Args:
                    images: Input image batch.

                Returns:
                    Patch sequence with a leading zero CLS token.
                """
                patches = self.projection(images).flatten(2).transpose(1, 2)
                return torch.cat((patches[:, :1]*0, patches), dim=1)

        for train_backbone in (False, True):
            with patch("pathlib.Path.is_file", return_value=True), \
                 patch("timm.create_model", return_value=TinyVision()) as create_model, \
                 patch(
                     'timm.data.resolve_model_data_config',
                     return_value={'input_size': (3, 224, 224)},
                 ), \
                 patch("timm.data.create_transform", return_value=None):
                encoder = TimmBackbone(
                    'vit_tiny_patch16_224',
                    image_size=384,
                    train_backbone=train_backbone,
                )
            create_model.assert_called_once_with(
                "vit_tiny_patch16_224", pretrained=True, num_classes=0, dynamic_img_size=True,
            )
            encoder.train()
            features = encoder(torch.randn(2,3,32,32))
            self.assertEqual(features.requires_grad, train_backbone)
            self.assertEqual(encoder.training, train_backbone)
            if train_backbone:
                features.square().mean().backward()
                self.assertGreater(float(encoder.encoder.projection.weight.grad.abs().sum()), 0)


class StorageRetentionTests(unittest.TestCase):
    """Retain required weights while removing obsolete optimizer and duplicate state."""

    def test_completed_checkpoint_is_compact_and_lossless(self) -> None:
        """Compaction preserves decoder/encoder tensors and final prediction files."""
        from captioning.engine.checkpoint import (
            save_checkpoint, read_checkpoint, compact_checkpoint, cleanup_completed_run)
        decoder = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 1, 2, 2, 10, 0.0))
        model = fixture_captioner(decoder, train_backbone=True)
        optimizer = torch.optim.AdamW(model.parameters())
        outputs = model.forward_train({"images": torch.randn(2, 3, 8),
                                       "tokens": torch.tensor([[1, 4, 2], [1, 5, 2]])})
        CaptionCrossEntropy()(outputs, {}).backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            best = root / "best.pt"
            save_checkpoint(best, model, optimizer, {"test":True}, 100, 1.0)
            original = read_checkpoint(best)
            compact_checkpoint(best)
            compact = read_checkpoint(best)
            self.assertTrue(compact["inference_only"])
            self.assertNotIn("optimizer", compact)
            self.assertEqual(compact["format_version"], 2)
            for name in original["model"]:
                torch.testing.assert_close(original["model"][name], compact["model"][name])
            for name in ("last.pt", "val.metrics.json", "test.predictions.json"):
                (root / name).write_text("temporary")
            (root / 'training_summary.json').write_text(
                json.dumps({'artifacts': {'last_checkpoint': 'last.pt'}}),
            )
            cleanup_completed_run(root)
            self.assertFalse((root / "last.pt").exists())
            self.assertFalse((root / "val.metrics.json").exists())
            self.assertTrue((root / "test.predictions.json").exists())
            self.assertTrue(best.exists())


if __name__ == "__main__":
    unittest.main()


class InputPipelineTests(unittest.TestCase):
    """Check standard loader coverage, final batches and reproducible epoch shuffles."""

    def test_finite_loader_coverage_and_epoch_shuffle(self) -> None:
        """Each caption is visited once, including the final partial batch."""
        from captioning.data.dataset import CaptionDataset
        dataset = [(torch.zeros(3, 8, 8), torch.tensor([1, 4, 2]), index)
                   for index in range(19)]
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=8, collate_fn=collate_captions,
            sampler=torch.utils.data.RandomSampler(dataset, generator=torch.Generator()),
        )
        orders = []
        for seed in (42, 42, 43):
            loader.sampler.generator.manual_seed(seed)
            batches = list(loader)
            self.assertEqual([len(batch["image_ids"]) for batch in batches], [8, 8, 3])
            order = [image_id for batch in batches for image_id in batch["image_ids"]]
            self.assertEqual(sorted(order), list(range(19)))
            orders.append(order)
        self.assertEqual(orders[0], orders[1])
        self.assertNotEqual(orders[0], orders[2])


class SharedTrainingTests(unittest.TestCase):
    """Verify optimizer semantics after moving the loop into the task library."""

    def test_accumulated_update_and_resume_match_full_batch(self) -> None:
        """Unequal caption lengths retain token weighting and exact resume behavior."""
        import copy
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import (
            save_checkpoint,
            read_checkpoint,
            restore_training_state,
        )

        torch.set_num_threads(1)
        torch.manual_seed(17)
        decoder = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 2, 2, 2, 10, 0.0))
        data = SimpleNamespace(rows=[(0, [1, 4, 2]), (1, [1, 5, 6, 7, 2]),
                                     (2, [1, 8, 9, 2]), (3, [1, 5, 2])])
        features = torch.randn(4, 3, 8)
        encoder = torch.nn.Identity()
        args = SimpleNamespace(
            warmup_steps=4,
            lr=0.0003,
            seed=42,
            log_interval_seconds=300,
            batch_size=2,
            train_backbone=False,
        )
        decoder = fixture_captioner(decoder)
        full = copy.deepcopy(decoder)
        optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr)
        reference_optimizer = torch.optim.AdamW(full.parameters(), lr=args.lr)
        accumulated_loss = train_one_epoch(
            decoder,
            fixture_loader(data, features),
            optimizer,
            CaptionCrossEntropy(),
            torch.device('cpu'),
            args,
            0,
        )['train_loss']
        args.batch_size = 4
        full_loss = train_one_epoch(
            full,
            fixture_loader(data, features),
            reference_optimizer,
            CaptionCrossEntropy(),
            torch.device('cpu'),
            args,
            0,
        )['train_loss']
        torch.testing.assert_close(accumulated_loss, full_loss)
        for actual, expected in zip(decoder.parameters(), full.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            metadata = {"protocol": "isolated CPU unit test"}
            save_checkpoint(path, decoder, optimizer, metadata, 1, 0.5)
            restored = copy.deepcopy(decoder)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=args.lr)
            self.assertEqual(restore_training_state(read_checkpoint(
                path,
            ), restored, restored_optimizer,
                                                   metadata), (1, 0.5))
            train_one_epoch(
                decoder,
                fixture_loader(data, features),
                optimizer,
                CaptionCrossEntropy(),
                torch.device('cpu'),
                args,
                1,
            )
            train_one_epoch(
                restored,
                fixture_loader(data, features),
                restored_optimizer,
                CaptionCrossEntropy(),
                torch.device('cpu'),
                args,
                1,
            )
            for actual, expected in zip(restored.parameters(), decoder.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class PeriodicEvaluationTests(unittest.TestCase):
    """Verify periodic test uses the complete selected set and separate artifacts."""

    def test_periodic_test_keeps_all_images_and_separate_output(self) -> None:
        """Training-time test does not overwrite the final test prediction file."""
        from captioning.engine.trainer import evaluate_training_split
        dataset = SimpleNamespace(images={index: "unused" for index in range(5000)})
        result = {"coverage": {"evaluated_images": 5000}, "scores": {"CIDEr_D": 1.0}}
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(experiment=Path(directory), name="fixture", batch_size=32,
                                   eval_metrics=["bleu", "rouge", "cider"], image_workers=0)
            with patch("captioning.engine.trainer.evaluate_split", return_value=result) as evaluate:
                actual = evaluate_training_split(None, dataset, None, args, split='test')
            self.assertEqual(actual, result)
            arguments = evaluate.call_args.args
            self.assertIs(arguments[1], dataset)
            self.assertEqual(arguments[4].name, "captions_test.json")
            self.assertEqual(arguments[5].name, "periodic_test.predictions.json")
            self.assertEqual(arguments[6], ("bleu", "rouge", "cider"))
            self.assertEqual(
                json.loads(
                    (Path(directory) / 'runs/fixture/periodic_test.metrics.json').read_text(),
                ),
                result,
            )


class EpochTrainingTests(unittest.TestCase):
    """Verify one-epoch training consumes every loader batch exactly once."""

    def test_epoch_updates_include_the_last_partial_batch(self) -> None:
        """Loader batches control updates and the full epoch's caption coverage."""
        from captioning.data.dataset import CaptionDataset
        from captioning.engine.trainer import train_one_epoch
        torch.set_num_threads(1)
        features = torch.randn(19, 3, 8)
        dataset = [(features[index], torch.tensor([1, 4, 5, 2]), index)
                   for index in range(19)]
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=8, collate_fn=collate_captions,
            sampler=torch.utils.data.RandomSampler(dataset, generator=torch.Generator()),
        )
        model = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 1, 2, 2, 10, 0.0))
        model = fixture_captioner(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        args = SimpleNamespace(seed=42, warmup_steps=0, lr=0.001, batch_size=4,
                               log_interval_seconds=300)
        for epoch in (0, 1):
            with patch.object(model, "forward_train", wraps=model.forward_train) as forward, \
                    patch.object(optimizer, "step", wraps=optimizer.step) as update, \
                    patch("captioning.engine.trainer.log_event"):
                result = train_one_epoch(
                    model,
                    loader,
                    optimizer,
                    CaptionCrossEntropy(),
                    torch.device('cpu'),
                    args,
                    epoch,
                )
            visited = [image_id for call in forward.call_args_list for image_id in call.args[0]["image_ids"]]
            self.assertEqual(sorted(visited), list(range(19)))
            self.assertEqual(update.call_count, 3)
            self.assertEqual(
                [len(call.args[0]['image_ids']) for call in forward.call_args_list],
                [4, 4, 4, 4, 3],
            )
            self.assertEqual(result["step"], (epoch + 1) * 3)


class PredictionLoaderTests(unittest.TestCase):
    """Check batched inference uses the same plain Dataset/DataLoader path."""

    def test_prediction_covers_images_once_and_restores_training_mode(self) -> None:
        """Inference generates in batches and never invokes the training forward."""
        from captioning.engine.inference import predict
        vocabulary = Vocabulary.build(["a small red image"], min_count=1)
        model = TransformerCaptionDecoder(
            DecoderConfig(len(vocabulary.tokens), 8, 16, 1, 2, 2, 10, 0.0)
        )
        model = fixture_captioner(model)
        backbone = torch.nn.Identity()
        rows = [(torch.randn(3, 8), torch.tensor([1, 3, 2]), image_id)
                for image_id in (9, 2, 6)]
        with patch.object(model, "generate", wraps=model.generate) as generate, \
                patch.object(
                    model,
                    'forward_train',
                    side_effect=AssertionError('training input used'),
                ):
            predictions = predict(model, rows, vocabulary, 2)
        self.assertEqual([row["image_id"] for row in predictions], [2, 6, 9])
        self.assertEqual([call.args[0].shape[0] for call in generate.call_args_list], [2, 1])
        self.assertTrue(model.training)
        self.assertTrue(backbone.training)


class ReferenceIsolationTests(unittest.TestCase):
    """Verify reference captions cannot affect autoregressive inference."""

    def test_changing_reference_tokens_does_not_change_predictions(self) -> None:
        """Even out-of-vocabulary reference IDs must never enter the decoder."""
        from captioning.engine.inference import predict
        torch.set_num_threads(1)
        torch.manual_seed(31)
        vocabulary = Vocabulary.build(["a small red image"], min_count=1)
        model = TransformerCaptionDecoder(
            DecoderConfig(len(vocabulary.tokens), 8, 16, 1, 2, 2, 10, 0.0)
        )
        model = fixture_captioner(model)
        images = [torch.randn(3, 8) for _ in range(3)]
        original = [(image, torch.tensor([1, 3, 2]), index)
                    for index, image in enumerate(images)]
        poisoned = [(image, torch.full((17,), 1000000, dtype=torch.long), index)
                    for index, image in enumerate(images)]
        with patch.object(
            model,
            'forward_train',
            side_effect=AssertionError('teacher forcing used'),
        ):
            first = predict(model, original, vocabulary, 2)
            second = predict(model, poisoned, vocabulary, 2)
        self.assertEqual(first, second)


