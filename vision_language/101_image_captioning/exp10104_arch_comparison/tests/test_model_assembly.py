"""Complete-model composition, arbitrary timm names and checkpoint migration."""

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.losses import CaptionCrossEntropy
from captioning.models import build_model
from captioning.models.blocks.decoder.transformer import DecoderConfig, TransformerCaptionDecoder
from helpers import fixture_captioner


class CompleteModelTests(unittest.TestCase):
    """Check that architecture composition stays inside the image captioning model."""

    def setUp(self) -> None:
        """Use bounded CPU fixtures without pretrained downloads."""
        torch.set_num_threads(1)
        torch.manual_seed(43)
        self.decoder = {"vocabulary_size": 12, "dim": 32, "layers": 1,
                        "heads": 4, "max_length": 10, "dropout": 0.0}
        self.batch = {"images": torch.randn(2, 3, 32, 32),
                      "tokens": torch.tensor([[1, 4, 5, 2], [1, 6, 7, 2]])}

    def test_other_timm_vit_name_builds_a_complete_caption_model(self) -> None:
        """An unpinned ViT-Tiny uses the same complete model without trainer changes."""
        model = build_model("transformer_captioner", {
            "backbone_name": "vit_tiny_patch16_224", "pretrained": False,
            "image_size": 32, "train_backbone": False, "decoder": self.decoder,
        })
        self.assertEqual(model.backbone.feature_dim, 192)
        self.assertEqual(model.decoder.config.visual_dim, 192)
        outputs = model.forward_train(self.batch)
        self.assertEqual(outputs["logits"].shape, (2, 3, 12))
        CaptionCrossEntropy()(outputs, {}).backward()
        self.assertIsNotNone(model.decoder.head.weight.grad)
        self.assertTrue(all(parameter.grad is None for parameter in model.backbone.parameters()))
        self.assertEqual(len(model.optimizer_groups(0.001, 0.0001)), 1)
        model.eval()
        self.assertEqual(model.generate(self.batch["images"]).shape[0], 2)
        torch.testing.assert_close(model(self.batch["images"], self.batch["tokens"][:, :-1]),
                                   model.forward_train(self.batch)["logits"])

    def test_timm_cnn_features_use_the_same_decoder_interface(self) -> None:
        """A standard ResNet name produces spatial tokens and receives gradients."""
        model = build_model("transformer_captioner", {
            "backbone_name": "resnet18", "pretrained": False,
            "image_size": 32, "train_backbone": True, "decoder": self.decoder,
        })
        self.assertEqual(model.backbone.feature_dim, 512)
        outputs = model.forward_train(self.batch)
        self.assertEqual(outputs["logits"].shape, (2, 3, 12))
        CaptionCrossEntropy()(outputs, {}).backward()
        self.assertGreater(float(model.backbone.encoder.conv1.weight.grad.abs().sum()), 0)
        self.assertEqual(len(model.optimizer_groups(0.001, 0.0001)), 2)

    def test_legacy_encoder_decoder_weights_migrate_losslessly(self) -> None:
        """Old split weight dictionaries reproduce the complete model's outputs."""
        decoder = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 1, 2, 2, 10, 0.0))
        original = fixture_captioner(decoder, train_backbone=True)
        legacy = {"model": copy.deepcopy(original.decoder.state_dict()),
                  "encoder": copy.deepcopy(original.backbone.state_dict())}
        restored = fixture_captioner(copy.deepcopy(decoder), train_backbone=True)
        with torch.no_grad():
            for parameter in restored.parameters():
                parameter.add_(1)
        restored.load_weights(legacy)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
        original.eval()
        restored.eval()
        images = torch.randn(2, 3, 8)
        torch.testing.assert_close(
            original.generate(images),
            restored.generate(images),
            rtol=0,
            atol=0,
        )

    def test_only_reconstructible_frozen_weights_are_omitted(self) -> None:
        """Frozen pretrained weights are shared, while random frozen weights are retained."""
        decoder = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 1, 2, 2, 10, 0.0))
        model = fixture_captioner(decoder)
        self.assertTrue(any(key.startswith("backbone.") for key in model.checkpoint_state()))
        model.backbone_source = {"model": "fixture"}
        state = model.checkpoint_state()
        self.assertTrue(all(key.startswith("decoder.") for key in state))
        model.load_weights({"model": state, "format_version": 2})



class TrainerAssemblyIntegrationTests(unittest.TestCase):
    """Exercise epoch training with a complete model and isolated CPU data."""

    def test_train_saves_the_complete_model_and_evaluates_both_splits(self) -> None:
        """The common trainer needs no backbone wiring or architecture-specific calls."""
        import tempfile
        from PIL import Image
        from torchvision.transforms import ToTensor
        from captioning.engine.trainer import train
        from captioning.engine.checkpoint import read_checkpoint
        from captioning.data.tokenizer import Vocabulary
        torch.set_num_threads(1)
        captions = ["a red image", "a blue image", "a small image"]
        vocabulary = Vocabulary.build(captions, min_count=1)
        decoder = TransformerCaptionDecoder(
            DecoderConfig(len(vocabulary.tokens), 8, 16, 1, 2, 2, 10, 0.0)
        )
        model = fixture_captioner(decoder)
        model.transform = lambda image: ToTensor()(image)[:, 0, :]
        definition = {"training_protocol": {"max_epochs": 1, "effective_batch_size": 2,
                                           "early_stopping": {"patience_epochs": 20, "min_delta_raw": 0.005}},
                      "image_ids": {"train": [1, 2, 3], "val": [4], "test": [5]}}
        score = {"scores": {"CIDEr_D": 0.5}, "coverage": {"evaluated_images": 1}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations = root / "annotations"
            annotations.mkdir()
            for image_id in range(1, 6):
                Image.new("RGB", (8, 8)).save(root / f"{image_id}.png")
            for split, ids in definition["image_ids"].items():
                payload = {"images": [{"id": i, "file_name": f"{i}.png"} for i in ids],
                           "annotations": [{
                               'id': i,
                               'image_id': i,
                               'caption': captions[(i - 1) % 3],
                           }
                                           for i in ids]}
                (annotations / f"captions_{split}.json").write_text(json.dumps(payload))
            args = SimpleNamespace(
                experiment=root / "experiment", name="fixture", split_set="unit_fixture",
                epochs=1, batch_size=2, resume=None, device="cpu", max_vram_gib=15,
                reserve_free_gib=2, cpu_threads=1, seed=42, image_workers=0,
                vocab_size=20, min_count=1, max_length=10, test_every_epochs=1,
                model="A", loss="cross_entropy", loss_options={}, lr=0.001,
                backbone_lr=0.0001, warmup_steps=0, log_interval_seconds=300,
                eval_metrics=["bleu", "rouge", "cider"],
            )
            with patch("captioning.engine.trainer.DATASET", annotations), \
                    patch("captioning.engine.trainer.load_split_set", return_value=definition), \
                    patch(
                        'captioning.engine.trainer.provenance',
                        return_value={'name': 'unit_fixture'},
                    ), \
                    patch(
                        'captioning.engine.trainer.build_training_model',
                        return_value=(model, model.configuration),
                    ), \
                    patch(
                        'captioning.engine.trainer.evaluate_training_split',
                        return_value=score,
                    ) as evaluate, \
                    patch("captioning.engine.trainer.training_converged", return_value=True), \
                    patch("captioning.engine.trainer.log_event"):
                summary = train(args)
            self.assertEqual(summary["completed_epochs"], 1)
            self.assertEqual(summary["completed_steps"], 2)
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(evaluate.call_args_list[-1].kwargs["split"], "test")
            best = read_checkpoint(root / "experiment/runs/fixture/best.pt")
            self.assertEqual(best["format_version"], 2)
            self.assertIn("model_config", best["metadata"])
            self.assertTrue(any(key.startswith("decoder.") for key in best["model"]))
            self.assertTrue(any(key.startswith("backbone.") for key in best["model"]))
