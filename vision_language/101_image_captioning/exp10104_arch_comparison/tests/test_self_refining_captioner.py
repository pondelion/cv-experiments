"""Small CPU tests for multi-level caption refinement and train-only draft data."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.dataset import CaptionDataset, collate_captions, load_refinement_pairs
from captioning.data.splits import provenance
from captioning.data.tokenizer import Vocabulary
from captioning.losses import CaptionCrossEntropy
from captioning.models.self_refining_captioner import SelfRefiningCaptioner
from captioning.models.visual_prefix_captioner import VisualPrefixCaptioner
from captioning.models.blocks.backbone.timm_backbone import TimmBackbone
from captioning.models.blocks.encoder.ser_connector import SeRConnector
from helpers import FeatureBackbone


class MultiLevelBackbone(FeatureBackbone):
    """Expose aligned test features from a small differentiable backbone."""

    def forward_multilevel(self, images, layers):
        """Return final features and distinct intermediate features.

        Args:
            images: Test visual features B,N,C.
            layers: Requested layer indices.

        Returns:
            Final tokens and aligned scaled intermediates.
        """
        final = self(images)
        return final, [final * (index + 1) for index in layers]


class RefinementModelTests(unittest.TestCase):
    """Check the real C model around tiny random OPT blocks, without downloads."""

    def setUp(self) -> None:
        """Prepare tiny shared-LM settings and separate target/draft captions."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.lm = {"model_type": "opt", "vocab_size": 24, "hidden_size": 16,
                   "word_embed_proj_dim": 16, "ffn_dim": 32, "num_hidden_layers": 1,
                   "num_attention_heads": 2, "max_position_embeddings": 64,
                   "dropout": 0.0, "attention_dropout": 0.0,
                   "pad_token_id": 1, "bos_token_id": 2, "eos_token_id": 2}
        self.base_config = {"vocabulary_size": 24,
                            "token_ids": {"pad_token_id": 1, "bos_token_id": 2, "eos_token_id": 2},
                            "backbone_name": "fixture", "pretrained": False,
                            "pretrained_lm": False, "lm_config": self.lm,
                            "train_backbone": False, "train_lm": False, "max_length": 8}
        self.batch = collate_captions([
            (torch.randn(4, 8), torch.tensor([2, 3, 2]), 1, torch.tensor([2, 8, 9, 2])),
            (torch.randn(4, 8), torch.tensor([2, 4, 5, 2]), 2, torch.tensor([2, 7, 2])),
        ], pad_token_id=1)

    def model(self):
        """Build the complete refinement model with injected test features.

        Returns:
            A small CPU C model.
        """
        return SelfRefiningCaptioner(**self.base_config, backbone=MultiLevelBackbone(),
                    feature_layers=[0, 1, 2], connector_dim=16, connector_heads=2,
                    connector_layers=1, connector_dropout=0.0, max_visual_tokens=8)

    def baseline(self):
        """Build the compatible first-pass B model.

        Returns:
            A small CPU B model with the same native vocabulary.
        """
        return VisualPrefixCaptioner(**self.base_config, backbone=MultiLevelBackbone())

    def test_caption_only_loss_matches_native_lm_masking(self) -> None:
        """Image, draft and BOS positions must not become loss targets."""
        model = self.model().eval()
        outputs = model.forward_train(self.batch)
        criterion = CaptionCrossEntropy(ignore_index=1)
        self.assertEqual(tuple(outputs["logits"].shape), (2, 3, 24))
        self.assertEqual(criterion.normalizer(self.batch), 5)
        _, levels = model.backbone.forward_multilevel(self.batch["images"], [0, 1, 2])
        prefix = model._refinement_prefix(levels, self.batch["initial_tokens"])
        context, mask = model._prefix_context(prefix, self.batch["initial_tokens"])
        tokens = self.batch["tokens"]
        labels = torch.cat((torch.full(context.shape[:2], -100), tokens), dim=1)
        labels[:, context.shape[1]] = -100
        labels[labels == 1] = -100
        expected = model.language_model(
            inputs_embeds=torch.cat((context, model.language_model.get_input_embeddings()(tokens)), dim=1),
            attention_mask=torch.cat((mask, tokens.ne(1)), dim=1), labels=labels,
            use_cache=False,
        ).loss
        torch.testing.assert_close(criterion(outputs, self.batch), expected)
        with self.assertRaises(ValueError):
            model.forward_train({k: v for k, v in self.batch.items() if k != "initial_tokens"})

    def test_connector_gradients_and_optimizer_groups(self) -> None:
        """Only the connector learns when the shared LM and image encoder are frozen."""
        model = self.model().train()
        groups = model.optimizer_groups(3e-4, 1e-5)
        parameters = [p for group in groups for p in group["params"]]
        self.assertEqual({id(p) for p in parameters},
                         {id(p) for p in model.parameters() if p.requires_grad})
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        loss = CaptionCrossEntropy(ignore_index=1)(model.forward_train(self.batch), self.batch)
        loss.backward()
        self.assertGreater(model.ser_connector.output.weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.language_model.parameters()))
        self.assertTrue(all(p.grad is None for p in model.projector.parameters()))

    def test_generate_uses_one_encoder_pass_and_its_own_draft(self) -> None:
        """Second-pass input comes from first-pass generation, never from references."""
        model = self.model().eval()
        draft = torch.tensor([[2, 8, 2], [2, 9, 2]])
        refined = torch.tensor([[2, 3, 2], [2, 4, 2]])
        with patch.object(model.backbone, "forward_multilevel", wraps=model.backbone.forward_multilevel) as encoder, \
                patch.object(model, "_generate_from_prefix", side_effect=[draft, refined]) as generate:
            result = model.generate(self.batch["images"])
        self.assertEqual(encoder.call_count, 1)
        self.assertEqual(generate.call_count, 2)
        torch.testing.assert_close(generate.call_args_list[1].args[1], draft)
        torch.testing.assert_close(result, refined)
        native = model.generate(self.batch["images"])
        self.assertEqual(native.shape[0], 2)
        self.assertLessEqual(native.shape[1], 8)
        model.train()
        with self.assertRaises(RuntimeError):
            model.generate(self.batch["images"])

    def test_initialize_from_b_and_restore_c_without_losing_base_weights(self) -> None:
        """Initialize B components exactly while retaining the new connector initialization."""
        baseline = self.baseline()
        model = self.model()
        connector = copy.deepcopy(model.ser_connector.state_dict())
        checkpoint = {"metadata": {"candidate": "B", "model_config": baseline.configuration},
                      "model": baseline.checkpoint_state()}
        model.initialize_from_checkpoint(checkpoint)
        for key, value in baseline.state_dict().items():
            torch.testing.assert_close(model.state_dict()[key], value)
        for key, value in connector.items():
            torch.testing.assert_close(model.ser_connector.state_dict()[key], value)
        weights = copy.deepcopy(model.checkpoint_state())
        self.assertTrue(any(k.startswith("language_model.") for k in weights))
        restored = self.model().eval()
        restored.load_weights({"model": weights, "metadata": {"model_config": model.configuration}})
        torch.testing.assert_close(model.eval().forward_train(self.batch)["logits"],
                                   restored.forward_train(self.batch)["logits"])
        broken = copy.deepcopy(checkpoint)
        broken["model"].pop(next(k for k in broken["model"] if k.startswith("projector.")))
        with self.assertRaises(ValueError):
            model.initialize_from_checkpoint(broken)

    def test_common_training_epoch_and_checkpoint_resume(self) -> None:
        """Use the existing trainer and restore optimizer state for refinement batches."""
        from functools import partial
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state

        model = self.model()
        rows = [(self.batch["images"][i], torch.tensor(tokens), image_id,
                 self.batch["initial_tokens"][i]) for i, (tokens, image_id) in
                enumerate(zip(self.batch["token_ids"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2,
                          collate_fn=partial(collate_captions, pad_token_id=1))
        criterion = CaptionCrossEntropy(ignore_index=1)
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=2,
                                  lr=1e-3, log_interval_seconds=300)
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        metadata = {"candidate": "C", "model_config": model.configuration,
                    "loss": {"name": "cross_entropy", "kwargs": {"ignore_index": 1,
                                                                    "label_smoothing": 0.0}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, result["step"], 0.5, criterion=criterion)
            restored = self.model()
            restored_optimizer = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, _ = restore_training_state(read_checkpoint(path), restored, restored_optimizer,
                                             metadata, criterion=CaptionCrossEntropy(ignore_index=1))
        self.assertEqual(step, 1)
        torch.testing.assert_close(model.eval().forward_train(self.batch)["logits"],
                                   restored.eval().forward_train(self.batch)["logits"])


class ConnectorTests(unittest.TestCase):
    """Test masked multimodal fusion and the native timm intermediate API."""

    def test_draft_padding_is_ignored_but_real_text_and_visual_layers_matter(self) -> None:
        """Padded draft embeddings cannot alter the refined visual prefix."""
        torch.set_num_threads(1)
        torch.manual_seed(3)
        connector = SeRConnector(8, 16, 3, dim=16, heads=2, layers=1,
                                 max_visual_tokens=8, max_text_tokens=8, dropout=0).eval()
        features = [torch.randn(2, 4, 8) for _ in range(3)]
        draft = torch.randn(2, 3, 16)
        mask = torch.tensor([[True, True, False], [True, True, False]])
        result = connector(features, draft, mask)
        padded = draft.clone(); padded[:, 2] += 10000
        torch.testing.assert_close(result, connector(features, padded, mask))
        changed = draft.clone(); changed[:, 0] += torch.randn(2, 16) * 5
        self.assertFalse(torch.allclose(result, connector(features, changed, mask)))
        changed_features = [features[0] + 2, *features[1:]]
        self.assertFalse(torch.allclose(result, connector(changed_features, draft, mask)))

    def test_timm_multilevel_preserves_final_backbone_output(self) -> None:
        """One intermediate-enabled pass returns the same final ViT features as B."""
        torch.set_num_threads(1)
        backbone = TimmBackbone("vit_tiny_patch16_224", image_size=32,
                                train_backbone=False, pretrained=False).eval()
        images = torch.randn(2, 3, 32, 32)
        final, levels = backbone.forward_multilevel(images, [5, 8, 11])
        torch.testing.assert_close(final, backbone(images))
        self.assertEqual([tuple(x.shape) for x in levels], [(2, 4, 192)] * 3)
        self.assertFalse(final.requires_grad)
        with self.assertRaises(ValueError):
            backbone.forward_multilevel(images, [12])


class RefinementDataTests(unittest.TestCase):
    """Validate exact annotation coverage and isolate training drafts from evaluation."""

    def setUp(self) -> None:
        """Prepare a minimal split identity with separate train and evaluation IDs."""
        self.definition = {"name": "fixture", "manifest_sha256": "fixture",
                           "splits": {"train": {"image_ids_sha256": "train"},
                                      "val": {"image_ids_sha256": "val"},
                                      "test": {"image_ids_sha256": "test"}},
                           "image_ids": {"train": [1], "val": [2], "test": [3]}}
        self.document = {"schema_version": 1, "split_set": provenance(self.definition),
                         "source": {"method": "fixture perturbation, not a teacher"},
                         "pairs": [{"annotation_id": 10, "image_id": 1, "initial_caption": "a dog"},
                                   {"annotation_id": 11, "image_id": 1, "initial_caption": "a bird"}]}

    def test_generated_drafts_cover_only_train_and_never_copy_targets(self) -> None:
        """Map image-only B predictions to annotations and reject leakage/missing drafts."""
        from captioning.data.dataset import build_refinement_pairs

        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "captions_train.json"
            reference.write_text(json.dumps({"annotations": [
                {"id": 10, "image_id": 1, "caption": "SECRET TARGET"},
                {"id": 11, "image_id": 1, "caption": "ANOTHER TARGET"},
                {"id": 12, "image_id": 2, "caption": "EVALUATION TARGET"}]}))
            draft = {"image_id": 1, "caption": "B generated draft"}
            result = build_refinement_pairs(reference, [draft], self.definition,
                                            {"method": "B image-only generation"})
            self.assertEqual([row["annotation_id"] for row in result["pairs"]], [10, 11])
            self.assertTrue(all(row["initial_caption"] == draft["caption"]
                                for row in result["pairs"]))
            for predictions in ([], [draft, draft], [{"image_id": 2, "caption": "leak"}],
                                [{"image_id": 1, "caption": ""}]):
                with self.assertRaises(ValueError):
                    build_refinement_pairs(reference, predictions, self.definition,
                                           {"method": "fixture"})

    def test_preparation_dispatches_train_prediction_and_validates_pairs(self) -> None:
        """Prepare annotation-aligned pairs through the real orchestration without inference."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from captioning.engine.inference import prepare_refinement_pairs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "captions_train.json"
            reference.write_text(json.dumps({"annotations": [
                {"id": 10, "image_id": 1, "caption": "unseen target"}]}))
            definition = copy.deepcopy(self.definition)
            definition["splits"]["train"]["reference"] = str(reference)
            options = SimpleNamespace(checkpoint=root / "best.pt", output=root / "pairs.json",
                                      split_set="fixture")

            def generate(args):
                """Write image-only fixture predictions and their provenance.

                Args:
                    args: Normalized prediction options from preparation.
                """
                self.assertEqual((args.command, args.split), ("predict", "train"))
                args.output.write_text(json.dumps([{"image_id": 1, "caption": "B draft"}]))
                args.output.with_suffix(".provenance.json").write_text(
                    json.dumps({"checkpoint_sha256": "fixture"}),
                )

            checkpoint = {"metadata": {"candidate": "B", "model_config": {"pretrained_lm": False}}}
            with patch("captioning.engine.inference.read_checkpoint", return_value=checkpoint), \
                    patch("captioning.engine.inference.load_split_set", return_value=definition), \
                    patch("captioning.engine.inference.run_prediction", side_effect=generate), \
                    patch("captioning.engine.inference.log_event"):
                prepare_refinement_pairs(options)
            result = json.loads(options.output.read_text())
            self.assertEqual(result["pairs"][0]["initial_caption"], "B draft")
            self.assertEqual(result["source"]["generation"]["checkpoint_sha256"], "fixture")

    def test_annotation_aligned_drafts_and_target_only_normalizer(self) -> None:
        """Each target annotation receives its own independently supplied draft."""
        vocabulary = Vocabulary.build(["a cat", "a dog", "a bird"], min_count=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "annotations").mkdir()
            reference = root / "annotations/captions_train.json"
            reference.write_text(json.dumps({"annotations": [
                {"id": 10, "image_id": 1, "caption": "a cat"},
                {"id": 11, "image_id": 1, "caption": "a cat"}]}))
            Image.new("RGB", (4, 4)).save(root / "image.png")
            path = root / "drafts.json"; path.write_text(json.dumps(self.document))
            pairs, source = load_refinement_pairs(path, self.definition)
            dataset = CaptionDataset(reference, {1: "image.png"}, {1: ["a cat", "a cat"]},
                          lambda image: torch.zeros(3, 4, 4), vocabulary, initial_captions=pairs)
            batch = collate_captions([dataset[0], dataset[1]])
            self.assertFalse(torch.equal(batch["initial_tokens"][0], batch["initial_tokens"][1]))
            self.assertTrue(torch.equal(batch["tokens"][0], batch["tokens"][1]))
            self.assertEqual(CaptionCrossEntropy().normalizer(batch), 6)
            self.assertEqual(source["pairs"], 2)
            with self.assertRaises(ValueError):
                CaptionDataset(reference, {1: "image.png"}, {1: ["a cat"]}, None, vocabulary,
                               first_only=True, initial_captions=pairs)
            with self.assertRaises(ValueError):
                CaptionDataset(reference, {1: "image.png"}, {1: ["a cat"]}, None, vocabulary,
                               initial_captions={10: pairs[10]})

    def test_invalid_sources_and_nontrain_images_are_rejected(self) -> None:
        """Reject evaluation images, duplicate IDs and mismatched split identities."""
        bad_documents = []
        for image_id in (2, 3):
            bad = copy.deepcopy(self.document); bad["pairs"][0]["image_id"] = image_id
            bad_documents.append(bad)
        bad = copy.deepcopy(self.document); bad["pairs"].append(bad["pairs"][0]); bad_documents.append(bad)
        bad = copy.deepcopy(self.document); bad["split_set"]["manifest_sha256"] = "other"; bad_documents.append(bad)
        bad = copy.deepcopy(self.document); bad["source"] = {}; bad_documents.append(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drafts.json"
            for document in bad_documents:
                with self.subTest(document=document):
                    path.write_text(json.dumps(document))
                    with self.assertRaises(ValueError):
                        load_refinement_pairs(path, self.definition)

    def test_missing_refinement_inputs_fail_before_device_or_model_creation(self) -> None:
        """C must not download or allocate a model before its stage-two inputs exist."""
        from captioning.engine.trainer import train

        options = SimpleNamespace(experiment=Path("fixture"), split_set="fixture", model="C",
                                  resume=None, refinement_pairs=None, init_checkpoint=None)
        with patch("captioning.engine.trainer.load_split_set", return_value=self.definition), \
                patch("captioning.engine.trainer.configure_device") as device:
            with self.assertRaisesRegex(ValueError, "refinement-pairs"):
                train(options)
            options.refinement_pairs = Path("not_loaded_without_init.json")
            with self.assertRaisesRegex(ValueError, "init-checkpoint"):
                train(options)
        device.assert_not_called()


class RefinementTrainerIntegrationTests(unittest.TestCase):
    """Run the real common trainer from B initialization and a tiny draft-pair file."""

    def test_stage_two_initialization_data_loss_and_checkpoint(self) -> None:
        """Train-only drafts and B weights reach the shared trainer without special loops."""
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from torchvision.transforms import ToTensor
        from captioning.data.tokenizer import PretrainedTokenizer
        from captioning.engine.trainer import train
        from captioning.engine.checkpoint import read_checkpoint

        torch.set_num_threads(1)
        backend = Tokenizer(models.WordLevel({"<unk>": 0, "<pad>": 1, "</s>": 2,
                                              "a": 3, "cat": 4, "dog": 5}, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        native = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
                                        pad_token="<pad>", bos_token="</s>", eos_token="</s>")
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=native):
            tokenizer = PretrainedTokenizer("facebook/opt-125m")
        lm = {"model_type": "opt", "vocab_size": 6, "hidden_size": 16,
              "word_embed_proj_dim": 16, "ffn_dim": 32, "num_hidden_layers": 1,
              "num_attention_heads": 2, "max_position_embeddings": 64,
              "dropout": 0.0, "attention_dropout": 0.0,
              "pad_token_id": 1, "bos_token_id": 2, "eos_token_id": 2}
        base = {"vocabulary_size": 6, "token_ids": tokenizer.special_token_ids,
                "backbone_name": "fixture", "pretrained": False, "pretrained_lm": False,
                "lm_config": lm, "train_backbone": False, "train_lm": False, "max_length": 8}
        baseline = VisualPrefixCaptioner(**base, backbone=MultiLevelBackbone())
        model = SelfRefiningCaptioner(**base, backbone=MultiLevelBackbone(),
                    feature_layers=[0, 1, 2], connector_dim=16, connector_heads=2,
                    connector_layers=1, connector_dropout=0.0, max_visual_tokens=8)
        model.transform = lambda image: ToTensor()(image)[:, 0, :]
        definition = {"name": "fixture", "manifest_sha256": "fixture",
                      "splits": {split: {"image_ids_sha256": split} for split in ("train", "val", "test")},
                      "image_ids": {"train": [1, 2], "val": [3], "test": [4]},
                      "training_protocol": {"max_epochs": 1, "effective_batch_size": 2,
                                            "early_stopping": {"patience_epochs": 20, "min_delta_raw": 0.005}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); annotations = root / "annotations"; annotations.mkdir()
            for image_id in range(1, 5):
                Image.new("RGB", (8, 8)).save(root / f"{image_id}.png")
            for split, ids in definition["image_ids"].items():
                payload = {"images": [{"id": i, "file_name": f"{i}.png"} for i in ids],
                           "annotations": [{"id": i * 10, "image_id": i, "caption": "a cat"} for i in ids]}
                (annotations / f"captions_{split}.json").write_text(json.dumps(payload))
            source_path = root / "base.pt"
            torch.save({"metadata": {"candidate": "B", "model_config": baseline.configuration,
                                      "split_set": provenance(definition), "tokenizer": tokenizer.configuration,
                                      "vocabulary": tokenizer.tokens},
                        "model": baseline.checkpoint_state(), "step": 1}, source_path)
            pair_path = root / "pairs.json"
            pair_path.write_text(json.dumps({"schema_version": 1, "split_set": provenance(definition),
                "source": {"method": "test fixture"}, "pairs": [
                    {"annotation_id": i * 10, "image_id": i, "initial_caption": "a dog"} for i in (1, 2)]}))
            args = SimpleNamespace(experiment=root / "experiment", name="fixture", model="C",
                split_set="fixture", refinement_pairs=pair_path, init_checkpoint=source_path,
                resume=None, epochs=1, batch_size=2, device="cpu", max_vram_gib=4,
                reserve_free_gib=2, cpu_threads=1, seed=42, image_workers=0,
                tokenizer="hf", tokenizer_name="facebook/opt-125m", max_length=8,
                test_every_epochs=1, loss="cross_entropy", loss_options={}, lr=1e-3,
                backbone_lr=1e-5, warmup_steps=0, log_interval_seconds=300,
                eval_metrics=["bleu", "rouge", "cider"])
            score = {"scores": {"CIDEr_D": 0.5}, "coverage": {"evaluated_images": 1}}
            with patch("captioning.engine.trainer.DATASET", annotations), \
                    patch("captioning.engine.trainer.load_split_set", return_value=definition), \
                    patch("captioning.engine.trainer.PretrainedTokenizer", return_value=tokenizer), \
                    patch("captioning.engine.trainer.build_training_model", return_value=(model, model.configuration)), \
                    patch("captioning.engine.trainer.evaluate_training_split", return_value=score) as evaluate, \
                    patch("captioning.engine.trainer.log_event"):
                summary = train(args)
            self.assertEqual(summary["completed_steps"], 1)
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(summary["metadata"]["refinement_data"]["pairs"], 2)
            self.assertEqual(summary["metadata"]["initialization_checkpoint"]["candidate"], "B")
            state = read_checkpoint(root / "experiment/runs/fixture/best.pt")
            self.assertTrue(any(name.startswith("ser_connector.") for name in state["model"]))
            self.assertTrue(any(name.startswith("language_model.") for name in state["model"]))
