"""CPU-only tests for learned query captioning with an untrained tiny native OPT."""

import copy
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.models import build_model, build_training_model, MODEL_BUILDERS
from captioning.models.blocks.encoder.query_connector import QueryConnector
from captioning.models.query_captioner import QueryCaptioner
from captioning.data.dataset import collate_captions
from captioning.losses import CaptionCrossEntropy
from helpers import FeatureBackbone
import test_visual_prefix_captioner as prefix_fixtures


class QueryConnectorTests(unittest.TestCase):
    """Verify learned-query compression independently of language model pretraining."""

    def setUp(self):
        """Construct small random query blocks with no model assets."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.connector = QueryConnector(8, 16, num_queries=3, dim=16, heads=2, layers=2, dropout=0)

    def test_fixed_query_count_variable_image_patches_and_image_conditioning(self):
        """Use every image token while emitting the configured fixed prefix length."""
        block = self.connector.eval()
        for count in (2, 7, 15):
            features = torch.randn(2, count, 8)
            output = block(features)
            self.assertEqual(tuple(output.shape), (2, 3, 16))
            changed = features.clone()
            changed[:, -1] += torch.randn(2, 8) * 5
            self.assertFalse(torch.allclose(output, block(changed)))
        self.assertFalse(torch.equal(block.transformer.layers[0].linear1.weight,
                                     block.transformer.layers[1].linear1.weight))

    def test_query_and_image_gradients_pass_through_bidirectional_attention(self):
        """Train the queries, visual projection and all transformer blocks end to end."""
        features = torch.randn(2, 5, 8, requires_grad=True)
        self.connector(features).square().mean().backward()
        self.assertGreater(features.grad.abs().sum().item(), 0)
        for parameter in self.connector.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(self.connector.queries.grad.abs().sum().item(), 0)

    def test_invalid_dimensions_and_input_shapes(self):
        """Reject empty images, incompatible feature widths and invalid connector settings."""
        for kwargs in ({"num_queries": 0}, {"dim": 7, "heads": 2}, {"layers": 0}, {"dropout": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                QueryConnector(8, 16, **kwargs)
        for features in (torch.empty(2, 0, 8), torch.randn(2, 3, 9), torch.randn(2, 8)):
            with self.assertRaises(ValueError):
                self.connector(features)


class QueryCaptionerTests(unittest.TestCase):
    """Exercise E through the existing prefix LM, loss, trainer and checkpoint interfaces."""

    def setUp(self):
        """Reuse B's token conventions and tiny random native OPT configuration."""
        fixture = prefix_fixtures.VisualPrefixTests()
        fixture.setUp()
        self.batch = fixture.batch
        self.settings = {"vocabulary_size": 24, "token_ids": fixture.ids,
                         "backbone_name": "fixture", "pretrained": False,
                         "train_backbone": False, "train_lm": False, "pretrained_lm": False,
                         "lm_config": fixture.config, "max_length": 8,
                         "num_queries": 3, "query_dim": 16, "query_heads": 2,
                         "query_layers": 2, "query_dropout": 0}

    def model(self, **overrides):
        """Build a complete query captioner with a local visual fixture.

        Args:
            overrides: Complete-model constructor overrides.

        Returns:
            Tiny CPU model without external weights or tokenizers.
        """
        settings = {**self.settings, **overrides}
        return QueryCaptioner(**settings, backbone=FeatureBackbone(trainable=settings["train_backbone"]))

    def test_caption_loss_matches_native_lm_with_visual_prefix_ignored(self):
        """Supervise caption next tokens and EOS while masking queries, BOS and PAD."""
        model = self.model().eval()
        outputs = model.forward_train(self.batch)
        prefix = model.projector(model.backbone(self.batch["images"]))
        tokens = self.batch["tokens"]
        embeddings = torch.cat((prefix, model.language_model.get_input_embeddings()(tokens)), dim=1)
        mask = torch.cat((torch.ones(prefix.shape[:2], dtype=torch.bool), tokens.ne(1)), dim=1)
        labels = torch.cat((torch.full(prefix.shape[:2], -100, dtype=torch.long),
                            tokens.masked_fill(tokens.eq(1), -100)), dim=1)
        labels[:, prefix.shape[1]] = -100
        native = model.language_model(inputs_embeds=embeddings, attention_mask=mask, labels=labels, use_cache=False)
        actual = CaptionCrossEntropy(ignore_index=1)(outputs, self.batch)
        torch.testing.assert_close(actual, native.loss)
        torch.testing.assert_close(outputs["targets"], tokens[:, 1:])
        self.assertEqual(tuple(outputs["logits"].shape), (2, 3, 24))

    def test_update_policies_and_optimizer_cover_all_trainable_parameters_once(self):
        """Frozen LM operations still transmit caption gradients to the learned queries."""
        for train_lm, train_backbone in ((False, False), (True, False), (False, True), (True, True)):
            model = self.model(train_lm=train_lm, train_backbone=train_backbone).train()
            CaptionCrossEntropy(ignore_index=1)(model.forward_train(self.batch), self.batch).backward()
            self.assertGreater(model.projector.queries.grad.abs().sum().item(), 0)
            for name, parameter in model.named_parameters():
                expected = (name.startswith("projector.")
                            or (name.startswith("language_model.") and train_lm)
                            or (name.startswith("backbone.") and train_backbone))
                self.assertEqual(parameter.requires_grad, expected, name)
                self.assertEqual(parameter.grad is not None, expected, name)
            self.assertEqual(model.language_model.training, train_lm)
            grouped = [p for g in model.optimizer_groups(1e-3, 1e-5) for p in g["params"]]
            self.assertEqual({id(p) for p in grouped}, {id(p) for p in model.parameters() if p.requires_grad})
            self.assertEqual(len(grouped), len({id(p) for p in grouped}))

    def test_cached_generation_is_image_only_and_matches_native_uncached(self):
        """Generate from the fixed query prefix and BOS without any caption references."""
        model = self.model().eval()
        prefix = model.projector(model.backbone(self.batch["images"]))
        bos = torch.full((2, 1), 2, dtype=torch.long)
        context = torch.cat((prefix, model.language_model.get_input_embeddings()(bos)), dim=1)
        with torch.no_grad():
            expected = model.language_model.generate(
                inputs_embeds=context, attention_mask=torch.ones(context.shape[:2], dtype=torch.bool),
                max_new_tokens=7, use_cache=False, do_sample=False, **self.settings["token_ids"])
            actual = model.generate(self.batch["images"])
        torch.testing.assert_close(actual[:, 1:], expected)
        self.assertTrue(actual[:, 0].eq(2).all())
        with self.assertRaisesRegex(RuntimeError, "eval"):
            model.train().generate(self.batch["images"])

    def test_checkpoint_retains_query_weights_and_random_frozen_controls(self):
        """Restore complete random controls and reject missing query weights strictly."""
        model = self.model().eval()
        checkpoint = {"model": copy.deepcopy(model.checkpoint_state()),
                      "metadata": {"model_config": copy.deepcopy(model.configuration)}}
        restored = self.model().eval()
        restored.load_weights(checkpoint)
        torch.testing.assert_close(model.forward_train(self.batch)["logits"],
                                   restored.forward_train(self.batch)["logits"])
        self.assertIn("projector.queries", checkpoint["model"])
        self.assertTrue(any(key.startswith("language_model.") for key in checkpoint["model"]))
        del checkpoint["model"]["projector.queries"]
        with self.assertRaises(RuntimeError):
            restored.load_weights(checkpoint)

    def test_shared_training_epoch_and_optimizer_checkpoint_restore(self):
        """Use the common DataLoader loop with query captioning and native token padding."""
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state

        model = self.model()
        rows = [(self.batch["images"][i], torch.tensor(tokens), image_id)
                for i, (tokens, image_id) in enumerate(zip(self.batch["token_ids"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2,
                    collate_fn=partial(collate_captions, pad_token_id=1))
        criterion = CaptionCrossEntropy(ignore_index=1)
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=1, lr=1e-3, log_interval_seconds=300)
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        metadata = {"candidate": "E", "model_config": model.configuration,
                    "loss": {"name": "cross_entropy", "kwargs": {"ignore_index": 1, "label_smoothing": 0.0}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, result["step"], .5, criterion=criterion)
            restored = self.model()
            opt = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, _ = restore_training_state(read_checkpoint(path), restored, opt, metadata,
                                             criterion=CaptionCrossEntropy(ignore_index=1))
        self.assertEqual(step, 1)
        torch.testing.assert_close(model.eval().forward_train(self.batch)["logits"],
                                   restored.eval().forward_train(self.batch)["logits"])

    def test_cli_factory_metadata_and_context_limits(self):
        """Resolve E through the shared CLI and serialize only relevant connector settings."""
        from captioning.cli import main

        with patch.object(sys, "argv", ["run.py", "train", "--model", "E", "--name", "fixture"]), \
                patch("captioning.cli.train") as train:
            main(Path("fixture"))
            options = train.call_args.args[0]
        self.assertEqual(options.lm_name, "facebook/opt-125m")
        self.assertEqual(options.num_queries, 32)
        self.assertEqual(options.tokenizer, "hf")
        options.token_ids = self.settings["token_ids"]
        options.model_options = {**self.settings, "backbone": FeatureBackbone()}
        model, config = build_training_model("E", options, 24)
        self.assertNotIn("projector_depth", config)
        self.assertNotIn("projector_factory", config)
        rebuilt = build_model("E", {**config, "backbone": FeatureBackbone()})
        self.assertEqual(rebuilt.configuration, config)
        metadata = model.experiment_metadata(options)
        self.assertIn("query prefix", metadata["condition"]["description"])
        self.assertFalse(metadata["query_connector"]["pretrained_qformer"])
        self.assertIs(MODEL_BUILDERS["E"], QueryCaptioner)
        with self.assertRaisesRegex(ValueError, "context window"):
            self.model(num_queries=60)
        with self.assertRaisesRegex(ValueError, "MLP projector"):
            self.model(projector_depth=4)


if __name__ == "__main__":
    unittest.main()
