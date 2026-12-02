"""CPU tests for CoCa-style causal decoding, multi-positive alignment and shared training."""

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

from captioning.data.dataset import collate_captions
from captioning.losses import build_loss
from captioning.losses.coca import CoCaLoss
from captioning.models import build_training_model, build_model, MODEL_BUILDERS
from captioning.models.coca_captioner import CoCaCaptioner
from helpers import FeatureBackbone


class CoCaTests(unittest.TestCase):
    """Verify small random models without pretrained weights or GPU allocation."""

    def setUp(self):
        """Use three caption pairs, including two positive captions of the same image."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.config = {"decoder": {"vocabulary_size": 20, "dim": 16, "layers": 1,
                                    "heads": 2, "max_length": 8, "dropout": 0},
                       "backbone_name": "fixture", "pretrained": False, "train_backbone": False,
                       "unimodal_layers": 1, "caption_queries": 3, "contrastive_dim": 8}
        images = torch.randn(2, 4, 8)
        self.rows = [(images[0], torch.tensor([1, 4, 5, 2]), 10),
                     (images[0], torch.tensor([1, 6, 2]), 10),
                     (images[1], torch.tensor([1, 7, 8, 9, 2]), 20)]
        self.batch = collate_captions(self.rows)

    def model(self, **overrides):
        """Construct a complete model around a small local visual block.

        Args:
            overrides: Full-model settings for controlled architecture tests.

        Returns:
            CPU CoCa captioner.
        """
        settings = {**self.config, **overrides}
        return CoCaCaptioner(**settings, backbone=FeatureBackbone(trainable=settings["train_backbone"]))

    def test_text_embedding_is_image_independent_and_caption_logits_are_causal(self):
        """Full references and trailing CLS must never reveal future targets to caption logits."""
        model = self.model().eval()
        outputs = model.forward_train(self.batch)
        changed = {**self.batch, "images": torch.randn_like(self.batch["images"])}
        torch.testing.assert_close(outputs["text_embeddings"], model.forward_train(changed)["text_embeddings"])
        changed_tokens = self.batch["tokens"].clone()
        changed_tokens[:, 2] = 11
        changed_output = model.forward_train({**self.batch, "tokens": changed_tokens})
        torch.testing.assert_close(outputs["logits"][:, :2], changed_output["logits"][:, :2])
        self.assertFalse(torch.allclose(outputs["text_embeddings"], changed_output["text_embeddings"]))
        # A full caption pass must agree with prefix-only decoding at every valid position.
        for length in range(1, self.batch["tokens"].shape[1]):
            expected = model(self.batch["images"], self.batch["tokens"][:, :length])[:, -1]
            torch.testing.assert_close(expected, outputs["logits"][:, length - 1])

    def test_trailing_cls_ignores_right_padding_and_embeddings_are_normalized(self):
        """Contrastive text summaries remain invariant to the amount of PAD after EOS."""
        model = self.model().eval()
        tokens = torch.tensor([[1, 4, 2]])
        _, first = model.decoder.encode_text(tokens)
        _, padded = model.decoder.encode_text(F.pad(tokens, (0, 3), value=0))
        torch.testing.assert_close(first, padded)
        outputs = model.forward_train(self.batch)
        for name in ("image_embeddings", "text_embeddings"):
            self.assertEqual(tuple(outputs[name].shape), (3, 8))
            torch.testing.assert_close(outputs[name].norm(dim=-1), torch.ones(3))
        self.assertEqual(tuple(outputs["logits"].shape), (3, 4, 20))

    def test_joint_loss_matches_manual_symmetric_multi_positive_formula(self):
        """Same-image captions receive uniform positive targets in both retrieval directions."""
        outputs = self.model().eval().forward_train(self.batch)
        criterion, config = build_loss("coca")
        caption = F.cross_entropy(outputs["logits"].reshape(-1, 20), outputs["targets"].reshape(-1), ignore_index=0)
        scores = outputs["logit_scale"] * (outputs["image_embeddings"] @ outputs["text_embeddings"].T)
        positives = torch.tensor([[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]])
        targets = positives / positives.sum(dim=-1, keepdim=True)
        contrastive = -((targets * scores.log_softmax(-1)).sum(-1).mean()
                        + (targets * scores.T.log_softmax(-1)).sum(-1).mean()) / 2
        torch.testing.assert_close(criterion(outputs, self.batch), 2 * caption + contrastive)
        self.assertEqual(config["kwargs"]["caption_weight"], 2)
        self.assertTrue(criterion.requires_full_batch)
        self.assertEqual(criterion.normalizer(self.batch), 3)
        permutation = torch.tensor([2, 0, 1])
        permuted = {key: (value[permutation] if value.ndim else value) for key, value in outputs.items()}
        batch = {**self.batch, "image_ids": [20, 10, 10]}
        torch.testing.assert_close(criterion(outputs, self.batch), criterion(permuted, batch))

    def test_unique_images_reduce_to_diagonal_clip_loss(self):
        """Recover conventional symmetric CLIP cross-entropy when every image is distinct."""
        outputs = self.model().eval().forward_train(self.batch)
        criterion = CoCaLoss()
        batch = {**self.batch, "image_ids": [10, 20, 30]}
        caption = criterion.caption(outputs, batch)
        scores = outputs["logit_scale"] * (outputs["image_embeddings"] @ outputs["text_embeddings"].T)
        expected = 2 * caption + (F.cross_entropy(scores, torch.arange(3))
                                  + F.cross_entropy(scores.T, torch.arange(3))) / 2
        torch.testing.assert_close(criterion(outputs, batch), expected)
        with self.assertRaisesRegex(ValueError, "two distinct"):
            criterion(outputs, {**self.batch, "image_ids": [10, 10, 10]})

    def test_loss_gradients_cover_text_image_pooling_and_temperature(self):
        """Both tasks train shared decoding and the alignment heads without trainer-specific logic."""
        model = self.model(train_backbone=True)
        criterion = CoCaLoss()
        criterion(model.forward_train(self.batch), self.batch).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for parameter in (model.decoder.text_cls, model.decoder.logit_scale,
                          model.decoder.text_blocks[0].linear1.weight,
                          model.decoder.image_pool.queries, model.decoder.caption_pool.queries):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        groups = model.optimizer_groups(1e-3, 1e-5)
        params = [p for group in groups for p in group["params"]]
        self.assertEqual({id(p) for p in params}, {id(p) for p in model.parameters() if p.requires_grad})

    def test_caption_only_control_is_exact_cross_entropy_and_allows_accumulation(self):
        """Change only the objective weight while preserving model structure and caption scaling."""
        model = self.model()
        criterion = CoCaLoss(contrastive_weight=0)
        outputs = model.forward_train(self.batch)
        torch.testing.assert_close(criterion(outputs, self.batch), 2 * criterion.caption(outputs, self.batch))
        self.assertFalse(criterion.requires_full_batch)
        self.assertEqual(criterion.normalizer(self.batch), criterion.caption.normalizer(self.batch))
        criterion(outputs, self.batch).backward()
        self.assertIsNone(model.decoder.logit_scale.grad)
        self.assertIsNone(model.decoder.image_head.weight.grad)
        self.assertIsNotNone(model.decoder.blocks[0].self_attention.q.weight.grad)

    def test_generation_is_reference_free_and_pools_images_once(self):
        """Reuse the common greedy decoder loop without recomputing visual pooling per token."""
        model = self.model().eval()
        with patch.object(model.decoder, "encode_image", wraps=model.decoder.encode_image) as pooling:
            actual = model.generate(self.batch["images"])
        self.assertEqual(pooling.call_count, 1)
        self.assertTrue(actual[:, 0].eq(1).all())
        self.assertLessEqual(actual.shape[1], 8)
        tokens = torch.ones(3, 1, dtype=torch.long)
        finished = torch.zeros(3, dtype=torch.bool)
        for _ in range(7):
            scores = model(self.batch["images"], tokens)[:, -1].clone()
            scores[:, [0, 1]] = -torch.inf
            next_token = scores.argmax(-1).masked_fill(finished, 0)
            tokens = torch.cat((tokens, next_token[:, None]), dim=1)
            finished |= next_token.eq(2)
            if finished.all():
                break
        torch.testing.assert_close(actual, tokens)

    def test_shared_trainer_rejects_contrastive_microbatch_splitting_and_restores_checkpoint(self):
        """Keep the complete negative set and restore common optimizer/model/loss state."""
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state

        model = self.model()
        loader = torch.utils.data.DataLoader(self.rows, batch_size=3, collate_fn=collate_captions)
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=1, lr=1e-3, log_interval_seconds=300)
        criterion, loss_config = build_loss("coca")
        with self.assertRaisesRegex(ValueError, "full batch"), \
                patch.object(model, "forward_train") as forward:
            train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        forward.assert_not_called()
        options.batch_size = 3
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        metadata = {"candidate": "F", "model_config": model.configuration, "loss": loss_config}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, result["step"], .5, criterion=criterion)
            restored = self.model()
            opt = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, _ = restore_training_state(read_checkpoint(path), restored, opt, metadata, criterion=CoCaLoss())
        self.assertEqual(step, 1)
        torch.testing.assert_close(model.eval().forward_train(self.batch)["logits"],
                                   restored.eval().forward_train(self.batch)["logits"])
        torch.testing.assert_close(model.decoder.logit_scale, restored.decoder.logit_scale)

    def test_caption_only_microbatch_update_matches_full_batch(self):
        """Token normalization preserves the caption-only control across microbatch sizes."""
        from captioning.engine.trainer import train_one_epoch

        original = self.model()
        models = [copy.deepcopy(original), copy.deepcopy(original)]
        for model, size in zip(models, (1, 3)):
            loader = torch.utils.data.DataLoader(self.rows, batch_size=3, collate_fn=collate_captions)
            optimizer = torch.optim.SGD(model.optimizer_groups(1e-3, 1e-5))
            args = SimpleNamespace(seed=42, warmup_steps=0, batch_size=size,
                                   lr=1e-3, log_interval_seconds=300)
            with patch("captioning.engine.trainer.log_event"):
                train_one_epoch(model, loader, optimizer, CoCaLoss(contrastive_weight=0),
                                torch.device("cpu"), args, 0)
        for left, right in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(left, right)

    def test_cpu_bfloat16_joint_objective_has_finite_gradients(self):
        """Check AMP data flow without allocating GPU memory or loading pretrained models."""
        model = self.model()
        # Use native CPU kernels because this host does not support oneDNN BF16 backward.
        with torch.backends.mkldnn.flags(enabled=False):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = CoCaLoss()(model.forward_train(self.batch), self.batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_shared_cli_factory_and_default_loss(self):
        """Use the existing CLI, complete-model registry and serializable loss configuration."""
        from captioning.cli import main

        with patch.object(sys, "argv", ["run.py", "train", "--model", "F", "--name", "fixture"]), \
                patch("captioning.cli.train") as train:
            main(Path("fixture"))
            options = train.call_args.args[0]
        self.assertEqual(options.loss, "coca")
        self.assertEqual(options.tokenizer, "word")
        options.model_options = {**self.config, "backbone": FeatureBackbone()}
        model, config = build_training_model("F", options, 20)
        restored = build_model("F", {**config, "backbone": FeatureBackbone()})
        self.assertEqual(restored.configuration, config)
        self.assertIs(MODEL_BUILDERS["F"], CoCaCaptioner)
        self.assertEqual(model.experiment_metadata(options)["coca"]["visual_pooling"], "cascade")
        options.layers, options.unimodal_layers = 1, None
        with self.assertRaisesRegex(ValueError, "layer counts"):
            CoCaCaptioner.training_config(options, 20)


if __name__ == "__main__":
    unittest.main()
