"""CPU-only tests for the visual-prefix captioner, using an untrained tiny OPT."""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.dataset import collate_captions
from captioning.data.tokenizer import PretrainedTokenizer, tokenizer_from_metadata
from captioning.losses import CaptionCrossEntropy
from captioning.models import MODEL_BUILDERS
from captioning.models.visual_prefix_captioner import VisualPrefixCaptioner
from helpers import FeatureBackbone


class VisualPrefixTests(unittest.TestCase):
    """Check caption alignment, gradients, cached generation and reconstruction."""

    def setUp(self) -> None:
        """Create only small local tensors, with OPT-style shared BOS/EOS IDs."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.config = {"model_type": "opt", "vocab_size": 24, "hidden_size": 16,
                       "word_embed_proj_dim": 16, "ffn_dim": 32,
                       "num_hidden_layers": 1, "num_attention_heads": 2,
                       "max_position_embeddings": 64, "dropout": 0.0,
                       "attention_dropout": 0.0, "pad_token_id": 1,
                       "bos_token_id": 2, "eos_token_id": 2}
        self.ids = {"pad_token_id": 1, "bos_token_id": 2, "eos_token_id": 2}
        self.batch = collate_captions([
            (torch.randn(4, 8), torch.tensor([2, 3, 2]), 1),
            (torch.randn(4, 8), torch.tensor([2, 4, 5, 2]), 2),
        ], pad_token_id=1)

    def model(self, train_lm: bool = True, train_backbone: bool = False):
        """Build the real complete model with tiny random standard OPT blocks.

        Args:
            train_lm: Whether the LM should receive gradients.
            train_backbone: Whether the fixture encoder should receive gradients.

        Returns:
            A complete CPU caption model, without external model assets.
        """
        return VisualPrefixCaptioner(
            vocabulary_size=24, token_ids=self.ids, backbone_name="fixture",
            backbone=FeatureBackbone(trainable=train_backbone), pretrained=False,
            train_backbone=train_backbone, train_lm=train_lm, pretrained_lm=False,
            lm_config=self.config, max_length=8,
        )

    def test_half_precision_pretrained_lm_uses_fp32_training_state(self) -> None:
        """Load an FP16 checkpoint into FP32 weights and AdamW moment buffers."""
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            self.model().language_model.half().save_pretrained(directory)
            model = VisualPrefixCaptioner(
                vocabulary_size=24, token_ids=self.ids, backbone_name="fixture",
                backbone=FeatureBackbone(), pretrained=False, lm_name=directory,
                train_lm=True, pretrained_lm=True, max_length=8,
            )
        self.assertTrue(all(p.dtype == torch.float32 for p in model.language_model.parameters()))
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        loss = CaptionCrossEntropy(ignore_index=1)(model.forward_train(self.batch), self.batch)
        loss.backward()
        optimizer.step()
        for parameter in model.language_model.parameters():
            if parameter.grad is not None:
                self.assertEqual(optimizer.state[parameter]["exp_avg"].dtype, torch.float32)
                self.assertEqual(optimizer.state[parameter]["exp_avg_sq"].dtype, torch.float32)
                self.assertTrue(torch.isfinite(parameter).all())

    def test_caption_loss_matches_native_opt_with_ignored_prefix(self) -> None:
        """Exclude image positions and BOS while supervising every caption token/EOS."""
        model = self.model().eval()
        outputs = model.forward_train(self.batch)
        self.assertEqual(tuple(outputs["logits"].shape), (2, 3, 24))
        criterion = CaptionCrossEntropy(ignore_index=1)
        self.assertEqual(criterion.normalizer(self.batch), 5)
        loss = criterion(outputs, self.batch)
        prefix = model.projector(model.backbone(self.batch["images"]))
        text = model.language_model.get_input_embeddings()(self.batch["tokens"])
        embeddings = torch.cat((prefix, text), dim=1)
        labels = torch.cat((torch.full((2, 4), -100), self.batch["tokens"]), dim=1)
        labels[:, 4] = -100  # BOS is context, not a target.
        labels[labels == 1] = -100
        attention = torch.cat((torch.ones(2, 4, dtype=torch.bool),
                               self.batch["tokens"].ne(1)), dim=1)
        expected = model.language_model(inputs_embeds=embeddings, attention_mask=attention,
                                        labels=labels, use_cache=False).loss
        torch.testing.assert_close(loss, expected)

    def test_vocabulary_projection_skips_visual_positions(self) -> None:
        """Preserve full-forward caption logits while projecting only caption positions."""
        model = self.model().eval()
        tokens = self.batch["tokens"][:, :-1]
        prefix = model.projector(model.backbone(self.batch["images"]))
        text = model.language_model.get_input_embeddings()(tokens)
        mask = torch.cat((torch.ones(prefix.shape[:2], dtype=torch.bool), tokens.ne(1)), dim=1)
        expected = model.language_model(
            inputs_embeds=torch.cat((prefix, text), dim=1), attention_mask=mask,
            use_cache=False,
        ).logits[:, prefix.shape[1]:]
        projected_lengths = []
        hook = model.language_model.get_output_embeddings().register_forward_pre_hook(
            lambda module, inputs: projected_lengths.append(inputs[0].shape[1]),
        )
        try:
            actual = model.forward_train(self.batch)["logits"]
        finally:
            hook.remove()
        torch.testing.assert_close(actual, expected)
        self.assertEqual(projected_lengths, [tokens.shape[1]])

    def test_frozen_lm_still_backpropagates_to_projector(self) -> None:
        """A frozen LM is differentiable with respect to its visual input prefix."""
        model = self.model(train_lm=False).train()
        self.assertFalse(model.language_model.training)
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        before = model.projector[0].weight.detach().clone()
        loss = CaptionCrossEntropy(ignore_index=1)(model.forward_train(self.batch), self.batch)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.language_model.parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertGreater(model.projector[0].weight.grad.norm().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.projector[0].weight))

    def test_optimizer_groups_cover_each_trainable_parameter_once(self) -> None:
        """Independently select projector, LM and backbone update policies."""
        model = self.model(train_lm=True, train_backbone=True)
        groups = model.optimizer_groups(3e-4, 1e-5)
        parameters = [p for group in groups for p in group["params"]]
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        self.assertEqual({id(p) for p in parameters},
                         {id(p) for p in model.parameters() if p.requires_grad})
        self.assertEqual([g["lr"] for g in groups], [3e-4, 3e-5, 1e-5])
        CaptionCrossEntropy(ignore_index=1)(model.forward_train(self.batch), self.batch).backward()
        self.assertTrue(any(p.grad is not None for p in model.language_model.parameters()))
        self.assertIsNotNone(model.backbone.encoder.weight.grad)

    def test_generation_uses_image_prefix_and_cached_standard_generate(self) -> None:
        """Only image features and BOS enter generation, without reference text."""
        model = self.model().eval()
        with patch.object(model.language_model, "generate", wraps=model.language_model.generate) as generate:
            tokens = model.generate(self.batch["images"])
        self.assertTrue(tokens[:, 0].eq(2).all())
        self.assertLessEqual(tokens.shape[1], 8)
        self.assertEqual(generate.call_args.kwargs["inputs_embeds"].shape, (2, 5, 16))
        self.assertTrue(generate.call_args.kwargs["use_cache"])
        self.assertNotIn("input_ids", generate.call_args.kwargs)
        model.train()
        with self.assertRaises(RuntimeError):
            model.generate(self.batch["images"])

    def test_random_frozen_weights_are_retained_and_restore_exactly(self) -> None:
        """Random frozen blocks cannot be omitted as if they were pretrained assets."""
        model = self.model(train_lm=False).eval()
        state = copy.deepcopy(model.checkpoint_state())
        self.assertTrue(any(key.startswith("language_model.") for key in state))
        self.assertTrue(any(key.startswith("backbone.") for key in state))
        restored = self.model(train_lm=False).eval()
        restored.load_weights({"model": state, "metadata": {"model_config": model.configuration}})
        torch.testing.assert_close(model.forward_train(self.batch)["logits"],
                                   restored.forward_train(self.batch)["logits"])
        self.assertIs(MODEL_BUILDERS["B"], VisualPrefixCaptioner)

    def test_common_epoch_and_checkpoint_resume(self) -> None:
        """Run one tiny CPU batch, then restore model and optimizer exactly."""
        from functools import partial
        import tempfile
        from types import SimpleNamespace
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state

        model = self.model()
        rows = [(self.batch["images"][i], torch.tensor(tokens), image_id)
                for i, (tokens, image_id) in enumerate(zip(self.batch["token_ids"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2,
                    collate_fn=partial(collate_captions, pad_token_id=1))
        criterion = CaptionCrossEntropy(ignore_index=1)
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(batch_size=2, seed=42, warmup_steps=0,
                                  lr=1e-3, log_interval_seconds=300)
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion,
                                     torch.device("cpu"), options, 0)
        self.assertEqual(result["step"], 1)
        metadata = {"candidate": "B", "model_config": model.configuration,
                    "loss": {"name": "cross_entropy", "kwargs": {"ignore_index": 1,
                                                                    "label_smoothing": 0.0}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, 1, 0.5, criterion=criterion)
            restored = self.model()
            restored_optimizer = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, score = restore_training_state(read_checkpoint(path), restored,
                                restored_optimizer, metadata, criterion=CaptionCrossEntropy(ignore_index=1))
        self.assertEqual((step, score), (1, 0.5))
        torch.testing.assert_close(model.eval().forward_train(self.batch)["logits"],
                                   restored.eval().forward_train(self.batch)["logits"])


class LanguageTokenizerTests(unittest.TestCase):
    """Test OPT-style special tokens using a local standard tokenizer backend."""

    def test_shared_bos_eos_roundtrip_and_metadata(self) -> None:
        """BOS=EOS must not truncate every decoded caption to an empty string."""
        backend = Tokenizer(models.WordLevel({"<unk>": 0, "<pad>": 1, "</s>": 2,
                                              "a": 3, "cat": 4}, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        native = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
                                        pad_token="<pad>", bos_token="</s>", eos_token="</s>")
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=native):
            tokenizer = PretrainedTokenizer("local-opt-tokenizer")
            self.assertEqual(tokenizer.encode("a cat", 8), [2, 3, 4, 2])
            self.assertEqual(tokenizer.encode("a cat", 2), [2, 2])
            self.assertEqual(tokenizer.decode([2, 3, 4, 2, 4]), "a cat")
            restored = tokenizer_from_metadata({"tokenizer": tokenizer.configuration,
                                                "vocabulary": tokenizer.tokens})
            self.assertEqual(restored.pad_token_id, 1)
            self.assertEqual(restored.encode("a cat", 3), [2, 3, 2])


class PrefixCommandTests(unittest.TestCase):
    """Verify model-specific defaults without starting a training process."""

    def test_b_selects_its_lm_tokenizer_and_preserves_a_defaults(self) -> None:
        """B uses its pretrained LM tokenizer; A still uses the train word vocabulary."""
        from captioning.cli import main

        for model_name, expected in (("A", "word"), ("B", "hf")):
            with self.subTest(model=model_name), \
                    patch("sys.argv", ["run.py", "train", "--model", model_name, "--name", "fixture"]), \
                    patch("captioning.cli.train") as train:
                main(Path("fixture"))
                options = train.call_args.args[0]
                self.assertEqual(options.tokenizer, expected)
                if model_name == "B":
                    self.assertEqual(options.tokenizer_name, options.lm_name)
                    self.assertTrue(options.train_lm)
