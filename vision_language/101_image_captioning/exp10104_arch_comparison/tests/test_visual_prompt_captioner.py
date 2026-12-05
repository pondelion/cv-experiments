"""CPU-only tests for ViPCap-style visual prompts with tiny random CLIP/GPT-2."""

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
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.dataset import collate_captions
from captioning.data.retrieval import CaptionIndex
from captioning.models import build_model, build_training_model, MODEL_BUILDERS
from captioning.models.blocks.encoder.visual_prompt import VisualPrompt
from captioning.models.visual_prompt_captioner import VisualPromptCaptioner
import test_retrieval_captioner as retrieval_fixtures


class VisualPromptTests(unittest.TestCase):
    """Check the equations and controlled sampling independently of pretrained towers."""

    def setUp(self):
        """Create a small fusion block with dropout disabled for numerical comparisons."""
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.block = VisualPrompt(4, 16, samples=12, heads=2, dropout=0, evaluation_seed=31)
        self.visual = torch.randn(2, 4, 16)
        self.text = torch.randn(2, 4)

    def test_reparameterization_uses_predicted_mean_scale_and_learned_offset(self):
        """Verify the actual Gaussian equation with positive, finite standard deviations."""
        block = self.block.eval()
        with torch.no_grad():
            block.mean_offset.fill_(.25)
        mean = block.mean(self.text) + block.alpha * block.mean_offset
        scale = F.softplus(block.scale(self.text)) + 1e-6
        expected = mean[:, None] + scale[:, None] * block.evaluation_noise[None]
        torch.testing.assert_close(block.sample_semantics(self.text), expected)
        self.assertTrue(torch.isfinite(expected).all())
        self.assertTrue((scale > 0).all())
        block.train()
        self.assertFalse(torch.equal(block.sample_semantics(self.text), block.sample_semantics(self.text)))

    def test_scratch_retrieval_projection_excludes_padding(self):
        """Pool only retrieved token embeddings, keeping padding out of text features."""
        from captioning.models.blocks.encoder.visual_prompt import RetrievedTextProjection

        block = RetrievedTextProjection(4, 3)
        embeddings = torch.randn(2, 3, 4, requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        expected = torch.stack((embeddings[0, :2].mean(0), embeddings[1, 0]))
        actual = block(embeddings, mask)
        torch.testing.assert_close(actual, block.projection(expected))
        actual.sum().backward()
        self.assertTrue(embeddings.grad[~mask].eq(0).all())

    def test_patch_matching_selects_cosine_maximum_and_preserves_selected_gradients(self):
        """Select one candidate per patch using direction rather than vector magnitude."""
        visual = torch.tensor([[[1., 0.], [0., 1.]]])
        semantic = torch.tensor([[[100., 1.], [0., 2.], [-1., 0.]]], requires_grad=True)
        matched = VisualPrompt.match_patches(visual, semantic)
        torch.testing.assert_close(matched, semantic[:, :2])
        matched.sum().backward()
        torch.testing.assert_close(semantic.grad, torch.tensor([[[1., 1.], [1., 1.], [0., 0.]]]))

    def test_eval_sampling_is_repeatable_batch_invariant_and_does_not_advance_rng(self):
        """Repeated validation cannot vary merely because evaluation batching or RNG changes."""
        block = self.block.eval()
        state = torch.get_rng_state().clone()
        first = block(self.visual, self.text)
        torch.testing.assert_close(torch.get_rng_state(), state)
        torch.testing.assert_close(first, block(self.visual, self.text))
        for i in range(2):
            torch.testing.assert_close(first[i:i + 1], block(self.visual[i:i + 1], self.text[i:i + 1]))
        self.assertEqual(first.shape, self.visual.shape)
        self.assertFalse(any("evaluation_noise" in name for name in block.state_dict()))
        changed = block(self.visual, self.text + 3)
        self.assertFalse(torch.allclose(first, changed))

    def test_invalid_configurations_fail_explicitly(self):
        """Reject invalid sampling counts, widths and nonfinite distribution offsets."""
        for kwargs in ({"samples": 0}, {"heads": 3}, {"alpha": float("nan")}, {"dropout": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VisualPrompt(4, 16, **kwargs)


class VisualPromptCaptionerTests(unittest.TestCase):
    """Exercise the complete D model through common training and checkpoint interfaces."""

    def setUp(self):
        """Reuse D0's synthetic index, images and native GPT-2 configuration."""
        fixture = retrieval_fixtures.RetrievalCaptionerTests()
        fixture.setUp()
        self.settings, self.payload, self.batch = fixture.settings, fixture.payload, fixture.batch
        self.settings.update(vip_samples=12, vip_heads=2, vip_dropout=0,
                             clip_text_config={"vocab_size": 16, "hidden_size": 16,
                                               "intermediate_size": 32, "projection_dim": 4,
                                               "num_hidden_layers": 1, "num_attention_heads": 2,
                                               "max_position_embeddings": 8,
                                               "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0})
        backend = Tokenizer(models.WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2,
                                              "<unk>": 3, "caption": 4, "0": 5, "1": 6,
                                              "2": 7, "3": 8}, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        backend.post_processor = processors.TemplateProcessing(
            single="<bos> $A <eos>", special_tokens=[("<bos>", 1), ("<eos>", 2)])
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                                bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")

    def model(self, **overrides):
        """Construct a full D model without downloading weights or tokenizer files.

        Args:
            overrides: Complete model configuration overrides.

        Returns:
            Tiny CPU visual-prompt captioner.
        """
        return VisualPromptCaptioner(**{**self.settings, "index": CaptionIndex(self.payload),
                                        "clip_tokenizer": self.tokenizer, **overrides})

    def test_one_retrieval_drives_both_prompts_and_cls_is_unchanged(self):
        """Keep D0 neighbor order/prompt while refining patches using those exact raw captions."""
        model = self.model().eval()
        raw, queries = model.backbone.encode_images(self.batch["images"])
        expected_prompt, expected_mask = model._prompt(queries, self.batch["image_ids"])
        with patch.object(model.index, "search_records", wraps=model.index.search_records) as search, \
                patch.object(model.text_encoder, "forward", wraps=model.text_encoder.forward) as text:
            visual, prompt, mask = model._prepare_context(self.batch["images"], self.batch["image_ids"])
        self.assertEqual(search.call_count, 1)
        records = model.index.search_records(queries, 1, self.batch["image_ids"])
        self.assertEqual(text.call_args.args[0], [" ".join(r["caption"] for r in group) for group in records])
        for image_id, group in zip(self.batch["image_ids"], records):
            self.assertTrue(all(row["image_id"] != image_id for row in group))
        torch.testing.assert_close(prompt, expected_prompt)
        torch.testing.assert_close(mask, expected_mask)
        torch.testing.assert_close(visual[:, :1], raw[:, :1])
        self.assertFalse(torch.allclose(visual[:, 1:], raw[:, 1:]))
        self.assertFalse(model.text_encoder.training)
        self.assertFalse(model.text_encoder.encoder.training)

    def test_scratch_text_path_loads_no_external_text_encoder(self):
        """Train the LM embedding/projection and ViP without constructing a CLIP text tower."""
        with patch("captioning.models.visual_prompt_captioner.CLIPTextEncoder", side_effect=AssertionError):
            model = self.model(text_feature_source="lm_embeddings", train_lm=True).train()
        self.assertIsNone(model.text_encoder)
        outputs = model.forward_train(self.batch)
        loss = F.cross_entropy(outputs["logits"].flatten(0, 1),
                               outputs["targets"].flatten(), ignore_index=0)
        loss.backward()
        projection = model.retrieval_projection.projection.weight
        self.assertGreater(projection.grad.abs().sum().item(), 0)
        self.assertGreater(model.language_model.get_input_embeddings().weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertEqual(model.configuration["text_feature_source"], "lm_embeddings")

    def test_scratch_visual_prompt_preserves_d0_initial_weights(self):
        """Adding ViP must not alter the baseline decoder's seeded initialization."""
        base_options = {key: value for key, value in self.settings.items()
                        if not key.startswith("vip_") and key != "clip_text_config"}
        torch.manual_seed(42)
        baseline = retrieval_fixtures.RetrievalCaptioner(
            **base_options, index=CaptionIndex(self.payload), train_lm=True,
        )
        torch.manual_seed(42)
        model = self.model(text_feature_source="lm_embeddings", train_lm=True)
        actual = model.state_dict()
        for name, weight in baseline.state_dict().items():
            torch.testing.assert_close(weight, actual[name], rtol=0, atol=0)

    def test_legacy_and_scratch_text_checkpoints_keep_their_own_paths(self):
        """Omitted legacy configuration keys retain their old meaning and exact predictions."""
        for source in ("clip", "lm_embeddings"):
            model = self.model(text_feature_source=source).eval()
            config = copy.deepcopy(model.configuration)
            self.assertEqual("text_feature_source" in config, source != "clip")
            state = {"model": copy.deepcopy(model.checkpoint_state()),
                     "metadata": {"model_config": config}}
            with patch("transformers.AutoTokenizer.from_pretrained", return_value=self.tokenizer):
                restored = build_model("D", {**config, "index": CaptionIndex(self.payload)}).eval()
            restored.load_weights(state)
            torch.testing.assert_close(model.forward_train(self.batch)["logits"],
                                       restored.forward_train(self.batch)["logits"])
    def test_caption_loss_updates_vip_and_cross_attention_only(self):
        """Next-token loss reaches Gaussian MLPs and fusion through hard patch selection."""
        model = self.model().train()
        outputs = model.forward_train(self.batch)
        self.assertEqual(tuple(outputs["logits"].shape), (2, 4, 32))
        torch.testing.assert_close(outputs["targets"], self.batch["tokens"][:, 1:])
        loss = F.cross_entropy(outputs["logits"].reshape(-1, 32), outputs["targets"].reshape(-1), ignore_index=0)
        loss.backward()
        for name, parameter in model.named_parameters():
            adapted = (name.startswith("visual_prompt.") or ".crossattention." in name
                       or ".ln_cross_attn." in name)
            self.assertEqual(parameter.requires_grad, adapted, name)
            self.assertEqual(parameter.grad is not None, adapted, name)
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(model.visual_prompt.mean[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.visual_prompt.scale[0].weight.grad.abs().sum().item(), 0)
        self.assertFalse(model.text_encoder.training)
        grouped = [p for g in model.optimizer_groups(1e-3, 1e-5) for p in g["params"]]
        self.assertEqual({id(p) for p in grouped}, {id(p) for p in model.parameters() if p.requires_grad})
        self.assertEqual(len(grouped), len({id(p) for p in grouped}))

    def test_cpu_bfloat16_autocast_forward_and_backward(self):
        """Check mixed-precision fusion and frozen LM gradient flow without using a GPU."""
        model = self.model().train()
        # This host's oneDNN BF16 backward is unavailable; use PyTorch CPU kernels.
        with torch.backends.mkldnn.flags(enabled=False):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                outputs = model.forward_train(self.batch)
                loss = F.cross_entropy(outputs["logits"].reshape(-1, 32),
                                       outputs["targets"].reshape(-1), ignore_index=0)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_cached_generation_matches_uncached_and_is_repeatable(self):
        """Generate without reference text while fixing only evaluation Gaussian draws."""
        model = self.model().eval()
        visual, prompt, mask = model._prepare_context(self.batch["images"], self.batch["image_ids"])
        with torch.no_grad():
            expected = model.language_model.generate(
                input_ids=prompt, attention_mask=mask, encoder_hidden_states=visual,
                max_new_tokens=7, use_cache=False, do_sample=False, **self.settings["token_ids"])
            actual = model.generate_batch(self.batch["images"], self.batch["image_ids"])
            again = model.generate_batch(self.batch["images"], self.batch["image_ids"])
        torch.testing.assert_close(actual, again)
        torch.testing.assert_close(actual[:, 1:], expected[:, prompt.shape[1]:])
        self.assertTrue(actual[:, 0].eq(1).all())
        for i in range(2):
            single = model.generate(self.batch["images"][i:i + 1], self.batch["image_ids"][i:i + 1])
            torch.testing.assert_close(single[0], actual[i, :single.shape[1]])

    def test_native_clip_context_limit_and_frozen_text_tower(self):
        """Joined captions are tokenized once and truncated with native BOS/EOS retained."""
        model = self.model().train()
        with patch.object(model.text_encoder.encoder, "forward", wraps=model.text_encoder.encoder.forward) as encode:
            output = model.text_encoder(["caption " * 100])
        self.assertEqual(output.shape, (1, 4))
        self.assertEqual(encode.call_args.kwargs["input_ids"].shape[1], 8)
        self.assertEqual(encode.call_args.kwargs["input_ids"][0, -1].item(), 2)
        self.assertFalse(output.requires_grad)
        self.assertFalse(model.text_encoder.training)

    def test_checkpoint_reconstructs_both_model_and_fixed_sampling(self):
        """Restore random frozen towers and adapters; keep pretrained towers/index out of compact saves."""
        model = self.model().eval()
        state = copy.deepcopy(model.checkpoint_state())
        rebuilt = self.model().eval()
        rebuilt.load_weights({"model": state, "metadata": {"model_config": model.configuration}})
        torch.testing.assert_close(rebuilt.forward_train(self.batch)["logits"], model.forward_train(self.batch)["logits"])
        self.assertFalse(any(key.startswith("index.") or "evaluation_noise" in key for key in state))
        self.assertTrue(any(key.startswith("text_encoder.") for key in state))
        model.configuration.update(pretrained_clip=True, pretrained_lm=True)
        compact = model.checkpoint_state()
        self.assertTrue(any(key.startswith("visual_prompt.") for key in compact))
        self.assertFalse(any(key.startswith(("text_encoder.", "backbone.")) for key in compact))
        adapter = next(key for key in state if key.startswith("visual_prompt."))
        del state[adapter]
        with self.assertRaises(RuntimeError):
            rebuilt.load_weights({"model": state})

    def test_shared_epoch_checkpoint_and_optimizer_restore(self):
        """Use the existing trainer and checkpoint functions with microbatch accumulation."""
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state
        from captioning.losses import CaptionCrossEntropy

        model = self.model()
        rows = [(self.batch["images"][i], tokens[tokens.ne(0)], image_id)
                for i, (tokens, image_id) in enumerate(zip(self.batch["tokens"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2, collate_fn=partial(collate_captions, pad_token_id=0))
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=1, lr=1e-3, log_interval_seconds=300)
        criterion = CaptionCrossEntropy()
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        metadata = {"candidate": "D", "model_config": model.configuration,
                    "loss": {"name": "cross_entropy", "kwargs": {"ignore_index": 0, "label_smoothing": 0.0}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, result["step"], .5, criterion=criterion)
            restored = self.model()
            opt = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, _ = restore_training_state(read_checkpoint(path), restored, opt, metadata, criterion=CaptionCrossEntropy())
            self.assertEqual(step, 1)
        torch.testing.assert_close(model.eval().forward_train(self.batch)["logits"],
                                   restored.eval().forward_train(self.batch)["logits"])

    def test_registration_cli_and_serializable_model_factory(self):
        """Reach D through the ordinary command and complete-model factory configuration."""
        from captioning.cli import main

        with patch.object(sys, "argv", ["run.py", "train", "--model", "D", "--name", "fixture"]), \
                patch("captioning.cli.train") as train:
            main(Path("fixture"))
            options = train.call_args.args[0]
        self.assertEqual(options.lm_name, "gpt2")
        self.assertFalse(options.train_backbone)
        self.assertTrue(options.train_lm)
        self.assertEqual(options.vip_samples, 200)
        self.assertEqual(options.vip_alpha, 5)
        self.assertEqual(options.vip_text_feature_source, "lm_embeddings")
        options.token_ids = self.settings["token_ids"]
        options.tokenizer_instance = SimpleNamespace(configuration=self.settings["tokenizer_config"], backend=self.tokenizer)
        options.model_options = {**self.settings, "index": CaptionIndex(self.payload), "clip_tokenizer": self.tokenizer}
        model, config = build_training_model("D", options, 32)
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=self.tokenizer):
            rebuilt = build_model("D", {**config, "index": CaptionIndex(self.payload)})
        self.assertEqual(rebuilt.configuration, config)
        self.assertIs(MODEL_BUILDERS["D"], VisualPromptCaptioner)
        with self.assertRaisesRegex(ValueError, "retrieved captions"):
            self.model(retrieval_k=0)
        with self.assertRaisesRegex(ValueError, "image IDs"):
            model.forward_train({k: v for k, v in self.batch.items() if k != "image_ids"})


if __name__ == "__main__":
    unittest.main()
