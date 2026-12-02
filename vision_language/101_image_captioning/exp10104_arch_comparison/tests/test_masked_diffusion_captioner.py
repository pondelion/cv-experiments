"""CPU tests for complementary masked diffusion, shifted unmasking and shared captioning."""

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
from captioning.losses.masked_diffusion import MaskedDiffusionLoss
from captioning.models import build_model, build_training_model, MODEL_BUILDERS
from captioning.models.masked_diffusion_captioner import MaskedDiffusionCaptioner
from captioning.models.blocks.diffusion.masking import complementary_masks, unmask_schedule
from helpers import FeatureBackbone


class MaskingTests(unittest.TestCase):
    """Validate corruption probabilities and exact sampling work counts."""

    def test_complementary_views_cover_every_answer_position_once(self):
        """Protect only BOS, including PAD tails as legitimate masked targets."""
        torch.manual_seed(42)
        masks, rates = complementary_masks(8, 12, torch.device("cpu"))
        self.assertFalse(masks[:, :, 0].any())
        self.assertFalse((masks[:, 0] & masks[:, 1]).any())
        self.assertTrue((masks[:, 0] | masks[:, 1])[:, 1:].all())
        torch.testing.assert_close(rates.sum(-1), torch.ones(8))
        self.assertTrue(((rates >= .01) & (rates <= .99)).all())

    def test_shifted_counts_always_make_progress_and_finish_at_zero(self):
        """Bound NFE without redundant passes or leaving undecoded MASK positions."""
        shifted = unmask_schedule(39, 16)
        self.assertEqual((shifted[0], shifted[-1], len(shifted)), (39, 0, 17))
        self.assertTrue(all(a > b for a, b in zip(shifted, shifted[1:])))
        self.assertLess(shifted[1], unmask_schedule(39, 16, shift=1)[1])
        self.assertEqual(unmask_schedule(7, 7), list(range(7, -1, -1)))
        for length, steps, shift in ((4, 5, 1), (4, 0, 1), (4, 2, 0), (4, 2, float("nan"))):
            with self.assertRaises(ValueError):
                unmask_schedule(length, steps, shift)


class MaskedDiffusionTests(unittest.TestCase):
    """Exercise tiny random native torch denoisers with no model downloads or GPU use."""

    def setUp(self):
        """Use captions of different lengths and a fixed seven-position response."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.config = {"decoder": {"vocabulary_size": 20, "dim": 16, "heads": 2,
                                    "layers": 2, "max_length": 7, "dropout": 0},
                       "backbone_name": "fixture", "pretrained": False,
                       "train_backbone": False, "sampling_steps": 3}
        self.batch = collate_captions([(torch.randn(4, 8), torch.tensor([1, 4, 3, 2]), 10),
                                      (torch.randn(4, 8), torch.tensor([1, 5, 6, 7, 2]), 20)])

    def model(self, **overrides):
        """Assemble a complete model around a download-free visual fixture.

        Args:
            overrides: Full model constructor options.

        Returns:
            CPU masked diffusion caption model.
        """
        settings = {**self.config, **overrides}
        return MaskedDiffusionCaptioner(**settings, backbone=FeatureBackbone(trainable=settings["train_backbone"]))

    def test_training_shares_image_encoding_and_uses_input_only_mask(self):
        """Two complementary views share one image pass and do not extend output vocabulary."""
        model = self.model()
        with patch.object(model.backbone, "forward", wraps=model.backbone.forward) as visual, \
                patch.object(model.decoder, "image_condition", wraps=model.decoder.image_condition) as condition:
            outputs = model.forward_train(self.batch)
        self.assertEqual(visual.call_count, 1)
        self.assertEqual(condition.call_count, 1)
        self.assertEqual(tuple(outputs["logits"].shape), (2, 2, 7, 20))
        self.assertEqual(model.decoder.mask_token_id, 20)
        self.assertEqual(model.decoder.embedding.num_embeddings, 20)
        self.assertTrue(outputs["targets"][:, 5:].eq(0).all())
        self.assertTrue(outputs["masked_positions"][:, :, 5:].any())
        self.assertIsNone(model.decoder.embedding.padding_idx)

    def test_weighted_mask_loss_matches_formula_and_ignores_visible_positions(self):
        """Divide by corruption probability and fixed answer length, never by mask count."""
        outputs = self.model().forward_train(self.batch)
        criterion, config = build_loss("masked_diffusion")
        targets = outputs["targets"][:, None].expand(-1, 2, -1)
        ce = F.cross_entropy(outputs["logits"].flatten(0, 2), targets.reshape(-1),
                             reduction="none").reshape_as(targets)
        expected = ((ce * outputs["masked_positions"] / outputs["mask_probabilities"][:, :, None])
                    .sum(-1) / 6).mean()
        torch.testing.assert_close(criterion(outputs, self.batch), expected)
        changed = {**outputs, "logits": outputs["logits"].clone()}
        visible = ~outputs["masked_positions"]
        changed["logits"][visible] += torch.randn_like(changed["logits"][visible]) * 100
        torch.testing.assert_close(criterion(changed, self.batch), expected)
        parts = [criterion({k: v[i:i + 1] for k, v in outputs.items()},
                            {k: v[i:i + 1] for k, v in self.batch.items()}) for i in range(2)]
        torch.testing.assert_close(torch.stack(parts).mean(), expected)
        self.assertEqual(criterion.normalizer(self.batch), 2)
        self.assertEqual(config["kwargs"], {})

    def test_bidirectional_answer_conditioning_and_prefix_read_only_mask(self):
        """Later answer tokens can influence early answers but cannot change the image prefix."""
        model = self.model().eval()
        tokens = torch.full((2, 7), 20, dtype=torch.long); tokens[:, 0] = 1
        changed = tokens.clone(); changed[:, -1] = 7
        prefix = []
        def capture(module, args, result):
            """Capture the last layer's image prefix for attention-visibility verification.

            Args:
                module: Last shared bidirectional Transformer block.
                args: Native block inputs.
                result: Image/text hidden states.
            """
            prefix.append(result[:, 0].detach().clone())
        hook = model.decoder.blocks[-1].register_forward_hook(capture)
        try:
            first = model(self.batch["images"], tokens)
            second = model(self.batch["images"], changed)
        finally:
            hook.remove()
        self.assertFalse(torch.allclose(first[:, 1], second[:, 1]))
        torch.testing.assert_close(prefix[0], prefix[1])
        self.assertFalse(torch.allclose(first, model(-self.batch["images"], tokens)))

    def test_caption_gradient_reaches_mask_pad_and_image_projector(self):
        """Train the input MASK and native PAD without updating a frozen encoder."""
        for train_backbone in (False, True):
            model = self.model(train_backbone=train_backbone)
            MaskedDiffusionLoss()(model.forward_train(self.batch), self.batch).backward()
            for name, parameter in model.named_parameters():
                expected = name.startswith("decoder.") or train_backbone
                self.assertEqual(parameter.grad is not None, expected, name)
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(model.decoder.mask_embedding.grad.abs().sum().item(), 0)
            self.assertGreater(model.decoder.embedding.weight.grad[0].abs().sum().item(), 0)

    def test_unmasking_is_monotonic_and_has_exact_nfe_with_no_oracle_inputs(self):
        """Start all answer slots as MASK and commit without modifying prior visible tokens."""
        model = self.model().eval()
        views = []
        def predict(tokens, condition):
            """Record current token states and produce deterministic confidence-ranked logits.

            Args:
                tokens: Partially masked response IDs.
                condition: Image prefix, unused for the controlled logits fixture.

            Returns:
                Native vocabulary logits with EOS at one model-predicted position.
            """
            views.append(tokens.clone())
            logits = torch.zeros(2, 7, 20)
            for position in range(7):
                logits[:, position, 4] = 7 - position
            logits[:, 3, 2] = 20
            return logits
        state = torch.get_rng_state().clone()
        with patch.object(model.decoder, "denoise", side_effect=predict), \
                patch.object(model.decoder, "image_condition", wraps=model.decoder.image_condition) as condition:
            generated = model.generate_batch(self.batch["images"], self.batch["image_ids"])
        self.assertEqual(len(views), 3)
        self.assertEqual(condition.call_count, 1)
        self.assertTrue(views[0][:, 1:].eq(20).all())
        for view, count in zip(views, model.decoder.mask_counts[:-1]):
            self.assertTrue(view.eq(20).sum(-1).eq(count).all())
        for previous, following in zip(views, views[1:]):
            visible = previous.ne(20)
            torch.testing.assert_close(previous[visible], following[visible])
        self.assertFalse(generated.eq(20).any())
        self.assertTrue(generated[:, 0].eq(1).all())
        self.assertTrue(generated[:, 3].eq(2).all())
        self.assertTrue(generated[:, 4:].eq(0).all())
        torch.testing.assert_close(torch.get_rng_state(), state)

    def test_greedy_generation_is_repeatable_and_batch_invariant(self):
        """Greedy confidence generation uses no RNG, IDs or reference lengths to pick tokens."""
        model = self.model().eval()
        first = model.generate_batch(self.batch["images"], self.batch["image_ids"])
        torch.testing.assert_close(first, model.generate(self.batch["images"]))
        reversed_tokens = model.generate(self.batch["images"].flip(0))
        torch.testing.assert_close(first, reversed_tokens.flip(0))
        for i in range(2):
            torch.testing.assert_close(first[i:i + 1], model.generate(self.batch["images"][i:i + 1]))

    def test_shared_trainer_checkpoint_and_random_frozen_weight_restore(self):
        """Restore model/optimizer/criterion through the existing shared epoch/checkpoint code."""
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state

        model = self.model()
        rows = [(self.batch["images"][i], torch.tensor(tokens), image_id)
                for i, (tokens, image_id) in enumerate(zip(self.batch["token_ids"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2, collate_fn=collate_captions)
        criterion, loss_config = build_loss("masked_diffusion")
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=1, lr=1e-3, log_interval_seconds=300)
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        metadata = {"candidate": "I", "model_config": model.configuration, "loss": loss_config}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, result["step"], .5, criterion=criterion)
            restored = self.model()
            opt = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, _ = restore_training_state(read_checkpoint(path), restored, opt, metadata,
                                             criterion=MaskedDiffusionLoss())
        self.assertEqual(step, 1)
        torch.testing.assert_close(model.eval().generate(self.batch["images"]),
                                   restored.eval().generate(self.batch["images"]))

    def test_cpu_bfloat16_forward_backward(self):
        """Check masked CE and Prefix-DLM attention masks with CPU mixed precision."""
        model = self.model()
        with torch.backends.mkldnn.flags(enabled=False):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = MaskedDiffusionLoss()(model.forward_train(self.batch), self.batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        self.assertTrue(torch.isfinite(model.decoder.mask_embedding.grad).all())

    def test_cli_defaults_factory_and_sampling_configuration(self):
        """Resolve I's own NFE default while preserving H's existing sampler default."""
        from captioning.cli import main
        for candidate, count, loss in (("I", 16, "masked_diffusion"), ("H", 100, "continuous_diffusion")):
            with patch.object(sys, "argv", ["run.py", "train", "--model", candidate, "--name", "fixture"]), \
                    patch("captioning.cli.train") as train:
                main(Path("fixture"))
                options = train.call_args.args[0]
            self.assertEqual(options.sampling_steps, count)
            self.assertEqual(options.loss, loss)
        options.model, options.loss = "I", "masked_diffusion"
        options.model_options = {**self.config, "backbone": FeatureBackbone()}
        model, config = build_training_model("I", options, 20)
        self.assertEqual(build_model("I", {**config, "backbone": FeatureBackbone()}).configuration, config)
        self.assertIs(MODEL_BUILDERS["I"], MaskedDiffusionCaptioner)
        self.assertFalse(model.experiment_metadata(options)["masked_diffusion"]["prefix_kv_cache"])
        with self.assertRaises(ValueError):
            self.model(sampling_steps=7)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            self.model().generate(self.batch["images"])


if __name__ == "__main__":
    unittest.main()
