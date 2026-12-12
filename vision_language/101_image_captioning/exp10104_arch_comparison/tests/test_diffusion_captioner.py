"""CPU-only numerical and integration tests for continuous diffusion captioning."""

import copy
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
from captioning.losses.continuous_diffusion import ContinuousDiffusionLoss
from captioning.models import build_model, build_training_model, MODEL_BUILDERS
from captioning.models.diffusion_captioner import DiffusionCaptioner
from captioning.models.blocks.diffusion.gaussian import GaussianDiffusion
from helpers import FeatureBackbone


class GaussianDiffusionTests(unittest.TestCase):
    """Validate forward and reverse diffusion against closed-form equations."""

    def setUp(self):
        """Use a small cosine schedule and fixed local tensors."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.diffusion = GaussianDiffusion(8)
        self.clean = torch.randn(2, 6, 8)
        self.noise = torch.randn_like(self.clean)

    def test_cosine_schedule_and_forward_marginal(self):
        """Verify positive variances, decreasing signal and exact q(xt|x0)."""
        schedule = self.diffusion
        self.assertTrue(((schedule.betas > 0) & (schedule.betas < 1)).all())
        self.assertTrue((schedule.alpha_bar[1:] < schedule.alpha_bar[:-1]).all())
        times = torch.tensor([0, 7])
        alpha = schedule.alpha_bar[times][:, None, None]
        expected = alpha.sqrt() * self.clean + (1 - alpha).sqrt() * self.noise
        torch.testing.assert_close(schedule.add_noise(self.clean, times, self.noise), expected)
        self.assertEqual(schedule.state_dict(), {})

    def test_oracle_ddim_recovers_clean_samples_on_skipped_steps(self):
        """An exact x0 predictor must traverse the same-noise marginal and recover x0."""
        schedule = self.diffusion
        noisy = schedule.add_noise(self.clean, torch.full((2,), 7), self.noise)
        previous = schedule.ddim_step(noisy, self.clean, 7, 3)
        expected = schedule.add_noise(self.clean, torch.full((2,), 3), self.noise)
        torch.testing.assert_close(previous, expected)
        torch.testing.assert_close(schedule.ddim_step(previous, self.clean, 3, -1), self.clean)

    def test_sqrt_schedule_matches_reference_and_keeps_oracle_updates_exact(self):
        """Match DiffCap's cumulative signal and verify skipped-step reconstruction."""
        schedule = GaussianDiffusion(8, "sqrt")
        grid = torch.linspace(0, 1, 9, dtype=torch.float64)
        cumulative = 1 - (grid + .0001).sqrt()
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-8, .999)
        torch.testing.assert_close(schedule.alpha_bar, (1 - betas).cumprod(0).float())
        noisy = schedule.add_noise(self.clean, torch.full((2,), 7), self.noise)
        expected = schedule.add_noise(self.clean, torch.full((2,), 3), self.noise)
        torch.testing.assert_close(schedule.ddim_step(noisy, self.clean, 7, 3), expected)
        self.assertLess(schedule.alpha_bar[4], self.diffusion.alpha_bar[4])
        with self.assertRaises(ValueError):
            GaussianDiffusion(8, "invalid")

    def test_ddpm_posterior_mean_variance_and_final_step(self):
        """Compare adjacent reverse diffusion with analytic Gaussian posterior coefficients."""
        schedule = self.diffusion
        t = 4
        alpha, prior, beta = schedule.alpha_bar[t], schedule.alpha_bar[t - 1], schedule.betas[t]
        noisy = schedule.add_noise(self.clean, torch.full((2,), t), self.noise)
        expected = beta * prior.sqrt() / (1 - alpha) * self.clean
        expected += (1 - prior) * (1 - beta).sqrt() / (1 - alpha) * noisy
        expected += (beta * (1 - prior) / (1 - alpha)).sqrt() * self.noise
        torch.testing.assert_close(schedule.ddpm_step(noisy, self.clean, t, self.noise), expected)
        torch.testing.assert_close(schedule.ddpm_step(noisy, self.clean, 0, self.noise), self.clean)


class DiffusionCaptionerTests(unittest.TestCase):
    """Exercise the actual denoiser/loss/trainer using only tiny random CPU modules."""

    def setUp(self):
        """Use fixed-word captions with UNK, PAD and different reference lengths."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.config = {"decoder": {"vocabulary_size": 20, "dim": 16, "heads": 2,
                                    "layers": 2, "max_length": 7, "dropout": 0},
                       "backbone_name": "fixture", "pretrained": False, "train_backbone": False,
                       "diffusion_steps": 8, "sampling_steps": 4, "sampler": "ddim", "sampling_seed": 17}
        self.batch = collate_captions([(torch.randn(4, 8), torch.tensor([1, 4, 3, 2]), 10),
                                      (torch.randn(4, 8), torch.tensor([1, 5, 6, 7, 2]), 20)])

    def model(self, **overrides):
        """Build a complete image-conditioned diffusion model with no external assets.

        Args:
            overrides: Complete-model constructor settings.

        Returns:
            Tiny CPU diffusion captioner.
        """
        settings = {**self.config, **overrides}
        return DiffusionCaptioner(**settings, backbone=FeatureBackbone(trainable=settings["train_backbone"]))

    def test_training_fixed_length_targets_no_shift_and_immutable_bos(self):
        """Use full caption targets, including EOS/PAD, while diffusing no image features."""
        model = self.model()
        with patch.object(model.decoder, "denoise", wraps=model.decoder.denoise) as denoise:
            outputs = model.forward_train(self.batch)
        self.assertEqual(tuple(outputs["targets"].shape), (2, 7))
        torch.testing.assert_close(outputs["targets"][:, :5], self.batch["tokens"])
        self.assertTrue(outputs["targets"][:, 5:].eq(0).all())
        self.assertEqual(tuple(outputs["predicted_embeddings"].shape), (2, 7, 16))
        self.assertEqual(tuple(outputs["logits"].shape), (2, 7, 20))
        noisy = denoise.call_args.args[0]
        torch.testing.assert_close(noisy[:, 0], model.decoder.embedding.weight[1].expand(2, -1))
        self.assertIs(model.decoder.embedding.weight, model.decoder.head.weight)
        self.assertFalse(outputs["target_embeddings"].requires_grad)

    def test_loss_formula_supervises_pad_and_eos_but_masks_bos_and_unk(self):
        """Check all three objective terms and per-caption normalization explicitly."""
        model = self.model()
        outputs = model.forward_train(self.batch)
        criterion, loss_config = build_loss("continuous_diffusion")
        target = outputs["targets"]
        mask = target.ne(3); mask[:, 0] = False
        mse = (outputs["predicted_embeddings"] - outputs["target_embeddings"]).square().mean(-1)
        noisy_ce = F.cross_entropy(outputs["logits"].flatten(0, 1), target.flatten(), reduction="none").view_as(target)
        clean_ce = F.cross_entropy(outputs["embedding_logits"].flatten(0, 1), target.flatten(), reduction="none").view_as(target)
        expected = (((mse + noisy_ce + clean_ce) * mask).sum(-1) / mask.sum(-1)).mean()
        torch.testing.assert_close(criterion(outputs, self.batch), expected)
        self.assertEqual(criterion.normalizer(self.batch), 2)
        self.assertEqual(loss_config["kwargs"]["unk_token_id"], 3)
        altered = {key: value.clone() for key, value in outputs.items()}
        ignored = ~mask
        altered["predicted_embeddings"][ignored] += 1000
        altered["logits"][ignored] += torch.randn_like(altered["logits"][ignored]) * 1000
        altered["embedding_logits"][ignored] += torch.randn_like(altered["embedding_logits"][ignored]) * 1000
        torch.testing.assert_close(criterion(outputs, self.batch), criterion(altered, self.batch))
        altered = {**outputs, "predicted_embeddings": outputs["predicted_embeddings"].clone()}
        altered["predicted_embeddings"][:, -1] += 10
        self.assertGreater(criterion(altered, self.batch).item(), expected.item())

    def test_loss_reduction_is_invariant_to_microbatch_partition(self):
        """Per-caption averaging preserves the full objective despite different UNK counts."""
        outputs = self.model().forward_train(self.batch)
        criterion = ContinuousDiffusionLoss()
        parts = []
        for i in range(2):
            subset = {key: value[i:i + 1] for key, value in outputs.items()}
            batch = {key: value[i:i + 1] for key, value in self.batch.items()}
            parts.append(criterion(subset, batch))
        torch.testing.assert_close(criterion(outputs, self.batch), torch.stack(parts).mean())

    def test_bidirectional_image_and_timestep_conditioning(self):
        """Later noisy positions, image content and time can all influence earlier predictions."""
        model = self.model().eval()
        noisy = torch.randn(2, 7, 16)
        times = torch.tensor([1, 3])
        original = model(self.batch["images"], noisy, times)
        changed = noisy.clone(); changed[:, -1] += torch.randn(2, 16) * 5
        self.assertFalse(torch.allclose(original[:, 1], model(self.batch["images"], changed, times)[:, 1]))
        self.assertFalse(torch.allclose(original, model(self.batch["images"] * -1, noisy, times)))
        self.assertFalse(torch.allclose(original, model(self.batch["images"], noisy, times + 1)))

    def test_embedding_geometry_denoiser_and_backbone_gradients(self):
        """Train PAD geometry and all denoiser blocks while respecting encoder freeze policies."""
        for train_backbone in (False, True):
            model = self.model(train_backbone=train_backbone)
            ContinuousDiffusionLoss()(model.forward_train(self.batch), self.batch).backward()
            for name, parameter in model.named_parameters():
                expected = name.startswith("decoder.") or train_backbone
                self.assertEqual(parameter.grad is not None, expected, name)
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(model.decoder.embedding.weight.grad[0].abs().sum().item(), 0)

    def test_ddim_and_ddpm_use_ids_without_reference_or_global_rng_changes(self):
        """Sampling is repeatable and invariant to batch order/partition for stable image IDs."""
        for sampler, steps in (("ddim", 4), ("ddpm", 8)):
            model = self.model(sampler=sampler, sampling_steps=steps).eval()
            state = torch.get_rng_state().clone()
            with patch.object(model.decoder, "denoise", wraps=model.decoder.denoise) as denoise, \
                    patch.object(model.decoder, "image_condition", wraps=model.decoder.image_condition) as image:
                generated = model.generate_batch(self.batch["images"], self.batch["image_ids"])
            self.assertEqual(denoise.call_count, steps)
            self.assertEqual(image.call_count, 1)
            torch.testing.assert_close(torch.get_rng_state(), state)
            torch.testing.assert_close(generated, model.generate_batch(self.batch["images"], self.batch["image_ids"]))
            reversed_tokens = model.generate_batch(self.batch["images"].flip(0), list(reversed(self.batch["image_ids"])))
            torch.testing.assert_close(generated, reversed_tokens.flip(0))
            for i in range(2):
                single = model.generate_batch(self.batch["images"][i:i + 1], self.batch["image_ids"][i:i + 1])
                torch.testing.assert_close(generated[i:i + 1], single)
            self.assertEqual(tuple(generated.shape), (2, 7))
            self.assertTrue(generated[:, 0].eq(1).all())

    def test_sampling_bos_clamp_and_padding_after_predicted_eos(self):
        """Use an artificial rounding head to check termination without reference lengths."""
        model = self.model().eval()
        fake = torch.full((2, 7, 20), -100.)
        fake[:, :, 4] = 10
        fake[0, 2, 2] = 50
        fake[1, 4, 2] = 50
        with patch.object(model.decoder.head, "forward", return_value=fake):
            tokens = model.generate_batch(self.batch["images"], self.batch["image_ids"])
        torch.testing.assert_close(tokens[0], torch.tensor([1, 4, 2, 0, 0, 0, 0]))
        torch.testing.assert_close(tokens[1], torch.tensor([1, 4, 4, 4, 2, 0, 0]))

    def test_shared_trainer_and_checkpoint_restore(self):
        """Use the existing epoch loop, loss wrapper and optimizer/checkpoint interface."""
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state

        model = self.model()
        rows = [(self.batch["images"][i], torch.tensor(tokens), image_id)
                for i, (tokens, image_id) in enumerate(zip(self.batch["token_ids"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2, collate_fn=collate_captions)
        criterion, loss_config = build_loss("continuous_diffusion")
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=1, lr=1e-3, log_interval_seconds=300)
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        metadata = {"candidate": "H", "model_config": model.configuration, "loss": loss_config}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, result["step"], .5, criterion=criterion)
            restored = self.model()
            opt = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, _ = restore_training_state(read_checkpoint(path), restored, opt, metadata, criterion=ContinuousDiffusionLoss())
        self.assertEqual(step, 1)
        torch.testing.assert_close(model.eval().generate_batch(self.batch["images"], self.batch["image_ids"]),
                                   restored.eval().generate_batch(self.batch["images"], self.batch["image_ids"]))

    def test_cpu_bfloat16_forward_and_backward(self):
        """Check diffusion coefficients and denoiser/loss precision without CUDA."""
        model = self.model()
        with torch.backends.mkldnn.flags(enabled=False):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = ContinuousDiffusionLoss()(model.forward_train(self.batch), self.batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        for parameter in model.decoder.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_registry_cli_and_invalid_sampling_configuration(self):
        """Select H via the common CLI and restore its complete model/sampling configuration."""
        from captioning.cli import main
        with patch.object(sys, "argv", ["run.py", "train", "--model", "H", "--name", "fixture"]), \
                patch("captioning.cli.train") as train:
            main(Path("fixture"))
            options = train.call_args.args[0]
        self.assertEqual(options.loss, "continuous_diffusion")
        self.assertEqual(options.tokenizer, "word")
        options.model_options = {**self.config, "backbone": FeatureBackbone()}
        _, config = build_training_model("H", options, 20)
        self.assertEqual(build_model("H", {**config, "backbone": FeatureBackbone()}).configuration, config)
        self.assertIs(MODEL_BUILDERS["H"], DiffusionCaptioner)
        with self.assertRaises(ValueError):
            self.model(sampler="ddpm", sampling_steps=4)
        with self.assertRaises(ValueError):
            self.model(sampling_steps=9)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            self.model().generate(self.batch["images"])

    def test_embedding_scale_preserves_other_parameters_and_legacy_configuration(self):
        """Change diffusion signal scale without changing any other initialization draw."""
        torch.manual_seed(42)
        legacy = self.model()
        torch.manual_seed(42)
        corrected = self.model(embedding_std=1.0, sampling_projection="head")
        self.assertNotIn("embedding_std", legacy.configuration)
        self.assertNotIn("sampling_projection", legacy.configuration)
        self.assertEqual(corrected.configuration["sampling_projection"], "head")
        for name, value in legacy.state_dict().items():
            expected = value * 50 if name in ("decoder.embedding.weight", "decoder.head.weight") else value
            torch.testing.assert_close(corrected.state_dict()[name], expected)
        checkpoint = {"format_version": 2, "metadata": {"model_config": legacy.configuration},
                      "model": legacy.state_dict()}
        restored = self.model()
        restored.load_weights(checkpoint)
        torch.testing.assert_close(legacy.eval().generate(self.batch["images"]),
                                   restored.eval().generate(self.batch["images"]))

    def test_projection_uses_declared_token_geometry(self):
        """Distinguish learned-head classification from true nearest-embedding distance."""
        model = self.model(embedding_std=1.0, sampling_projection="nearest").eval()
        decoder = model.decoder
        prediction = torch.randn(2, 7, 16)
        flat = prediction.flatten(0, 1)
        nearest = torch.cdist(flat, decoder.embedding.weight).argmin(-1).view(2, 7)
        torch.testing.assert_close(decoder.project_embeddings(prediction), decoder.embedding(nearest))
        decoder.sampling_projection = "head"
        expected = decoder.embedding(decoder.head(prediction).argmax(-1))
        torch.testing.assert_close(decoder.project_embeddings(prediction), expected)
        with patch.object(decoder, "project_embeddings", wraps=decoder.project_embeddings) as project:
            model.generate_batch(self.batch["images"], self.batch["image_ids"])
        self.assertEqual(project.call_count, model.configuration["sampling_steps"])

    def test_repair_configuration_checkpoint_roundtrip(self):
        """Keep initialization scale and sampling policy when restoring a new checkpoint."""
        model = self.model(embedding_std=1.0, sampling_projection="head", noise_schedule="sqrt").eval()
        restored = self.model(embedding_std=1.0, sampling_projection="head", noise_schedule="sqrt").eval()
        checkpoint = {"format_version": 2, "metadata": {"model_config": model.configuration},
                      "model": model.state_dict()}
        restored.load_weights(checkpoint)
        torch.testing.assert_close(model.generate_batch(self.batch["images"], self.batch["image_ids"]),
                                   restored.generate_batch(self.batch["images"], self.batch["image_ids"]))
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.model(embedding_std=value)
        with self.assertRaises(ValueError):
            self.model(sampling_projection="invalid")

    def test_training_defaults_do_not_change_legacy_or_corrected_resume_policy(self):
        """Use new defaults only for fresh runs and preserve saved sampling on resume."""
        from captioning.cli import main

        with patch.object(sys, "argv", ["run.py", "train", "--model", "H", "--name", "fixture"]), \
                patch("captioning.cli.train") as train:
            main(Path("fixture"))
            options = train.call_args.args[0]
        settings = DiffusionCaptioner.training_config(options, 20)
        self.assertEqual(settings["sampling_projection"], "head")
        options.resume_model_config = self.config
        settings = DiffusionCaptioner.training_config(options, 20)
        for key in ("sampling_projection", "embedding_std", "noise_schedule"):
            self.assertNotIn(key, settings)
        saved = {**self.config, "sampling_projection": "nearest", "embedding_std": 1.0,
                 "noise_schedule": "sqrt"}
        options.resume_model_config = saved
        settings = DiffusionCaptioner.training_config(options, 20)
        for key in ("sampling_projection", "embedding_std", "noise_schedule"):
            self.assertEqual(settings[key], saved[key])


if __name__ == "__main__":
    unittest.main()
