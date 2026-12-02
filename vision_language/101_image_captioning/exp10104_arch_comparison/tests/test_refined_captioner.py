"""CPU tests for staged RFI-inspired native ViT token refinement and captioning."""

import copy
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.dataset import collate_captions
from captioning.losses import CaptionCrossEntropy
from captioning.models import build_model, build_training_model, MODEL_BUILDERS
from captioning.models.blocks.encoder.token_refinement import TokenRefinement
from captioning.models.refined_captioner import RefinedCaptioner


class TokenRefinementTests(unittest.TestCase):
    """Test exact reduction/fusion semantics without constructing an image encoder."""

    def setUp(self):
        """Build deterministic small tensors and scoring networks."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.module = TokenRefinement(8, keep_ratio=.5, hidden_dim=8)

    def test_keeps_prefix_insertion_and_sorted_top_tokens_and_fuses_all_discarded(self):
        """Use importance weights only for discarded content and retain protected tokens exactly."""
        tokens = torch.randn(2, 10, 8)
        candidates = tokens[:, 1:9]
        local = self.module.norm(candidates)
        scores = self.module.scorer(torch.cat((local, local.mean(1, keepdim=True).expand_as(local)), -1)).squeeze(-1)
        ranked = scores.argsort(dim=-1, descending=True, stable=True)
        keep = ranked[:, :4].sort(-1).values
        discard = ranked[:, 4:]
        actual = self.module(tokens, prefix_tokens=1, previous_insertions=1)
        torch.testing.assert_close(actual[:, :1], tokens[:, :1])
        torch.testing.assert_close(actual[:, 1:5], candidates.gather(1, keep[..., None].expand(-1, -1, 8)))
        expected = (candidates.gather(1, discard[..., None].expand(-1, -1, 8))
                    * scores.gather(1, discard).softmax(-1)[..., None]).sum(1)
        torch.testing.assert_close(actual[:, 5], expected)
        torch.testing.assert_close(actual[:, 6], tokens[:, -1])
        torch.testing.assert_close(actual[:, 7:], self.module.insertion.expand(2, -1, -1))

    def test_fusion_trains_scorer_and_preserves_gradient_to_discarded_tokens(self):
        """Hard ranking must not eliminate the scorer's fusion learning signal."""
        tokens = torch.randn(2, 10, 8, requires_grad=True)
        self.module(tokens).square().mean().backward()
        self.assertGreater(self.module.scorer[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.module.insertion.grad.abs().sum().item(), 0)
        self.assertTrue((tokens.grad.abs().sum(-1) > 0).all())

    def test_invalid_ratios_and_empty_candidates_are_rejected(self):
        """Reject silently ineffective or nonfinite retention settings."""
        for ratio in (0, -1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                TokenRefinement(8, ratio)
        with self.assertRaises(ValueError):
            self.module(torch.randn(2, 2, 8), prefix_tokens=1, previous_insertions=1)


class RefinedCaptionerTests(unittest.TestCase):
    """Exercise tiny native timm ViT blocks rather than replacing the encoder with a mock."""

    def setUp(self):
        """Create a four-block random ViT with 16 image patches per image."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.config = {"decoder": {"vocabulary_size": 20, "dim": 16, "layers": 1,
                                   "heads": 2, "max_length": 7, "dropout": 0},
                       "backbone_name": "vit_tiny_patch16_224", "image_size": 64,
                       "pretrained": False, "train_backbone": False,
                       "backbone_kwargs": {"depth": 4, "embed_dim": 32, "num_heads": 4, "mlp_ratio": 2},
                       "rfi_stages": [0, 1, 2], "rfi_keep_ratio": .5, "rfi_scorer_dim": 8}
        self.batch = collate_captions([(torch.randn(3, 64, 64), torch.tensor([1, 4, 5, 2]), 1),
                                      (torch.randn(3, 64, 64), torch.tensor([1, 6, 2]), 2)])

    def model(self, **overrides):
        """Construct a full random captioner without external model assets.

        Args:
            overrides: Complete model constructor options.

        Returns:
            CPU model with native ViT image blocks.
        """
        return RefinedCaptioner(**{**self.config, **overrides})

    def test_sequence_shrinks_inside_encoder_and_masks_release_prior_insertions(self):
        """Verify actual block inputs and mask direction at each refinement boundary."""
        model = self.model().eval()
        trace = []
        def capture(module, args, kwargs):
            """Capture native block input length and insertion-key visibility.

            Args:
                module: Observed ViT block.
                args: Positional tensor arguments.
                kwargs: Native attention mask keyword arguments.
            """
            mask = kwargs.get("attn_mask")
            trace.append((args[0].shape[1], None if mask is None else mask.clone()))
        handles = [block.register_forward_pre_hook(capture, with_kwargs=True)
                   for block in model.backbone.encoder.blocks]
        try:
            features = model.backbone(self.batch["images"])
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual([length for length, _ in trace], [17, 11, 9, 8])
        self.assertEqual(tuple(features.shape), (2, 7, 32))
        self.assertIsNone(trace[0][1])
        for _, mask in trace[1:]:
            self.assertTrue(torch.isneginf(mask[:-1, -1]).all())
            self.assertTrue(mask[-1].eq(0).all())
            self.assertTrue(mask[:, :-1].eq(0).all())

    def test_disabled_refinement_matches_native_vit_and_a_decoder_exactly(self):
        """The unchanged timm image path and A caption decoder remain a valid control."""
        model = self.model(rfi_enabled=False).eval()
        native = model.backbone.encoder.forward_features(self.batch["images"])[:, 1:]
        torch.testing.assert_close(model.backbone(self.batch["images"]), native)
        from captioning.models.transformer_captioner import TransformerCaptioner
        baseline = TransformerCaptioner(**{k: v for k, v in self.config.items() if not k.startswith("rfi_")}).eval()
        baseline.backbone.encoder.load_state_dict(model.backbone.encoder.state_dict())
        baseline.decoder.load_state_dict(model.decoder.state_dict())
        torch.testing.assert_close(model.forward_train(self.batch)["logits"],
                                   baseline.forward_train(self.batch)["logits"])

    def test_frozen_encoder_still_passes_caption_gradients_to_refinements(self):
        """Keep original ViT weights frozen without placing the adapted path in no_grad."""
        for train_backbone in (False, True):
            model = self.model(train_backbone=train_backbone).train()
            outputs = model.forward_train(self.batch)
            CaptionCrossEntropy()(outputs, self.batch).backward()
            for name, parameter in model.backbone.named_parameters():
                expected = name.startswith("refinements.") or train_backbone
                self.assertEqual(parameter.requires_grad, expected, name)
                self.assertEqual(parameter.grad is not None, expected, name)
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(model.backbone.refinements['0'].scorer[0].weight.grad.abs().sum().item(), 0)
            self.assertFalse(model.backbone.is_frozen == train_backbone)
            self.assertTrue(model.backbone.refinements.training)
            self.assertEqual(model.backbone.encoder.training, train_backbone)
            params = [p for group in model.optimizer_groups(1e-3, 1e-5) for p in group["params"]]
            self.assertEqual(len(params), len({id(p) for p in params}))
            self.assertEqual({id(p) for p in params}, {id(p) for p in model.parameters() if p.requires_grad})

    def test_insertion_token_is_read_only_until_following_stage(self):
        """Changing the newest insertion cannot affect other tokens inside that stage."""
        model = self.model().eval()
        block = model.backbone.encoder.blocks[1]
        tokens = torch.randn(2, 8, 32)
        mask = torch.zeros(8, 8); mask[:-1, -1] = -torch.inf
        changed = tokens.clone(); changed[:, -1] += torch.randn(2, 32) * 10
        first, second = block(tokens, attn_mask=mask), block(changed, attn_mask=mask)
        torch.testing.assert_close(first[:, :-1], second[:, :-1])
        self.assertFalse(torch.allclose(first[:, -1], second[:, -1]))
        self.assertFalse(torch.allclose(block(tokens)[:, :-1], block(changed)[:, :-1]))

    def test_checkpoint_keeps_refinements_and_random_encoder_and_detects_corruption(self):
        """Only immutable pretrained encoder keys may be omitted, never refinement weights."""
        model = self.model().eval()
        checkpoint = {"model": copy.deepcopy(model.checkpoint_state()),
                      "metadata": {"model_config": copy.deepcopy(model.configuration)}}
        restored = self.model().eval()
        restored.load_weights(checkpoint)
        torch.testing.assert_close(model.forward_train(self.batch)["logits"],
                                   restored.forward_train(self.batch)["logits"])
        model.configuration["pretrained"] = True
        compact = model.checkpoint_state()
        self.assertTrue(any(k.startswith("backbone.refinements.") for k in compact))
        self.assertFalse(any(k.startswith("backbone.encoder.") for k in compact))
        key = next(k for k in checkpoint["model"] if k.startswith("backbone.refinements."))
        del checkpoint["model"][key]
        with self.assertRaises(RuntimeError):
            restored.load_weights(checkpoint)

    def test_common_training_epoch_and_checkpoint_resume(self):
        """Run the existing DataLoader/loss/optimizer loop with refinement parameters."""
        from captioning.engine.trainer import train_one_epoch
        from captioning.engine.checkpoint import save_checkpoint, read_checkpoint, restore_training_state

        model = self.model()
        rows = [(self.batch["images"][i], torch.tensor(tokens), image_id)
                for i, (tokens, image_id) in enumerate(zip(self.batch["token_ids"], self.batch["image_ids"]))]
        loader = torch.utils.data.DataLoader(rows, batch_size=2, collate_fn=collate_captions)
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-3, 1e-5))
        options = SimpleNamespace(seed=42, warmup_steps=0, batch_size=1, lr=1e-3, log_interval_seconds=300)
        criterion = CaptionCrossEntropy()
        with patch("captioning.engine.trainer.log_event"):
            result = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"), options, 0)
        metadata = {"candidate": "G", "model_config": model.configuration,
                    "loss": {"name": "cross_entropy", "kwargs": {"ignore_index": 0, "label_smoothing": 0.0}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, result["step"], .5, criterion=criterion)
            restored = self.model()
            opt = torch.optim.AdamW(restored.optimizer_groups(1e-3, 1e-5))
            step, _ = restore_training_state(read_checkpoint(path), restored, opt, metadata, criterion=criterion)
        self.assertEqual(step, 1)
        torch.testing.assert_close(model.eval().forward_train(self.batch)["logits"],
                                   restored.eval().forward_train(self.batch)["logits"])

    def test_cpu_bfloat16_autocast_preserves_refinement_gradients(self):
        """Exercise additive insertion masks and frozen ViT autograd under mixed precision."""
        model = self.model().train()
        with torch.backends.mkldnn.flags(enabled=False):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = CaptionCrossEntropy()(model.forward_train(self.batch), self.batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        for stage in model.backbone.refinements.values():
            self.assertIsNotNone(stage.insertion.grad)
            self.assertTrue(torch.isfinite(stage.insertion.grad).all())

    def test_shared_cli_factory_and_reference_free_generation(self):
        """Use shared training options, serialization and the same generation interface as A."""
        from captioning.cli import main
        with patch.object(sys, "argv", ["run.py", "train", "--model", "G", "--name", "fixture"]), \
                patch("captioning.cli.train") as train:
            main(Path("fixture"))
            options = train.call_args.args[0]
        self.assertEqual(options.loss, "cross_entropy")
        self.assertEqual(options.rfi_stages, [2, 5, 8])
        options.model_options = self.config
        model, config = build_training_model("G", options, 20)
        self.assertEqual(build_model("G", config).configuration, config)
        self.assertIs(MODEL_BUILDERS["G"], RefinedCaptioner)
        with patch.object(model.backbone, "forward", wraps=model.backbone.forward) as encoder:
            tokens = model.eval().generate(self.batch["images"])
        self.assertEqual(encoder.call_count, 1)
        self.assertTrue(tokens[:, 0].eq(1).all())
        self.assertLessEqual(tokens.shape[1], 7)
        self.assertFalse(model.experiment_metadata(options)["rfi"]["weak_supervised_pretraining"])


if __name__ == "__main__":
    unittest.main()
