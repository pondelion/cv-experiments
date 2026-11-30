"""Verify loss substitution, accumulation units and resumable objective state."""

import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.dataset import collate_captions
from captioning.engine.checkpoint import read_checkpoint, restore_training_state, save_checkpoint
from captioning.engine.trainer import train_one_epoch
from captioning.losses import (
    CaptionCrossEntropy,
    CaptionLoss,
    DEFAULT_LOSS,
    LOSS_BUILDERS,
    build_loss,
)
from captioning.models import MODEL_BUILDERS, build_training_model
from captioning.models.base import CaptionModel
from captioning.models.blocks.decoder.transformer import DecoderConfig, TransformerCaptionDecoder

from helpers import decoder_outputs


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


def fixture_metadata(dataset, indices):
    """Read CPU metadata for the selected objective fixtures.

    Args:
        dataset: Fixture caption rows.
        indices: Selected row indices.

    Returns:
        Image IDs and unpadded token sequences.
    """
    return {"image_ids": [dataset.rows[index][0] for index in indices],
            "token_ids": [dataset.rows[index][1] for index in indices]}


class ScalarModel(CaptionModel):
    """Test architecture whose outputs do not contain vocabulary logits."""

    def __init__(self, input_dim: int):
        """Construct a scalar regression head.

        Args:
            input_dim: Width of the test image features.
        """
        super().__init__()
        self.head = nn.Linear(input_dim, 1)
        self.configuration = {"input_dim": input_dim}

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Use a model-specific configuration with no Transformer fields.

        Args:
            options: Unused test experiment options.
            vocabulary_size: Training vocabulary size, unused by this fixture.

        Returns:
            Regression constructor settings.
        """
        return {"input_dim": options.input_dim}

    def forward_train(self, batch: dict) -> dict:
        """Expose a scalar score rather than token logits.

        Args:
            batch: Selected image features and caption inputs.

        Returns:
            Predicted scalar scores for the test loss.
        """
        return {"scores": self.head(batch["images"][:, 0]).squeeze(-1)}

    def generate(self, features: torch.Tensor) -> torch.Tensor:
        """Return fixed BOS tokens; inference is irrelevant to this training test.

        Args:
            features: Test image feature batch.

        Returns:
            One BOS token per example.
        """
        return torch.ones((len(features), 1), dtype=torch.long, device=features.device)


class CaptionMeanLoss(CaptionLoss):
    """Test objective averaging captions, with a learnable scale and a buffer."""

    def __init__(self, initial_scale: float = 0.0):
        """Create persistent objective state.

        Args:
            initial_scale: Initial logarithmic loss scale.
        """
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))
        self.register_buffer("offset", torch.tensor(0.25))

    def normalizer(self, batch: dict) -> int:
        """Count examples instead of tokens.

        Args:
            batch: CPU metadata with image IDs.

        Returns:
            Number of captions in this batch.
        """
        return len(batch["image_ids"])

    def forward(self, outputs: dict, batch: dict) -> torch.Tensor:
        """Compute caption-mean squared error from non-language model outputs.

        Args:
            outputs: Scalar model predictions.
            batch: Tokens whose first target provides the regression label.

        Returns:
            Differentiable scalar averaged over captions.
        """
        errors = (outputs["scores"] - batch["tokens"][:, 1].float()).square()
        return errors.mean() * self.scale.exp() + self.offset


class LossInterfaceTests(unittest.TestCase):
    """Ensure adding objectives and architectures does not require trainer edits."""

    def setUp(self) -> None:
        """Create CPU-only fixtures with deliberately unequal caption lengths."""
        torch.set_num_threads(1)
        torch.manual_seed(23)
        self.data = SimpleNamespace(rows=[(0, [1, 4, 2]), (1, [1, 5, 6, 7, 2]),
                                          (2, [1, 8, 9, 2])])
        self.features = torch.randn(3, 2, 8)
        self.args = SimpleNamespace(
            warmup_steps=0,
            lr=0.01,
            seed=42,
            log_interval_seconds=300,
            batch_size=2,
            train_backbone=False,
        )

    def test_default_objective_matches_previous_formula(self) -> None:
        """The existing A objective retains shifting, PAD masking and exact loss."""
        model = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 1, 2, 2, 10, 0.0))
        model.eval()
        tokens = torch.tensor([[1, 4, 2, 0, 0], [1, 5, 6, 7, 2]])
        batch = {"features": self.features[:2], "tokens": tokens,
                 **fixture_metadata(self.data, [0, 1])}
        logits = model(batch["features"], tokens[:, :-1])
        expected = F.cross_entropy(
            logits.reshape(-1, 12),
            tokens[:, 1:].reshape(-1),
            ignore_index=0,
        )
        criterion, configuration = build_loss()
        self.assertEqual(configuration, DEFAULT_LOSS)
        self.assertEqual(criterion.normalizer(batch), 6)
        torch.testing.assert_close(
            criterion(decoder_outputs(model, batch), batch),
            expected,
            rtol=0,
            atol=0,
        )

    def test_smoothing_and_custom_ignore_id_preserve_model_padding(self) -> None:
        """Loss options retain the model's PAD mask and match the reference formula."""
        model = TransformerCaptionDecoder(DecoderConfig(12, 8, 16, 1, 2, 2, 10, 0.0))
        model.eval()
        batch = {"features": self.features[:2],
                 "tokens": torch.tensor([[1, 4, 2, 0, 0], [1, 5, 6, 7, 2]]),
                 **fixture_metadata(self.data, [0, 1])}
        outputs = decoder_outputs(model, batch)
        criterion, configuration = build_loss(
            configuration={'ignore_index': -100, 'label_smoothing': 0.1},
        )
        expected = F.cross_entropy(outputs["logits"].reshape(-1, 12),
                                   outputs['targets'].masked_fill(
                                       ~outputs['target_mask'],
                                       -100,
                                   ).reshape(
                                       -1,
                                   ),
                                   ignore_index=-100, label_smoothing=0.1)
        self.assertEqual(configuration["kwargs"], {"ignore_index": -100, "label_smoothing": 0.1})
        self.assertEqual(criterion.normalizer(batch), 6)
        torch.testing.assert_close(criterion(outputs, batch), expected, rtol=0, atol=0)

    def test_another_model_and_loss_use_the_same_update_loop(self) -> None:
        """Caption averaging, loss parameters and a different model work unmodified."""
        with patch.dict(MODEL_BUILDERS, {"scalar_test": ScalarModel}), \
                patch.dict(LOSS_BUILDERS, {"caption_mean_test": CaptionMeanLoss}):
            self.args.input_dim = 8
            model, model_config = build_training_model("scalar_test", self.args, 12)
            criterion, _ = build_loss("caption_mean_test")
        self.assertEqual(model_config, {"input_dim": 8})
        full_model, full_criterion = copy.deepcopy(model), copy.deepcopy(criterion)
        optimizer = torch.optim.SGD(
            list(model.parameters()) + list(criterion.parameters()),
            lr=0.01,
        )
        full_optimizer = torch.optim.SGD(
            list(full_model.parameters()) + list(full_criterion.parameters()),
            lr=0.01,
        )
        args = copy.copy(self.args)
        partial_loss = train_one_epoch(
            model,
            fixture_loader(self.data, self.features),
            optimizer,
            criterion,
            torch.device('cpu'),
            args,
            0,
        )['train_loss']
        args.batch_size = 3
        full_loss = train_one_epoch(
            full_model,
            fixture_loader(self.data, self.features),
            full_optimizer,
            full_criterion,
            torch.device('cpu'),
            args,
            0,
        )['train_loss']
        torch.testing.assert_close(partial_loss, full_loss)
        for actual, expected in zip(list(model.parameters()) + list(criterion.parameters()),
                                    list(
                                        full_model.parameters(),
                                    ) + list(
                                        full_criterion.parameters(),
                                    )):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertNotEqual(float(criterion.scale.detach()), 0.0)

    def test_stateful_loss_is_restored_and_changed_configuration_rejected(self) -> None:
        """Loss parameters, buffers and optimizer state survive a checkpoint roundtrip."""
        model, criterion = ScalarModel(8), CaptionMeanLoss()
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()))
        metadata = {"loss": {"name": "caption_mean_test", "kwargs": {"initial_scale": 0.0}}}
        train_one_epoch(
            model,
            fixture_loader(self.data, self.features),
            optimizer,
            criterion,
            torch.device('cpu'),
            self.args,
            0,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            save_checkpoint(path, model, optimizer, metadata, 1, 0.2, criterion=criterion)
            state = read_checkpoint(path)
            restored_model, restored_loss = ScalarModel(8), CaptionMeanLoss(3.0)
            restored_loss.offset.zero_()
            restored_optimizer = torch.optim.AdamW(
                list(restored_model.parameters()) + list(restored_loss.parameters()),
            )
            restore_training_state(
                state,
                restored_model,
                restored_optimizer,
                metadata,
                criterion=restored_loss,
            )
            torch.testing.assert_close(restored_loss.scale, criterion.scale, rtol=0, atol=0)
            torch.testing.assert_close(restored_loss.offset, criterion.offset, rtol=0, atol=0)
            for current_model, current_loss, current_optimizer in (
                    (model, criterion, optimizer), (restored_model, restored_loss, restored_optimizer)):
                train_one_epoch(
                    current_model,
                    fixture_loader(self.data, self.features),
                    current_optimizer,
                    current_loss,
                    torch.device('cpu'),
                    self.args,
                    1,
                )
            for actual, expected in zip(list(
                restored_model.parameters(),
            ) + list(
                restored_loss.parameters(),
            ),
                                        list(model.parameters()) + list(criterion.parameters())):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "loss"):
                restore_training_state(state, restored_model, restored_optimizer,
                                       {"loss": DEFAULT_LOSS}, criterion=CaptionCrossEntropy())

    def test_legacy_checkpoint_only_allows_the_original_default_loss(self) -> None:
        """An implicit legacy CE configuration cannot silently become another objective."""
        model = ScalarModel(8)
        optimizer = torch.optim.AdamW(model.parameters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            save_checkpoint(path, model, optimizer, {"candidate": "fixture"}, 1, 0.2)
            state = read_checkpoint(path)
            restore_training_state(state, model, optimizer, {
                'candidate': 'fixture',
                'loss': DEFAULT_LOSS,
            },
                                   criterion=CaptionCrossEntropy())
            criterion, configuration = build_loss(configuration={"label_smoothing": 0.1})
            with self.assertRaisesRegex(ValueError, "loss"):
                restore_training_state(state, model, optimizer,
                                       {
                                           'candidate': 'fixture',
                                           'loss': configuration,
                                       }, criterion=criterion)

    def test_loss_factory_rejects_invalid_configuration(self) -> None:
        """Unknown loss names and misspelled options fail explicitly."""
        with self.assertRaises(ValueError):
            build_loss("missing")
        with self.assertRaises(TypeError):
            build_loss(configuration={"label_smoothng": 0.1})
