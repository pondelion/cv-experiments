"""Small complete caption models for CPU-only training and checkpoint tests."""

from dataclasses import asdict

import torch
from torch import nn

from captioning.models.transformer_captioner import TransformerCaptioner


class FeatureBackbone(nn.Module):
    """Use supplied token tensors as image features in isolated tests."""

    def __init__(self, feature_dim: int = 8, trainable: bool = False):
        """Create an identity projection with the backbone block interface.

        Args:
            feature_dim: Input and output token width.
            trainable: Enable projection updates for gradient and resume tests.
        """
        super().__init__()
        self.encoder = nn.Linear(feature_dim, feature_dim, bias=False)
        nn.init.eye_(self.encoder.weight)
        self.encoder.requires_grad_(trainable)
        self.feature_dim = feature_dim
        self.is_frozen = not trainable
        self.transform = None
        self.transform_config = {}

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Project the supplied image fixture tensors.

        Args:
            images: Fixture tensor B,N,C.

        Returns:
            Visual features B,N,C.
        """
        return self.encoder(images)


def fixture_captioner(decoder, train_backbone: bool = False):
    """Assemble the actual complete model around a tiny decoder fixture.

    Args:
        decoder: Existing decoder whose weights must be retained.
        train_backbone: Whether the fixture backbone is trainable.

    Returns:
        Complete image-to-caption model sharing the provided decoder weights.
    """
    model = TransformerCaptioner(
        decoder=asdict(decoder.config), backbone_name="fixture", pretrained=False,
        train_backbone=train_backbone, image_size=32,
        backbone=FeatureBackbone(decoder.config.visual_dim, train_backbone),
        token_ids=({"pad_token_id": decoder.pad_token_id,
                    "bos_token_id": decoder.bos_token_id,
                    "eos_token_id": decoder.eos_token_id}
                   if decoder.pad_token_id != 0 else None),
    )
    model.decoder.load_state_dict(decoder.state_dict())
    return model


def decoder_outputs(decoder, batch: dict) -> dict:
    """Align a decoder-only unit fixture with the caption objective.

    Args:
        decoder: Token decoder block under test.
        batch: Explicit visual features and caption tokens.

    Returns:
        Logits and targets for comparing the block with the reference loss formula.
    """
    tokens = batch["tokens"]
    return {"logits": decoder(batch["features"], tokens[:, :-1]),
            "targets": tokens[:, 1:], "target_mask": tokens[:, 1:].ne(0)}
