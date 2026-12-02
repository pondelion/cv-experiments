"""Complete timm backbone + custom autoregressive Transformer captioning model."""

from dataclasses import asdict
from collections.abc import Callable

import torch
from torch import nn

from .base import CaptionModel
from .blocks.backbone.timm_backbone import TimmBackbone
from .blocks.decoder.transformer import DecoderConfig, TransformerCaptionDecoder


DEFAULT_BACKBONE = "vit_base_patch16_clip_224.openai"


class TransformerCaptioner(CaptionModel):
    """Own the visual backbone and custom Transformer decoder as one model."""

    def __init__(self, decoder: dict, backbone_name: str = DEFAULT_BACKBONE,
                 image_size: int = 384, train_backbone: bool = True,
                 pretrained: bool = True, backbone_kwargs: dict | None = None,
                 backbone: nn.Module | None = None, token_ids: dict | None = None,
                 decoder_factory: Callable | None = None):
        """Assemble reusable blocks without exposing their wiring to the trainer.

        Args:
            decoder: Decoder dimensions including vocabulary_size.
            backbone_name: timm model name.
            image_size: Input image size used by the checkpoint's transform.
            train_backbone: Whether to update backbone parameters.
            pretrained: Load pretrained weights using the standard timm cache.
            backbone_kwargs: Additional timm constructor arguments.
            backbone: Optional injected backbone block with feature_dim and transform attributes.
            token_ids: Optional PAD/BOS/EOS IDs for a pretrained tokenizer.
            decoder_factory: Optional derived decoder constructor with the same interface.
        """
        super().__init__()
        self.backbone_source = {"model": backbone_name, "pretrained": pretrained}
        self.backbone = backbone if backbone is not None else TimmBackbone(
            backbone_name, image_size, train_backbone, pretrained, backbone_kwargs
        )
        decoder = {**decoder, "visual_dim": self.backbone.feature_dim}
        factory = decoder_factory or TransformerCaptionDecoder
        self.decoder = factory(DecoderConfig(**decoder), **(token_ids or {}))
        self.transform = self.backbone.transform
        self.transform_config = self.backbone.transform_config
        self.configuration = {"decoder": asdict(
            self.decoder.config,
        ), "backbone_name": backbone_name,
                              "image_size": image_size, "train_backbone": train_backbone,
                              "pretrained": pretrained, "backbone_kwargs": dict(
                                  backbone_kwargs or {},
                              )}
        if token_ids:
            self.configuration["token_ids"] = dict(token_ids)

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Build complete model settings from the experiment options.

        Args:
            options: Backbone and decoder experiment settings.
            vocabulary_size: Training-only vocabulary size.

        Returns:
            Arguments for this complete caption model.
        """
        configuration = {"backbone_name": options.backbone, "image_size": options.image_size,
                "train_backbone": options.train_backbone,
                "pretrained": options.pretrained_backbone,
                "backbone_kwargs": options.backbone_options,
                "decoder": {"vocabulary_size": vocabulary_size, "dim": options.dim,
                            "layers": options.layers, "heads": options.heads,
                            "max_length": options.max_length, "dropout": options.dropout}}
        if getattr(options, "token_ids", None):
            configuration["token_ids"] = options.token_ids
        return configuration

    def forward(self, images, tokens):
        """Predict next-token logits from images and caption prefixes.

        Args:
            images: Normalized image batch.
            tokens: Caption prefix token IDs.

        Returns:
            Logits with shape B,T,V.
        """
        return self.decoder(self.backbone(images), tokens)

    def forward_train(self, batch: dict) -> dict:
        """Encode images and compute aligned next-token training outputs.

        Args:
            batch: Image-caption batch containing images and tokens.

        Returns:
            Decoder logits, shifted targets and padding mask.
        """
        tokens = batch["tokens"]
        return {"logits": self(batch["images"], tokens[:, :-1]),
                "targets": tokens[:, 1:],
                "target_mask": tokens[:, 1:].ne(self.decoder.pad_token_id)}

    @torch.no_grad()
    def generate(self, images):
        """Generate captions from images using the model's decoder.

        Args:
            images: Normalized input images.

        Returns:
            Generated token sequences including BOS.
        """
        return self.decoder.generate(self.backbone(images))

    def optimizer_groups(self, learning_rate: float, backbone_lr: float) -> list[dict]:
        """Separate decoder and optional backbone learning rates.

        Args:
            learning_rate: Decoder learning rate.
            backbone_lr: Trainable backbone learning rate.

        Returns:
            Parameter groups, retaining legacy ordering for optimizer resume.
        """
        groups = [{"params": self.decoder.parameters(), "lr": learning_rate,
                   "base_lr": learning_rate, "min_lr": 1e-6}]
        if not self.backbone.is_frozen:
            groups.append({"params": self.backbone.parameters(), "lr": backbone_lr,
                           "base_lr": backbone_lr, "min_lr": 1e-7})
        return groups

    def parameter_counts(self) -> dict:
        """Summarize trainable decoder and backbone sizes.

        Returns:
            Parameter counts using the experiment's existing report schema.
        """
        return {"decoder_trainable": sum(p.numel() for p in self.decoder.parameters()),
                "encoder_trainable": sum(
                    (p.numel() for p in self.backbone.parameters() if p.requires_grad),
                ),
                "encoder_total": sum(p.numel() for p in self.backbone.parameters())}

    def experiment_metadata(self, options) -> dict:
        """Describe the assembled architecture and preserve legacy A provenance.

        Args:
            options: Experiment learning rates used in condition labels.

        Returns:
            Model configuration, source weights, transforms and parameter counts.
        """
        name = self.configuration["backbone_name"]
        trainable = self.configuration["train_backbone"]
        condition = {"image_size": self.configuration["image_size"],
                     "train_backbone": trainable,
                     "backbone_lr": options.backbone_lr if trainable else None}
        if not self.configuration["pretrained"]:
            initialization = f"random {name}; random caption decoder; no pretrained LM"
            overlap = "No pretrained backbone weights used"
        elif name == DEFAULT_BACKBONE:
            initialization = ("pretrained CLIP fine-tuning; random caption decoder; no pretrained LM"
                              if trainable else "pretrained frozen CLIP; random caption decoder; no pretrained LM")
            overlap = "CLIP web-training image overlap with COCO is unverified"
        else:
            condition["backbone"] = name
            policy = "fine-tuning" if trainable else "frozen"
            initialization = f"pretrained {name} {policy}; random caption decoder; no pretrained LM"
            overlap = "Pretraining provenance is recorded with the backbone; COCO image overlap not audited"
        return {"model_config": self.configuration, "condition": condition,
                "decoder": self.configuration["decoder"], "backbone": self.backbone_source,
                "transform": self.transform_config, "parameters": self.parameter_counts(),
                "initialization": initialization, "pretraining_overlap": overlap}

    def checkpoint_state(self) -> dict:
        """Avoid duplicating immutable pretrained backbone weights in frozen runs.

        Returns:
            Unified model state, omitting only reconstructible frozen weights.
        """
        weights = self.state_dict()
        if self.backbone.is_frozen and self.backbone_source.get("pretrained") is not False:
            return {key: value for key, value in weights.items() if not key.startswith("backbone.")}
        return weights

    def load_weights(self, checkpoint: dict) -> None:
        """Restore unified weights or migrate the previous split encoder/decoder format.

        Args:
            checkpoint: Loaded current or legacy training checkpoint.
        """
        expected_source = checkpoint.get("metadata", {}).get("backbone")
        if expected_source is not None and (
                expected_source["model"] != self.backbone_source["model"]
                or expected_source.get("pretrained", True) != self.backbone_source["pretrained"]):
            raise ValueError("Backbone source differs from the saved checkpoint")
        if checkpoint.get("format_version", 1) >= 2:
            weights = dict(checkpoint["model"])
        else:
            weights = {"decoder." + key: value for key, value in checkpoint["model"].items()}
            weights.update(
                {'backbone.' + key: value for key, value in checkpoint.get('encoder', {}).items()},
            )
        if not any(key.startswith("backbone.") for key in weights):
            if not self.backbone.is_frozen:
                raise ValueError("Trainable backbone weights are missing from the checkpoint")
            weights.update(
                {'backbone.' + key: value for key, value in self.backbone.state_dict().items()},
            )
        self.load_state_dict(weights)
