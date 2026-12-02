"""Two-pass captioning with a shared LM and a caption-conditioned SeR-Connector."""

import torch

from .visual_prefix_captioner import VisualPrefixCaptioner
from .blocks.encoder.ser_connector import SeRConnector


class SelfRefiningCaptioner(VisualPrefixCaptioner):
    """Generate an initial caption, then revisit multi-level visual evidence."""

    requires_initial_captions = True
    requires_initial_checkpoint = True

    def __init__(self, feature_layers: list[int] | tuple[int, ...] = (5, 8, 11),
                 connector_dim: int = 768, connector_heads: int = 8,
                 connector_layers: int = 2, connector_dropout: float = 0.1,
                 max_visual_tokens: int = 1024,
                 **captioner_options):
        """Extend B with a dedicated connector while sharing encoder and LM weights.

        Args:
            feature_layers: Sorted zero-based ViT block indices for refinement.
            connector_dim: Hidden width of the refinement connector.
            connector_heads: Bidirectional self-attention heads.
            connector_layers: Refinement transformer blocks.
            connector_dropout: Refinement transformer dropout.
            max_visual_tokens: Maximum image patch positions in the connector.
            captioner_options: Complete B-model constructor options.

        Raises:
            ValueError: The requested layer indices or backbone are incompatible.
        """
        super().__init__(**captioner_options)
        indices = list(feature_layers)
        if not indices or indices != sorted(set(indices)) or min(indices) < 0:
            raise ValueError("feature_layers must be sorted unique nonnegative indices")
        if not hasattr(self.backbone, "forward_multilevel"):
            raise ValueError("Refinement requires a multi-level image backbone")
        embedding_dim = self.language_model.get_input_embeddings().embedding_dim
        self.ser_connector = SeRConnector(
            self.backbone.feature_dim, embedding_dim, len(indices), dim=connector_dim,
            heads=connector_heads, layers=connector_layers,
            max_visual_tokens=max_visual_tokens, max_text_tokens=self.configuration["max_length"],
            dropout=connector_dropout,
        )
        self.projector.requires_grad_(False)
        self.configuration.update({
            "feature_layers": indices, "connector_dim": connector_dim,
            "connector_heads": connector_heads, "connector_layers": connector_layers,
            "connector_dropout": connector_dropout, "max_visual_tokens": max_visual_tokens,
        })
        self._backbone_reconstructible = self.configuration["pretrained"]

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Resolve B settings plus the explicit refinement architecture.

        Args:
            options: Shared experiment command options.
            vocabulary_size: Complete LM tokenizer size.

        Returns:
            Serializable full-model constructor settings.
        """
        config = super().training_config(options, vocabulary_size)
        for name in ("feature_layers", "connector_dim", "connector_heads", "connector_layers",
                     "connector_dropout", "max_visual_tokens"):
            config[name] = getattr(options, name)
        return config

    def _refinement_prefix(self, features: list[torch.Tensor], initial_tokens: torch.Tensor):
        """Condition visual fusion on draft embeddings from the shared LM.

        Args:
            features: Multi-level image patch features.
            initial_tokens: Initial/pseudo-initial caption token IDs.

        Returns:
            Caption-conditioned visual prefix in LM embedding space.
        """
        embeddings = self.language_model.get_input_embeddings()(initial_tokens)
        mask = initial_tokens.ne(self.configuration["token_ids"]["pad_token_id"])
        return self.ser_connector(features, embeddings, mask)

    def forward(self, images: torch.Tensor, tokens: torch.Tensor,
                initial_tokens: torch.Tensor) -> torch.Tensor:
        """Predict corrected caption tokens from images and an explicit draft.

        Args:
            images: Normalized image batch.
            tokens: Correct-caption teacher-forcing prefixes, including BOS.
            initial_tokens: Independently supplied pseudo-initial captions.

        Returns:
            Caption-only next-token logits B,T,V, excluding image and draft context.
        """
        _, features = self.backbone.forward_multilevel(images, self.configuration["feature_layers"])
        prefix = self._refinement_prefix(features, initial_tokens)
        return self._forward_from_prefix(prefix, tokens, initial_tokens)

    def forward_train(self, batch: dict) -> dict:
        """Supervise corrected caption tokens without supervising the draft/prefix.

        Args:
            batch: Images, target tokens and separately supplied initial_tokens.

        Returns:
            Correct-caption logits, shifted targets and their padding mask.

        Raises:
            ValueError: Refinement training has no explicit pseudo-initial captions.
        """
        if "initial_tokens" not in batch:
            raise ValueError("Refinement training requires explicit initial_tokens")
        targets = batch["tokens"][:, 1:]
        return {"logits": self(batch["images"], batch["tokens"][:, :-1], batch["initial_tokens"]),
                "targets": targets,
                "target_mask": targets.ne(self.configuration["token_ids"]["pad_token_id"])}

    @torch.no_grad()
    def generate(self, images: torch.Tensor) -> torch.Tensor:
        """Run both generation passes from images alone, reusing one encoder pass.

        Args:
            images: Normalized images; no draft or reference captions are accepted.

        Returns:
            Refined caption token IDs including BOS/EOS.

        Raises:
            RuntimeError: The model is not in evaluation mode.
        """
        if self.training:
            raise RuntimeError("Call eval() before generation")
        final, features = self.backbone.forward_multilevel(images, self.configuration["feature_layers"])
        initial = self._generate_from_prefix(self.projector(final))
        prefix = self._refinement_prefix(features, initial)
        return self._generate_from_prefix(prefix, initial)

    def optimizer_groups(self, learning_rate: float, backbone_lr: float) -> list[dict]:
        """Add refinement parameters to the existing B optimizer groups.

        Args:
            learning_rate: Refinement connector/projector learning rate.
            backbone_lr: Optional image encoder learning rate.

        Returns:
            Each trainable parameter exactly once, with component learning rates.
        """
        return [{"params": self.ser_connector.parameters(), "lr": learning_rate,
                 "base_lr": learning_rate, "min_lr": 1e-6},
                *super().optimizer_groups(learning_rate, backbone_lr)]

    def experiment_metadata(self, options) -> dict:
        """Describe the shared-LM refinement architecture and input-layer choice.

        Args:
            options: Shared experiment options.

        Returns:
            Common model metadata plus refinement conditions.
        """
        result = super().experiment_metadata(options)
        result["condition"].update({"refinement": "multimodal_self_refinement",
                                    "feature_layers": self.configuration["feature_layers"]})
        result["condition"]["description"] += "、SeR-Connectorによる2段階生成"
        return result

    def initialize_from_checkpoint(self, checkpoint: dict) -> None:
        """Warm-start encoder, initial projector and LM from a compatible trained B.

        Args:
            checkpoint: B checkpoint with full-model configuration and weights.

        Raises:
            ValueError: The source is not B, is incompatible, or lacks non-immutable weights.
        """
        metadata = checkpoint["metadata"]
        if metadata["candidate"] not in ("B", "visual_prefix_captioner"):
            raise ValueError("C stage two must be initialized from a B checkpoint")
        source = metadata["model_config"]
        architecture = ("vocabulary_size", "token_ids", "backbone_name", "backbone_kwargs",
                        "image_size", "lm_name", "lm_config", "projector_hidden_dim", "projector_depth")
        if any(source[name] != self.configuration[name] for name in architecture):
            raise ValueError("B and C must share the initial captioner architecture/tokenizer")
        current = self.state_dict()
        base_keys = {name for name in current if not name.startswith("ser_connector.")}
        weights = checkpoint["model"]
        if set(weights) - base_keys:
            raise ValueError("Unexpected non-B weights in initialization checkpoint")
        allowed_missing = set()
        for prefix, immutable in (
            ("backbone.", source["pretrained"] and not source["train_backbone"]
             and self.configuration["pretrained"]),
            ("language_model.", source["pretrained_lm"] and not source["train_lm"]
             and self._lm_reconstructible),
        ):
            if immutable and not any(key.startswith(prefix) for key in weights):
                allowed_missing.update(key for key in base_keys if key.startswith(prefix))
        if base_keys - set(weights) - allowed_missing:
            raise ValueError("B checkpoint is missing weights needed for initialization")
        current.update(weights)
        self.load_state_dict(current)
        # A fine-tuned B backbone must never be replaced by its original pretrained source.
        self._backbone_reconstructible = source["pretrained"] and not source["train_backbone"]

    def checkpoint_state(self) -> dict:
        """Keep the adapted LM and omit only an unchanged frozen pretrained backbone.

        Returns:
            Complete refinement weights, including the trained B language model.
        """
        weights = dict(self.state_dict())
        if self._backbone_reconstructible and not self.configuration["train_backbone"]:
            weights = {key: value for key, value in weights.items() if not key.startswith("backbone.")}
        return weights

    def load_weights(self, checkpoint: dict) -> None:
        """Restore C weights without dropping adapted LM or image encoder weights.

        Args:
            checkpoint: Saved C model state and metadata.

        Raises:
            ValueError: The saved architecture does not match this C model.
        """
        source = checkpoint.get("metadata", {}).get("model_config")
        if source is not None and source != self.configuration:
            raise ValueError("Checkpoint belongs to a different refinement model")
        weights = dict(checkpoint["model"])
        if any(key.startswith("backbone.") for key in weights):
            self._backbone_reconstructible = False
        elif self._backbone_reconstructible and not self.configuration["train_backbone"]:
            weights.update({key: value for key, value in self.state_dict().items()
                            if key.startswith("backbone.")})
        self.load_state_dict(weights)
