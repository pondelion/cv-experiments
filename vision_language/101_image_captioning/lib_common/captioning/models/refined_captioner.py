"""A's caption decoder with RFI-inspired refinement inside the visual backbone."""

from .transformer_captioner import TransformerCaptioner, DEFAULT_BACKBONE
from .blocks.backbone.refined_vit import RefinedViTBackbone


class RefinedCaptioner(TransformerCaptioner):
    """Compare staged visual token compression while keeping A's caption decoder."""

    def __init__(self, decoder: dict, backbone_name: str = DEFAULT_BACKBONE,
                 image_size: int = 384, train_backbone: bool = True,
                 pretrained: bool = True, backbone_kwargs: dict | None = None,
                 token_ids: dict | None = None, rfi_stages: list[int] | None = None,
                 rfi_keep_ratio: float = 0.7, rfi_scorer_dim: int = 128,
                 rfi_enabled: bool = True):
        """Assemble the same native ViT and caption decoder plus refinement modules.

        Args:
            decoder: A's autoregressive caption decoder dimensions.
            backbone_name: Native timm ViT identifier.
            image_size: Input resolution.
            train_backbone: Update original ViT weights in addition to refinement modules.
            pretrained: Use standard timm pretrained image weights.
            backbone_kwargs: Additional timm constructor options.
            token_ids: Optional distinct PAD/BOS/EOS IDs.
            rfi_stages: Zero-based ViT blocks after which to refine the sequence.
            rfi_keep_ratio: Candidate retention fraction at each stage.
            rfi_scorer_dim: Scoring MLP hidden width.
            rfi_enabled: Disable refinement for baseline equivalence checks.
        """
        backbone = RefinedViTBackbone(backbone_name, image_size, train_backbone, pretrained,
                                      backbone_kwargs, rfi_stages, rfi_keep_ratio,
                                      rfi_scorer_dim, rfi_enabled)
        super().__init__(decoder, backbone_name, image_size, train_backbone, pretrained,
                         backbone_kwargs, backbone=backbone, token_ids=token_ids)
        self.configuration.update(rfi_stages=backbone.stages, rfi_keep_ratio=rfi_keep_ratio,
                                  rfi_scorer_dim=rfi_scorer_dim, rfi_enabled=rfi_enabled)

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Extend A's settings with staged visual refinement options.

        Args:
            options: Common experiment CLI options.
            vocabulary_size: Selected training tokenizer vocabulary size.

        Returns:
            Complete model constructor configuration.
        """
        config = super().training_config(options, vocabulary_size)
        config.update(rfi_stages=options.rfi_stages, rfi_keep_ratio=options.rfi_keep_ratio,
                      rfi_scorer_dim=options.rfi_scorer_dim, rfi_enabled=options.rfi_enabled)
        return config

    def optimizer_groups(self, learning_rate: float, backbone_lr: float) -> list[dict]:
        """Train refinement at the decoder rate and original ViT at its own rate.

        Args:
            learning_rate: New refinement and caption decoder learning rate.
            backbone_lr: Original ViT fine-tuning rate.

        Returns:
            Nonoverlapping trainable parameter groups.
        """
        parameters = list(self.decoder.parameters())
        if self.configuration["rfi_enabled"]:
            parameters += list(self.backbone.refinements.parameters())
        groups = [{"params": parameters, "lr": learning_rate, "base_lr": learning_rate, "min_lr": 1e-6}]
        if not self.backbone.is_frozen:
            groups.append({"params": self.backbone.encoder.parameters(), "lr": backbone_lr,
                           "base_lr": backbone_lr, "min_lr": 1e-7})
        return groups

    def experiment_metadata(self, options) -> dict:
        """Record the derived compression policy and unperformed weak pretraining.

        Args:
            options: Shared experiment arguments.

        Returns:
            Complete settings, source provenance and parameter counts.
        """
        result = super().experiment_metadata(options)
        config = self.configuration
        result["condition"]["description"] = (
            f'{config["backbone_name"]}＋RFI系token refinement＋A decoder（'
            f'段階={config["rfi_stages"]}、保持率={config["rfi_keep_ratio"]:g}、'
            f'画像encoder{"非凍結" if config["train_backbone"] else "凍結"}）'
        )
        result["rfi"] = {"reference": "doi:10.1016/j.neunet.2025.107759",
                         "scorer_training": "random initialization; caption loss through weighted fusion",
                         "weak_supervised_pretraining": False,
                         "insertion_visibility": "read-only within stage; usable as a key from next stage"}
        result["parameters"]["refinement_trainable"] = sum(
            p.numel() for p in self.backbone.refinements.parameters() if p.requires_grad)
        return result

    def checkpoint_state(self) -> dict:
        """Retain trainable refinement weights even with a frozen pretrained ViT.

        Returns:
            All non-reconstructible weights without duplicating immutable ViT parameters.
        """
        weights = dict(self.state_dict())
        if self.configuration["pretrained"] and self.backbone.is_frozen:
            weights = {key: value for key, value in weights.items() if not key.startswith("backbone.encoder.")}
        return weights

    def load_weights(self, checkpoint: dict) -> None:
        """Strictly restore refinement and decoder; reconstruct only immutable ViT weights.

        Args:
            checkpoint: Shared-format model checkpoint.

        Raises:
            ValueError: Saved model configuration differs.
        """
        saved = checkpoint.get("metadata", {}).get("model_config")
        if saved is not None and saved != self.configuration:
            raise ValueError("Checkpoint belongs to a different refinement configuration")
        weights = dict(checkpoint["model"])
        if self.configuration["pretrained"] and self.backbone.is_frozen:
            for key, value in self.state_dict().items():
                if key.startswith("backbone.encoder."):
                    weights.setdefault(key, value)
        self.load_state_dict(weights)
