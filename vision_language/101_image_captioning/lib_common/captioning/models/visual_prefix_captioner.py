"""Image encoder + custom visual projector + standard causal LM."""

from collections.abc import Callable

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from .base import CaptionModel
from .blocks.backbone.timm_backbone import TimmBackbone
from .blocks.encoder.mlp_projector import MLPProjector
from .transformer_captioner import DEFAULT_BACKBONE


class VisualPrefixCaptioner(CaptionModel):
    """Condition a causal LM on projected image patches before the caption BOS."""

    default_tokenizer = "hf"

    def __init__(self, vocabulary_size: int, token_ids: dict,
                 backbone_name: str = DEFAULT_BACKBONE, image_size: int = 384,
                 train_backbone: bool = False, pretrained: bool = True,
                 backbone_kwargs: dict | None = None, lm_name: str = "facebook/opt-125m",
                 train_lm: bool = True, pretrained_lm: bool = True,
                 lm_config: dict | None = None, lm_lr: float = 3e-5,
                 projector_hidden_dim: int | None = None, projector_depth: int = 4,
                 max_length: int = 77,
                 backbone: nn.Module | None = None,
                 projector_factory: Callable[[int, int], nn.Module] | None = None):
        """Assemble the caption model using standard model factories and cache paths.

        Args:
            vocabulary_size: Complete LM tokenizer size including special tokens.
            token_ids: PAD/BOS/EOS IDs from the LM tokenizer.
            backbone_name: timm image model name.
            image_size: Downstream input resolution.
            train_backbone: Whether to update image encoder parameters.
            pretrained: Whether to use pretrained image weights.
            backbone_kwargs: Additional timm constructor options.
            lm_name: Transformers causal LM identifier.
            train_lm: Whether to update LM parameters.
            pretrained_lm: Load pretrained LM weights rather than random weights.
            lm_config: Explicit random-model configuration for controlled comparisons.
            lm_lr: LM learning rate, independent of the projector rate.
            projector_hidden_dim: Intermediate projector width.
            projector_depth: Number of affine projector layers.
            max_length: Caption token limit including BOS and EOS, excluding image tokens.
            backbone: Optional visual block injection for small CPU tests.
            projector_factory: Optional connector constructor used by derived models;
                receives image feature width and native LM embedding width.

        Raises:
            ValueError: Model or token configuration is inconsistent.
        """
        super().__init__()
        if max_length < 3 or lm_lr <= 0:
            raise ValueError("Caption length and LM learning rate must be positive")
        if pretrained_lm and lm_config is not None:
            raise ValueError("Explicit lm_config requires pretrained_lm=False")
        if set(token_ids) != {"pad_token_id", "bos_token_id", "eos_token_id"}:
            raise ValueError("Specify PAD/BOS/EOS IDs from the LM tokenizer")
        if any(not 0 <= value < vocabulary_size for value in token_ids.values()):
            raise ValueError("Special tokens must belong to the LM vocabulary")
        if token_ids["pad_token_id"] in (token_ids["bos_token_id"], token_ids["eos_token_id"]):
            raise ValueError("Padding must be distinct from BOS/EOS for caption loss")
        self.backbone = backbone if backbone is not None else TimmBackbone(
            backbone_name, image_size, train_backbone, pretrained, backbone_kwargs,
        )
        if pretrained_lm:
            # AMP controls compute precision; keep weights/AdamW moments in FP32.
            self.language_model = AutoModelForCausalLM.from_pretrained(lm_name, dtype=torch.float32)
        else:
            if lm_config is None:
                config = AutoConfig.from_pretrained(lm_name)
            else:
                settings = dict(lm_config)
                model_type = settings.pop("model_type")
                config = AutoConfig.for_model(model_type, **settings)
            self.language_model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
        self._lm_reconstructible = (pretrained_lm and vocabulary_size <=
                                    self.language_model.get_input_embeddings().num_embeddings)
        # Align unused/padded LM vocabulary rows and any appended dedicated PAD.
        if self.language_model.get_input_embeddings().num_embeddings != vocabulary_size:
            self.language_model.resize_token_embeddings(vocabulary_size)
        self.language_model.requires_grad_(train_lm)
        embedding_dim = self.language_model.get_input_embeddings().embedding_dim
        self.projector = (projector_factory(self.backbone.feature_dim, embedding_dim)
                          if projector_factory is not None else MLPProjector(
                              self.backbone.feature_dim, embedding_dim,
                              projector_hidden_dim, projector_depth,
                          ))
        self.transform, self.transform_config = self.backbone.transform, self.backbone.transform_config
        self.configuration = {
            "vocabulary_size": vocabulary_size, "token_ids": dict(token_ids),
            "backbone_name": backbone_name, "image_size": image_size,
            "train_backbone": train_backbone, "pretrained": pretrained,
            "backbone_kwargs": dict(backbone_kwargs or {}), "lm_name": lm_name,
            "train_lm": train_lm, "pretrained_lm": pretrained_lm,
            "lm_config": lm_config, "lm_lr": lm_lr,
            "projector_hidden_dim": projector_hidden_dim, "projector_depth": projector_depth,
            "max_length": max_length,
        }
        self.train(self.training)

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Resolve this model's settings and require the matching LM tokenizer.

        Args:
            options: Shared experiment command options.
            vocabulary_size: Complete pretrained tokenizer size.

        Returns:
            Serializable full-model constructor arguments.

        Raises:
            ValueError: The requested tokenizer is incompatible with the LM.
        """
        if options.tokenizer != "hf" or options.tokenizer_name != options.lm_name:
            raise ValueError("VisualPrefixCaptioner requires the selected LM's HF tokenizer")
        return {"vocabulary_size": vocabulary_size, "token_ids": options.token_ids,
                "backbone_name": options.backbone, "image_size": options.image_size,
                "train_backbone": options.train_backbone,
                "pretrained": options.pretrained_backbone,
                "backbone_kwargs": options.backbone_options, "lm_name": options.lm_name,
                "train_lm": options.train_lm, "pretrained_lm": options.pretrained_lm,
                "lm_lr": options.lm_lr, "projector_hidden_dim": options.projector_hidden_dim,
                "projector_depth": options.projector_depth,
                "max_length": options.max_length}

    def train(self, mode: bool = True):
        """Keep a frozen LM deterministic while retaining gradients to the projector.

        Args:
            mode: Requested training mode.

        Returns:
            This model with its frozen-block policies applied.
        """
        super().train(mode)
        if not self.configuration["train_lm"]:
            self.language_model.eval()
        return self

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Return next-token logits conditioned on visual patches and caption prefixes.

        Args:
            images: Normalized image batch.
            tokens: Right-padded caption prefix IDs including BOS.

        Returns:
            Caption-aligned logits B,T,V without visual-prefix positions.
        """
        return self._forward_from_prefix(self.projector(self.backbone(images)), tokens)

    def _prefix_context(self, prefix: torch.Tensor, initial_tokens: torch.Tensor | None = None):
        """Assemble visual context and optional initial-caption context.

        Args:
            prefix: Projected image features B,N,D.
            initial_tokens: Optional right-padded draft-caption IDs.

        Returns:
            Context embeddings and their attention mask.
        """
        mask = torch.ones(prefix.shape[:2], device=prefix.device, dtype=torch.bool)
        if initial_tokens is not None:
            prefix = torch.cat((prefix, self.language_model.get_input_embeddings()(initial_tokens)), dim=1)
            mask = torch.cat((mask, initial_tokens.ne(self.configuration["token_ids"]["pad_token_id"])), dim=1)
        return prefix, mask

    def _forward_from_prefix(self, prefix: torch.Tensor, tokens: torch.Tensor,
                             initial_tokens: torch.Tensor | None = None) -> torch.Tensor:
        """Predict caption targets while excluding all context positions from logits.

        Args:
            prefix: Visual context in LM embedding space.
            tokens: Teacher-forcing caption prefixes including BOS.
            initial_tokens: Optional draft used as context, never as a target.

        Returns:
            Next-token logits B,T,V for caption positions only.
        """
        context, context_mask = self._prefix_context(prefix, initial_tokens)
        text = self.language_model.get_input_embeddings()(tokens)
        text_mask = tokens.ne(self.configuration["token_ids"]["pad_token_id"])
        output = self.language_model(
            inputs_embeds=torch.cat((context, text), dim=1),
            attention_mask=torch.cat((context_mask, text_mask), dim=1),
            # Image/draft positions are context only; skip their full-vocabulary projection.
            logits_to_keep=tokens.shape[1], use_cache=False, return_dict=True,
        )
        return output.logits

    def forward_train(self, batch: dict) -> dict:
        """Shift caption targets and exclude padding from the common loss.

        Args:
            batch: Normalized images and right-padded caption tokens.

        Returns:
            Caption-aligned logits, shifted targets and their padding mask.
        """
        tokens = batch["tokens"]
        targets = tokens[:, 1:]
        return {"logits": self(batch["images"], tokens[:, :-1]), "targets": targets,
                "target_mask": targets.ne(self.configuration["token_ids"]["pad_token_id"])}

    @torch.no_grad()
    def generate(self, images: torch.Tensor) -> torch.Tensor:
        """Generate greedily using the standard LM's cached generation implementation.

        Args:
            images: Normalized image batch without reference captions.

        Returns:
            Caption token IDs including BOS and generated EOS/padding.

        Raises:
            RuntimeError: Model is not in evaluation mode.
        """
        if self.training:
            raise RuntimeError("Call eval() before generation")
        return self._generate_from_prefix(self.projector(self.backbone(images)))

    def _generate_from_prefix(self, prefix: torch.Tensor,
                              initial_tokens: torch.Tensor | None = None) -> torch.Tensor:
        """Run cached greedy decoding from visual and optional draft context.

        Args:
            prefix: Visual context in LM embedding space.
            initial_tokens: Optional draft caption, excluding any reference targets.

        Returns:
            Caption token IDs including BOS and generated EOS/padding.
        """
        context, mask = self._prefix_context(prefix, initial_tokens)
        ids = self.configuration["token_ids"]
        bos = torch.full((prefix.shape[0], 1), ids["bos_token_id"],
                         dtype=torch.long, device=prefix.device)
        embeddings = torch.cat((context, self.language_model.get_input_embeddings()(bos)), dim=1)
        mask = torch.cat((mask, torch.ones_like(bos, dtype=torch.bool)), dim=1)
        generated = self.language_model.generate(
            inputs_embeds=embeddings, attention_mask=mask,
            max_new_tokens=self.configuration["max_length"] - 1,
            do_sample=False, use_cache=True, **ids,
        )
        return torch.cat((bos, generated), dim=1)

    def optimizer_groups(self, learning_rate: float, backbone_lr: float) -> list[dict]:
        """Separate projector, optional LM and optional image-encoder learning rates.

        Args:
            learning_rate: Projector learning rate.
            backbone_lr: Image encoder learning rate.

        Returns:
            Nonempty trainable groups with scheduler and warmup settings.
        """
        projector_parameters = [p for p in self.projector.parameters() if p.requires_grad]
        groups = ([{"params": projector_parameters, "lr": learning_rate,
                    "base_lr": learning_rate, "min_lr": 1e-6}]
                  if projector_parameters else [])
        for module, enabled, rate in (
            (self.language_model, self.configuration["train_lm"], self.configuration["lm_lr"]),
            (self.backbone, self.configuration["train_backbone"], backbone_lr),
        ):
            if enabled:
                groups.append({"params": module.parameters(), "lr": rate,
                               "base_lr": rate, "min_lr": 1e-7})
        return groups

    def experiment_metadata(self, options) -> dict:
        """Record pretrained components and trainable counts for comparison tables.

        Args:
            options: Shared experiment options.

        Returns:
            Architecture, initialization, resource-independent conditions and counts.
        """
        result = super().experiment_metadata(options)
        result["condition"] = {
            "image_size": self.configuration["image_size"],
            "backbone": self.configuration["backbone_name"],
            "train_backbone": self.configuration["train_backbone"],
            "lm_name": self.configuration["lm_name"], "train_lm": self.configuration["train_lm"],
            "pretrained_lm": self.configuration["pretrained_lm"],
        }
        image_policy = "非凍結" if self.configuration["train_backbone"] else "凍結"
        lm_policy = "更新" if self.configuration["train_lm"] else "凍結"
        lm_initialization = "事前学習済み" if self.configuration["pretrained_lm"] else "ランダム初期化"
        result["condition"]["description"] = (
            f'{self.configuration["backbone_name"]}＋{self.configuration["lm_name"]}＋MLP prefix'
            f'（画像encoder{image_policy}、LM{lm_initialization}・{lm_policy}、{self.configuration["image_size"]}×'
            f'{self.configuration["image_size"]}。事前学習の利用範囲はmodel_config参照）'
        )
        result["language_model"] = {"model": self.configuration["lm_name"],
                                    "pretrained": self.configuration["pretrained_lm"],
                                    "revision": getattr(self.language_model.config, "_commit_hash", None)}
        result["backbone"] = {"model": self.configuration["backbone_name"],
                              "pretrained": self.configuration["pretrained"]}
        result["initialization"] = ("random MLP projector; " +
                                    ("pretrained causal LM" if self.configuration["pretrained_lm"]
                                     else "randomly initialized causal LM"))
        result["pretraining_overlap"] = "Pretrained image/LM overlap with COCO is unverified"
        return result

    def checkpoint_state(self) -> dict:
        """Omit only frozen pretrained blocks reconstructible from their standard source.

        Returns:
            Projector and all non-reconstructible model weights.
        """
        weights = dict(self.state_dict())
        for prefix, immutable in (
            ("backbone.", self.configuration["pretrained"] and not self.configuration["train_backbone"]),
            ("language_model.", self._lm_reconstructible and not self.configuration["train_lm"]),
        ):
            if immutable:
                weights = {key: value for key, value in weights.items() if not key.startswith(prefix)}
        return weights

    def load_weights(self, checkpoint: dict) -> None:
        """Restore weights, filling only omitted immutable pretrained blocks.

        Args:
            checkpoint: Serialized complete-model checkpoint.
        """
        saved = checkpoint.get("metadata", {}).get("model_config")
        if saved is not None and saved != self.configuration:
            raise ValueError("Checkpoint belongs to a different visual-prefix model")
        weights = dict(checkpoint["model"])
        for prefix, immutable in (
            ("backbone.", self.configuration["pretrained"] and not self.configuration["train_backbone"]),
            ("language_model.", self._lm_reconstructible and not self.configuration["train_lm"]),
        ):
            if immutable and not any(key.startswith(prefix) for key in weights):
                weights.update({key: value for key, value in self.state_dict().items()
                                if key.startswith(prefix)})
        self.load_state_dict(weights)
