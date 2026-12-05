"""SmallCap-style retrieval captioner with a frozen image encoder and configurable GPT-2."""

from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from .base import CaptionModel
from .blocks.attention.reduced_cross_attention import ReducedCrossAttention
from .blocks.backbone.clip_backbone import CLIPBackbone
from .. import ROOT
from ..data.io import sha256
from ..data.retrieval import CaptionIndex


class RetrievalCaptioner(CaptionModel):
    """Use train-only retrieved captions as text context, never prediction targets."""

    default_tokenizer = "hf"
    default_lm_name = "gpt2"
    default_train_lm = True
    default_train_backbone = False

    def __init__(self, vocabulary_size: int, token_ids: dict, prompt_tokens: dict,
                 tokenizer_config: dict, clip_name: str = "openai/clip-vit-base-patch32",
                 image_size: int = 384, lm_name: str = "gpt2", reduction: int = 4,
                 retrieval_k: int = 4, retrieval_caption_length: int = 25,
                 index_path: str | None = None, index_sha256: str | None = None,
                 max_length: int = 40, pretrained_lm: bool = True,
                 lm_config: dict | None = None, pretrained_clip: bool = True,
                 clip_config: dict | None = None, backbone: nn.Module | None = None,
                 index: CaptionIndex | None = None, train_lm: bool = False):
        """Assemble a frozen image encoder, a language decoder and reduced cross-attention.

        Args:
            vocabulary_size: Complete native tokenizer vocabulary including PAD.
            token_ids: Distinct PAD and native BOS/EOS IDs.
            prompt_tokens: Tokenized start, separator, end and no_retrieval strings.
            tokenizer_config: Shared tokenizer identity, also checked against the index.
            clip_name: Standard dual-encoder checkpoint identifier.
            image_size: Input resolution with interpolated CLIP position embeddings.
            lm_name: Standard GPT-2 checkpoint identifier.
            reduction: Cross-attention channel reduction per head.
            retrieval_k: Caption neighbors; zero selects the no-retrieval control.
            retrieval_caption_length: Maximum tokens from each retrieved caption.
            index_path: Repository-relative shared index path.
            index_sha256: Expected shared index hash for exact reconstruction.
            max_length: Generated caption limit including BOS/EOS.
            pretrained_lm: Load native GPT-2 pretrained weights.
            lm_config: Explicit random GPT-2 configuration for CPU tests.
            pretrained_clip: Load native CLIP pretrained weights.
            clip_config: Explicit random CLIP configuration for CPU tests.
            backbone: Optional visual block for CPU tests.
            index: Optional in-memory retrieval fixture for CPU tests.
            train_lm: Update the language decoder, required for scratch language learning.

        Raises:
            ValueError: Tokens, model type, context length or retrieval identity differs.
        """
        super().__init__()
        if (retrieval_k < 0 or retrieval_caption_length < 1 or max_length < 3
                or set(token_ids) != {"pad_token_id", "bos_token_id", "eos_token_id"}
                or any(not 0 <= i < vocabulary_size for i in token_ids.values())
                or token_ids["pad_token_id"] in (token_ids["bos_token_id"], token_ids["eos_token_id"])):
            raise ValueError("Invalid caption length, retrieval count or special tokens")
        if set(prompt_tokens) != {"start", "separator", "end", "no_retrieval"} or any(
            not values or any(not 0 <= i < vocabulary_size for i in values)
            for values in prompt_tokens.values()
        ):
            raise ValueError("Supply nonempty native LM token sequences for every prompt part")
        if pretrained_lm and lm_config is not None:
            raise ValueError("Explicit lm_config requires pretrained_lm=False")
        if index_path is not None:
            path = (ROOT / index_path).resolve()
            index_path = path.relative_to(ROOT).as_posix()
            # Validate the complete training split before constructing large model blocks.
            self.index = CaptionIndex.load(Path(index_path), clip_name, tokenizer_config,
                                           index_sha256) if retrieval_k else None
            index_sha256 = sha256(path)
        else:
            self.index = index
        if retrieval_k and self.index is None:
            raise ValueError("Retrieval requires --retrieval-index; use --retrieval-k 0 for the control")
        if self.index is not None and (self.index.metadata["clip_name"] != clip_name
                                      or self.index.metadata["tokenizer"] != tokenizer_config):
            raise ValueError("Index CLIP/tokenizer identity differs from the caption model")
        if self.index is not None and any(
            any(i >= vocabulary_size for i in row["token_ids"]) for row in self.index.records
        ):
            raise ValueError("Caption index contains tokens outside the LM vocabulary")
        if (self.index is not None and self.index.metadata.get("embedding_modality") == "image"
                and self.index.metadata["image_size"] != image_size):
            raise ValueError("Image retrieval index resolution differs from query resolution")
        self.backbone = backbone if backbone is not None else CLIPBackbone(
            clip_name, image_size, pretrained_clip, clip_config,
        )
        self.backbone.requires_grad_(False)
        if pretrained_lm:
            self.language_model = AutoModelForCausalLM.from_pretrained(lm_name, dtype=torch.float32)
        else:
            if lm_config is None:
                config = AutoConfig.from_pretrained(lm_name)
            else:
                settings = dict(lm_config)
                config = AutoConfig.for_model(settings.pop("model_type"), **settings)
            self.language_model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
        config = self.language_model.config
        if config.model_type != "gpt2" or config.add_cross_attention:
            raise ValueError("Retrieval captioning requires a native GPT-2 model without existing cross-attention")
        native_size = self.language_model.get_input_embeddings().num_embeddings
        if vocabulary_size < native_size:
            raise ValueError("Retrieval captioning retains the complete native LM vocabulary")
        if vocabulary_size != native_size:
            self.language_model.resize_token_embeddings(vocabulary_size, mean_resizing=False)
            # The only appended row is PAD. Keep reconstruction deterministic and frozen.
            with torch.no_grad():
                self.language_model.get_input_embeddings().weight[native_size:].zero_()
        self.language_model.requires_grad_(train_lm)
        config.add_cross_attention = True
        for block in self.language_model.transformer.h:
            block.crossattention = ReducedCrossAttention(
                config.n_embd, self.backbone.feature_dim, config.n_head, reduction, config.attn_pdrop,
            )
            block.ln_cross_attn = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        context = (len(prompt_tokens["start"]) + retrieval_k * retrieval_caption_length
                   + max(0, retrieval_k - 1) * len(prompt_tokens["separator"])
                   + len(prompt_tokens["end"]) if retrieval_k else len(prompt_tokens["no_retrieval"]))
        if context + max_length - 1 > config.n_positions:
            raise ValueError("Retrieval prompt and caption exceed the GPT-2 context window")
        self.transform, self.transform_config = self.backbone.transform, self.backbone.transform_config
        self.configuration = {
            "vocabulary_size": vocabulary_size, "token_ids": dict(token_ids),
            "prompt_tokens": prompt_tokens, "tokenizer_config": tokenizer_config,
            "clip_name": clip_name, "image_size": image_size, "lm_name": lm_name,
            "reduction": reduction, "retrieval_k": retrieval_k,
            "retrieval_caption_length": retrieval_caption_length,
            "index_path": index_path, "index_sha256": index_sha256, "max_length": max_length,
            "pretrained_lm": pretrained_lm, "lm_config": lm_config,
            "pretrained_clip": pretrained_clip, "clip_config": clip_config,
            "train_lm": train_lm,
        }
        self.train(self.training)

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Resolve prompt IDs using the trainer's existing native tokenizer.

        Args:
            options: Shared experiment arguments with tokenizer_instance.
            vocabulary_size: Complete native vocabulary size.

        Returns:
            Serializable constructor settings.

        Raises:
            ValueError: Native tokenizer or frozen-block policies are not selected.
        """
        if (options.tokenizer != "hf" or options.tokenizer_name != options.lm_name
                or options.train_backbone):
            raise ValueError("Retrieval captioning requires its LM's HF tokenizer and frozen image encoder")
        if not options.pretrained_lm and not options.train_lm:
            raise ValueError("Scratch language weights must be trainable")
        tokenizer = options.tokenizer_instance
        prompt = {"start": "Similar images show:\n", "separator": "\n\n",
                  "end": "\n\nThis image shows ", "no_retrieval": "This image shows "}
        return {"vocabulary_size": vocabulary_size, "token_ids": options.token_ids,
                "prompt_tokens": {key: tokenizer.backend.encode(value, add_special_tokens=False)
                                  for key, value in prompt.items()},
                "tokenizer_config": tokenizer.configuration, "clip_name": options.clip_name,
                "image_size": options.image_size, "lm_name": options.lm_name,
                "reduction": options.cross_attention_reduction,
                "retrieval_k": options.retrieval_k,
                "retrieval_caption_length": options.retrieval_caption_length,
                "index_path": str(options.retrieval_index) if options.retrieval_index else None,
                "max_length": options.max_length, "pretrained_lm": options.pretrained_lm,
                "pretrained_clip": options.pretrained_backbone, "train_lm": options.train_lm}

    def train(self, mode: bool = True):
        """Apply the chosen language update policy while keeping the image encoder frozen.

        Args:
            mode: Requested adapter training mode.

        Returns:
            This model with deterministic frozen components.
        """
        super().train(mode)
        self.backbone.eval()
        self.language_model.train(mode if self.configuration["train_lm"] else False)
        for block in self.language_model.transformer.h:
            block.crossattention.train(mode)
            block.ln_cross_attn.train(mode)
        return self

    def _prompt(self, queries: torch.Tensor, image_ids=None,
                neighbors=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Build left-padded retrieved-caption context without reference targets.

        Args:
            queries: CLIP image embeddings.
            image_ids: Query IDs for self-caption exclusion.
            neighbors: Optional already-ranked LM caption IDs shared with visual prompting.

        Returns:
            Native prompt IDs and the matching attention mask.
        """
        config = self.configuration
        parts = config["prompt_tokens"]
        if neighbors is None and config["retrieval_k"]:
            neighbors = self.index.search(queries, config["retrieval_k"], image_ids)
        rows = []
        for i in range(len(queries)):
            row = list(parts["start"] if neighbors is not None else parts["no_retrieval"])
            if neighbors is not None:
                for j, caption in enumerate(neighbors[i]):
                    if j:
                        row.extend(parts["separator"])
                    row.extend(caption[:config["retrieval_caption_length"]])
                row.extend(parts["end"])
            rows.append(row)
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), config["token_ids"]["pad_token_id"],
                         dtype=torch.long, device=queries.device)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, -len(row):] = torch.tensor(row, device=ids.device)
            mask[i, -len(row):] = 1
        return ids, mask

    def _prepare_context(self, images: torch.Tensor, image_ids=None):
        """Encode one image batch and build its shared decoder context.

        Args:
            images: Normalized input images.
            image_ids: Optional query IDs for same-image exclusion.

        Returns:
            Visual features, text prompt IDs and prompt attention mask.
        """
        visual, queries = self.backbone.encode_images(images)
        prompt, mask = self._prompt(queries, image_ids)
        return visual, prompt, mask

    def forward_train(self, batch: dict) -> dict:
        """Predict target caption tokens from the final prompt token onward.

        Args:
            batch: Images, native caption tokens and query image IDs.

        Returns:
            Caption-only next-token logits, targets and padding mask.

        Raises:
            ValueError: Retrieval training omits query image IDs.
        """
        if self.configuration["retrieval_k"] and "image_ids" not in batch:
            raise ValueError("Retrieval training requires image IDs to exclude self captions")
        visual, prompt, mask = self._prepare_context(batch["images"], batch.get("image_ids"))
        tokens = batch["tokens"]
        pad = self.configuration["token_ids"]["pad_token_id"]
        inputs = torch.cat((prompt, tokens[:, 1:-1]), dim=1)
        mask = torch.cat((mask, tokens[:, 1:-1].ne(pad)), dim=1)
        output = self.language_model(
            input_ids=inputs, attention_mask=mask,
            position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
            encoder_hidden_states=visual, use_cache=False,
            logits_to_keep=tokens.shape[1] - 1,
        )
        return {"logits": output.logits, "targets": tokens[:, 1:],
                "target_mask": tokens[:, 1:].ne(pad)}

    @torch.no_grad()
    def generate(self, images: torch.Tensor, image_ids=None) -> torch.Tensor:
        """Decode captions with the standard GPT-2 self-attention KV cache.

        Args:
            images: Normalized images without reference captions.
            image_ids: Optional IDs for self-caption exclusion during generation.

        Returns:
            Caption IDs with synthetic BOS and generated EOS, excluding prompt tokens.

        Raises:
            RuntimeError: Generation is requested in training mode.
        """
        if self.training:
            raise RuntimeError("Call eval() before generation")
        visual, prompt, mask = self._prepare_context(images, image_ids)
        ids = self.configuration["token_ids"]
        output = self.language_model.generate(
            input_ids=prompt, attention_mask=mask, encoder_hidden_states=visual,
            max_new_tokens=self.configuration["max_length"] - 1,
            do_sample=False, use_cache=True, **ids,
        )
        bos = torch.full((len(images), 1), ids["bos_token_id"], dtype=torch.long, device=images.device)
        return torch.cat((bos, output[:, prompt.shape[1]:]), dim=1)

    def generate_batch(self, images: torch.Tensor, image_ids=None) -> torch.Tensor:
        """Pass query identities through the shared inference interface.

        Args:
            images: Normalized image batch.
            image_ids: Query IDs for retrieval exclusion.

        Returns:
            Generated caption IDs.
        """
        return self.generate(images, image_ids)

    def optimizer_groups(self, learning_rate: float, backbone_lr: float) -> list[dict]:
        """Expose the selected language and attention parameters to the shared optimizer.

        Args:
            learning_rate: Adapter learning rate.
            backbone_lr: Unused because CLIP is frozen.

        Returns:
            One group containing all trainable decoder and attention parameters.
        """
        return [{"params": [p for p in self.parameters() if p.requires_grad],
                 "lr": learning_rate, "base_lr": learning_rate, "min_lr": 1e-6}]

    def experiment_metadata(self, options) -> dict:
        """Describe frozen sources and retrieval conditions for comparison tables.

        Args:
            options: Common experiment options.

        Returns:
            Architecture, index identity and pretrained-data overlap annotation.
        """
        result = super().experiment_metadata(options)
        config = self.configuration
        language_init = "事前学習済み" if config["pretrained_lm"] else "ランダム初期化"
        language_policy = "更新" if config["train_lm"] else "凍結"
        result["condition"] = {"description": (
            f'CLIP画像encoder凍結＋GPT-2 {language_init}・{language_policy}＋縮小cross-attention'
            f'（train検索k={config["retrieval_k"]}、{config["image_size"]}px）'),
            "image_size": config["image_size"], "train_backbone": False,
            "train_lm": config["train_lm"], "pretrained_lm": config["pretrained_lm"]}
        result["pretraining_overlap"] = "Pretrained image encoder overlap with COCO is unverified"
        result["retrieval"] = self.index.metadata if self.index is not None else None
        return result

    def _immutable_key(self, key: str) -> bool:
        """Identify only pretrained weights reconstructible from standard sources.

        Args:
            key: State dictionary key.

        Returns:
            Whether this weight can be omitted from an adapter checkpoint.
        """
        return ((self.configuration["pretrained_clip"] and key.startswith("backbone."))
                or (self.configuration["pretrained_lm"] and not self.configuration["train_lm"]
                    and key.startswith("language_model.")
                    and ".crossattention." not in key and ".ln_cross_attn." not in key))

    def checkpoint_state(self) -> dict:
        """Save adapters and random controls without duplicating immutable models/index.

        Returns:
            Weights required for exact reconstruction.
        """
        return {key: value for key, value in self.state_dict().items() if not self._immutable_key(key)}

    def load_weights(self, checkpoint: dict) -> None:
        """Restore adapters strictly and reconstruct omitted frozen pretrained weights.

        Args:
            checkpoint: Shared checkpoint dictionary.

        Raises:
            ValueError: The saved complete-model configuration differs.
        """
        saved = checkpoint.get("metadata", {}).get("model_config")
        if saved is not None and saved != self.configuration:
            raise ValueError("Checkpoint belongs to a different retrieval model/index")
        weights = {key: value for key, value in self.state_dict().items() if self._immutable_key(key)}
        weights.update(checkpoint["model"])
        self.load_state_dict(weights)
