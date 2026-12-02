"""ViPCap-style caption model sharing retrieval and decoding with the D0 baseline."""

import torch

from .retrieval_captioner import RetrievalCaptioner
from .blocks.backbone.clip_backbone import CLIPTextEncoder
from .blocks.encoder.visual_prompt import VisualPrompt


class VisualPromptCaptioner(RetrievalCaptioner):
    """Add learned retrieval-text visual prompts to a frozen CLIP/GPT-2 captioner."""

    def __init__(self, vip_samples: int = 200, vip_alpha: float = 5.0,
                 vip_hidden_dim: int | None = None, vip_heads: int = 12,
                 vip_dropout: float = 0.1, vip_evaluation_seed: int = 42,
                 clip_text_config: dict | None = None, clip_tokenizer=None, **caption_config):
        """Assemble a D0 captioner plus a frozen text tower and trainable ViP module.

        Args:
            vip_samples: Gaussian candidate count M for patch matching.
            vip_alpha: Scale of the learned Gaussian mean offset.
            vip_hidden_dim: Distribution MLP width; fusion feed-forward width is four times this.
            vip_heads: Visual fusion attention head count.
            vip_dropout: Visual fusion dropout probability.
            vip_evaluation_seed: Fixed Monte Carlo seed for comparable repeated evaluation.
            clip_text_config: Explicit random CLIPTextConfig for CPU controls.
            clip_tokenizer: Optional local CLIP tokenizer for download-free CPU tests.
            caption_config: Complete RetrievalCaptioner constructor arguments, including
                the shared index, CLIP/GPT-2 sources and native LM tokenizer identity.

        Raises:
            ValueError: Caption retrieval is disabled or image/text CLIP widths differ.
        """
        if caption_config.get("retrieval_k", 4) < 1:
            raise ValueError("D requires retrieved captions for its visual prompt")
        super().__init__(**caption_config)
        self.text_encoder = CLIPTextEncoder(
            self.configuration["clip_name"], self.configuration["pretrained_clip"],
            clip_text_config, tokenizer=clip_tokenizer,
        )
        if self.text_encoder.feature_dim != self.backbone.retrieval_dim:
            raise ValueError("CLIP image and text projection dimensions must match")
        self.visual_prompt = VisualPrompt(
            self.text_encoder.feature_dim, self.backbone.feature_dim,
            samples=vip_samples, alpha=vip_alpha, hidden_dim=vip_hidden_dim,
            heads=vip_heads, reduction=self.configuration["reduction"],
            dropout=vip_dropout, evaluation_seed=vip_evaluation_seed,
        )
        self.configuration.update({
            "vip_samples": vip_samples, "vip_alpha": vip_alpha, "vip_hidden_dim": vip_hidden_dim,
            "vip_heads": vip_heads, "vip_dropout": vip_dropout,
            "vip_evaluation_seed": vip_evaluation_seed, "clip_text_config": clip_text_config,
        })

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Extend D0's native tokenizer, prompt and frozen-model configuration.

        Args:
            options: Common CLI training arguments.
            vocabulary_size: Complete GPT-2 vocabulary size including distinct PAD.

        Returns:
            Complete serializable ViPCap-derived constructor settings.
        """
        config = super().training_config(options, vocabulary_size)
        config.update(vip_samples=options.vip_samples, vip_alpha=options.vip_alpha,
                      vip_hidden_dim=options.vip_hidden_dim, vip_heads=options.vip_heads,
                      vip_dropout=options.vip_dropout, vip_evaluation_seed=options.vip_evaluation_seed)
        return config

    def _prepare_context(self, images: torch.Tensor, image_ids=None):
        """Reuse one retrieval result for both GPT-2 prompts and CLIP visual prompting.

        Args:
            images: Normalized images without any reference captions.
            image_ids: Query identities used to exclude every self-image caption.

        Returns:
            Refined visual tokens, native text prompt IDs and text attention mask.
        """
        visual, queries = self.backbone.encode_images(images)
        records = self.index.search_records(queries, self.configuration["retrieval_k"], image_ids)
        neighbors = [[row["token_ids"] for row in group] for group in records]
        prompt, mask = self._prompt(queries, image_ids, neighbors=neighbors)
        joined = [" ".join(row["caption"] for row in group) for group in records]
        text = self.text_encoder(joined)
        # Refine spatial patches only; retain D0's CLS token and decoder token count.
        patches = self.visual_prompt(visual[:, 1:], text)
        return torch.cat((visual[:, :1], patches), dim=1), prompt, mask

    def experiment_metadata(self, options) -> dict:
        """Distinguish the ViP condition while preserving baseline and index provenance.

        Args:
            options: Common experiment arguments.

        Returns:
            Comparable model settings, trainable counts and pretraining overlap note.
        """
        result = super().experiment_metadata(options)
        result["condition"]["description"] += (
            f'＋ViPCap系ViP（Gaussian候補M={self.configuration["vip_samples"]}、'
            f'α={self.configuration["vip_alpha"]:g}、CLIP text encoder凍結）'
        )
        result["visual_prompt"] = {
            "reference": "ViPCap, AAAI 2025, arXiv:2412.19289",
            "text_encoding": "space-joined retrieved captions; native CLIP truncation",
            "evaluation_sampling": "fixed normal draws shared across images; seed in model_config",
        }
        return result

    def _immutable_key(self, key: str) -> bool:
        """Omit the frozen pretrained text tower alongside D0's immutable weights.

        Args:
            key: Model state dictionary key.

        Returns:
            Whether the parameter is reconstructible from standard pretrained sources.
        """
        return (super()._immutable_key(key)
                or (self.configuration["pretrained_clip"] and key.startswith("text_encoder.")))
