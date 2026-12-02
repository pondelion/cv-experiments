"""LaViDa-inspired small masked diffusion captioner on the common COCO word vocabulary."""

from functools import partial

import torch

from .diffusion_captioner import DenoisingCaptioner
from .blocks.decoder.masked_diffusion import MaskedDiffusionDecoder


class MaskedDiffusionCaptioner(DenoisingCaptioner):
    """Learn discrete token restoration rather than continuous embedding denoising."""

    default_loss = "masked_diffusion"
    default_sampling_steps = 16

    def __init__(self, sampling_steps: int = 16, mask_schedule_shift: float = 1 / 3,
                 minimum_mask_rate: float = 0.01, **caption_config):
        """Assemble the common image encoder and a random masked-token denoiser.

        Args:
            sampling_steps: Number of confidence-based unmasking passes.
            mask_schedule_shift: Shift alpha for the remaining-mask schedule.
            minimum_mask_rate: Symmetric training probability cutoff.
            caption_config: Backbone, fixed vocabulary and shared denoiser dimensions.
        """
        factory = partial(MaskedDiffusionDecoder, sampling_steps=sampling_steps,
                          schedule_shift=mask_schedule_shift, minimum_mask_rate=minimum_mask_rate)
        super().__init__(decoder_factory=factory, **caption_config)
        self.configuration.update(sampling_steps=sampling_steps, mask_schedule_shift=mask_schedule_shift,
                                  minimum_mask_rate=minimum_mask_rate)

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Use A/H's controlled image and text inputs with a masked restoration objective.

        Args:
            options: Common CLI options.
            vocabulary_size: Full common word vocabulary size, excluding internal MASK.

        Returns:
            Serializable full-model constructor settings.

        Raises:
            ValueError: Tokenizer or loss is incompatible with this initial controlled variant.
        """
        if options.tokenizer != "word" or options.loss != "masked_diffusion":
            raise ValueError("I initially requires the common word vocabulary and masked_diffusion loss")
        config = super().training_config(options, vocabulary_size)
        config.update(sampling_steps=options.sampling_steps, mask_schedule_shift=options.mask_schedule_shift,
                      minimum_mask_rate=options.minimum_mask_rate)
        return config

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Restore token distributions from images and a partially masked response.

        Args:
            images: Normalized image batch.
            tokens: Native caption IDs or the internal MASK ID V.

        Returns:
            Unshifted token logits B,L,V.
        """
        condition = self.decoder.image_condition(self.backbone(images))
        return self.decoder.denoise(tokens, condition)

    def experiment_metadata(self, options) -> dict:
        """Describe the small derivative and avoid attributing full LaViDa capabilities to it.

        Args:
            options: Common experiment settings.

        Returns:
            Backbone provenance, model/parameter settings and masking/sampling details.
        """
        result = super().experiment_metadata(options)
        config = self.configuration
        result["condition"]["description"] = (
            f'{config["backbone_name"]}＋自作masked diffusion captioner（'
            f'{config["sampling_steps"]} steps、shift={config["mask_schedule_shift"]:g}、'
            f'画像encoder{"非凍結" if config["train_backbone"] else "凍結"}、A/H共通の固定単語語彙）'
        )
        result["masked_diffusion"] = {
            "reference": "LaViDa, arXiv:2505.16839", "complementary_masking": True,
            "loss_weighting": "1/p per view; fixed answer-length normalization",
            "mask_token_id": self.decoder.mask_token_id, "input_only_mask": True,
            "mask_counts": self.decoder.mask_counts, "prefix_dlm_attention": True,
            "prefix_kv_cache": False, "sampling": "greedy confidence; no RNG",
            "reference_length": False, "pretrained_diffusion_lm": False,
        }
        return result
