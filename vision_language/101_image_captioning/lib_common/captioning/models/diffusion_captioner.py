"""DiffCap-inspired continuous diffusion caption model with no pretrained language model."""

from functools import partial

import torch

from .transformer_captioner import TransformerCaptioner
from .blocks.decoder.continuous_diffusion import ContinuousDiffusionDecoder


class DenoisingCaptioner(TransformerCaptioner):
    """Share training and image-only generation for complete diffusion caption models."""

    def forward_train(self, batch: dict) -> dict:
        """Expose denoising tensors to the independent diffusion loss class.

        Args:
            batch: Common images and caption token IDs including BOS/EOS.

        Returns:
            Model tensors, with no loss computation embedded in the trainer or model.
        """
        return self.decoder.training_outputs(self.backbone(batch["images"]), batch["tokens"])

    @torch.no_grad()
    def generate(self, images: torch.Tensor, image_ids=None) -> torch.Tensor:
        """Generate complete captions using only images and optional stable sampling IDs.

        Args:
            images: Normalized image batch.
            image_ids: Optional IDs to make sampling invariant to evaluation batch order.

        Returns:
            Generated BOS/caption/EOS/PAD token sequences.
        """
        return self.decoder.generate(self.backbone(images), image_ids)

    def generate_batch(self, images: torch.Tensor, image_ids=None) -> torch.Tensor:
        """Forward query identities through the common model-independent evaluator.

        Args:
            images: Normalized image batch.
            image_ids: Stable sampling identifiers, never reference captions or lengths.

        Returns:
            Generated captions.
        """
        return self.generate(images, image_ids)


class DiffusionCaptioner(DenoisingCaptioner):
    """Use the common image backbone with a random image-conditioned caption denoiser."""

    default_loss = "continuous_diffusion"

    def __init__(self, diffusion_steps: int = 2000, sampling_steps: int = 100,
                 sampler: str = "ddim", sampling_seed: int = 42, **caption_config):
        """Assemble diffusion blocks without constructing an autoregressive decoder.

        Args:
            diffusion_steps: Forward cosine diffusion chain length.
            sampling_steps: Number of reverse denoiser calls.
            sampler: DDIM eta=0 or full-chain DDPM.
            sampling_seed: Base private evaluation sampling seed.
            caption_config: Common image backbone, decoder dimensions and token IDs.
        """
        factory = partial(ContinuousDiffusionDecoder, diffusion_steps=diffusion_steps,
                          sampling_steps=sampling_steps, sampler=sampler, sampling_seed=sampling_seed)
        super().__init__(decoder_factory=factory, **caption_config)
        self.configuration.update(diffusion_steps=diffusion_steps, sampling_steps=sampling_steps,
                                  sampler=sampler, sampling_seed=sampling_seed)

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Keep A's image/vocabulary settings and add diffusion-generation configuration.

        Args:
            options: Shared experiment command arguments.
            vocabulary_size: Common training word vocabulary size.

        Returns:
            Complete serializable model configuration.

        Raises:
            ValueError: A different tokenizer or incompatible objective is selected.
        """
        if options.tokenizer != "word":
            raise ValueError("H initially uses A's fixed word vocabulary and special token IDs")
        if options.loss != "continuous_diffusion":
            raise ValueError("H requires the continuous_diffusion loss wrapper")
        config = super().training_config(options, vocabulary_size)
        config.update(diffusion_steps=options.diffusion_steps, sampling_steps=options.sampling_steps,
                      sampler=options.diffusion_sampler, sampling_seed=options.sampling_seed)
        return config

    def forward(self, images: torch.Tensor, noisy: torch.Tensor, timesteps: torch.Tensor):
        """Predict clean embeddings from images, noisy text and diffusion times.

        Args:
            images: Normalized image pixels.
            noisy: Caption latents B,L,D without discrete reference inputs.
            timesteps: Diffusion indices B.

        Returns:
            Predicted clean caption embeddings B,L,D.
        """
        condition = self.decoder.image_condition(self.backbone(images))
        return self.decoder.denoise(noisy, timesteps, condition)

    def experiment_metadata(self, options) -> dict:
        """Distinguish diffusion generation and record the complete evaluation sampler.

        Args:
            options: Common experiment arguments.

        Returns:
            Backbone source, model settings, counts and sampling provenance.
        """
        result = super().experiment_metadata(options)
        config = self.configuration
        result["condition"]["description"] = (
            f'{config["backbone_name"]}＋自作連続拡散captioner（cosine T={config["diffusion_steps"]}、'
            f'{config["sampler"]} {config["sampling_steps"]} steps、'
            f'画像encoder{"非凍結" if config["train_backbone"] else "凍結"}、A共通の固定単語語彙）'
        )
        result["diffusion"] = {"reference": "DiffCap, arXiv:2305.12144",
                               "prediction": "x0", "image_condition": "mean patch global prefix",
                               "rounding": "tied learned token head argmax", "reference_length": False,
                               "sampling_seed": config["sampling_seed"],
                               "ddpm_variance": "fixed-small"}
        return result
