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
                 sampler: str = "ddim", sampling_seed: int = 42,
                 embedding_std: float | None = None,
                 sampling_projection: str | None = None,
                 noise_schedule: str | None = None, **caption_config):
        """Assemble diffusion blocks without constructing an autoregressive decoder.

        Args:
            diffusion_steps: Forward cosine diffusion chain length.
            sampling_steps: Number of reverse denoiser calls.
            sampler: DDIM eta=0 or full-chain DDPM.
            sampling_seed: Base private evaluation sampling seed.
            embedding_std: Token initialization scale; omission restores legacy 0.02.
            sampling_projection: Intermediate token projection; omission restores
                legacy continuous sampling and its checkpoint configuration.
            noise_schedule: Forward signal schedule; omission restores legacy cosine.
            caption_config: Common image backbone, decoder dimensions and token IDs.
        """
        factory = partial(ContinuousDiffusionDecoder, diffusion_steps=diffusion_steps,
                          sampling_steps=sampling_steps, sampler=sampler, sampling_seed=sampling_seed,
                          embedding_std=0.02 if embedding_std is None else embedding_std,
                          sampling_projection="none" if sampling_projection is None else sampling_projection,
                          noise_schedule="cosine" if noise_schedule is None else noise_schedule)
        super().__init__(decoder_factory=factory, **caption_config)
        self.configuration.update(diffusion_steps=diffusion_steps, sampling_steps=sampling_steps,
                                  sampler=sampler, sampling_seed=sampling_seed)
        # Do not add keys to old configurations: strict checkpoint validation uses them.
        if embedding_std is not None:
            self.configuration["embedding_std"] = embedding_std
        if sampling_projection is not None:
            self.configuration["sampling_projection"] = sampling_projection
        if noise_schedule is not None:
            self.configuration["noise_schedule"] = noise_schedule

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
        saved = getattr(options, "resume_model_config", None)
        for option, key, default in (("diffusion_embedding_std", "embedding_std", 0.02),
                                     ("diffusion_projection", "sampling_projection", "head"),
                                     ("diffusion_schedule", "noise_schedule", "cosine")):
            value = getattr(options, option)
            if value is None and saved is not None:
                if key in saved:
                    config[key] = saved[key]
            else:
                config[key] = default if value is None else value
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
            f'{config["backbone_name"]}＋自作連続拡散captioner（'
            f'{config.get("noise_schedule", "cosine")} T={config["diffusion_steps"]}、'
            f'{config["sampler"]} {config["sampling_steps"]} steps、'
            f'画像encoder{"非凍結" if config["train_backbone"] else "凍結"}、A共通の固定単語語彙）'
        )
        result["diffusion"] = {"reference": "DiffCap, arXiv:2305.12144",
                               "prediction": "x0", "image_condition": "mean patch global prefix",
                               "rounding": "tied learned token head argmax", "reference_length": False,
                               "sampling_seed": config["sampling_seed"],
                               "ddpm_variance": "fixed-small"}
        if "sampling_projection" in config or "embedding_std" in config:
            projection = config.get("sampling_projection", "none")
            initial_std = config.get("embedding_std", 0.02)
            result["diffusion"]["intermediate_projection"] = projection
            result["diffusion"]["embedding_initial_std"] = initial_std
            result["condition"]["description"] += (
                f'、embedding初期std={initial_std:g}・各stepの射影={projection}'
            )
        return result
