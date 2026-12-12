"""Image-prefix-conditioned bidirectional denoiser over continuous caption embeddings."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .transformer import DecoderConfig
from .image_conditioned import ImageConditionedDenoiser
from ..diffusion.gaussian import GaussianDiffusion


class ContinuousDiffusionDecoder(ImageConditionedDenoiser):
    """Predict all clean token embeddings jointly, without autoregressive teacher forcing."""

    def __init__(self, config: DecoderConfig, diffusion_steps: int = 2000,
                 sampling_steps: int = 100, sampler: str = "ddim", sampling_seed: int = 42,
                 pad_token_id: int = 0, bos_token_id: int = 1, eos_token_id: int = 2,
                 embedding_std: float = 0.02, sampling_projection: str = "none",
                 noise_schedule: str = "cosine"):
        """Build trainable token geometry, image prefix, timestep MLP and denoiser.

        Args:
            config: Vocabulary, embedding/hidden width, depth and fixed caption length.
            diffusion_steps: Forward cosine noise schedule length.
            sampling_steps: Denoiser calls during generation.
            sampler: Deterministic DDIM or full adjacent-step DDPM.
            sampling_seed: Base private sampling seed; image IDs provide stable offsets.
            pad_token_id: Trainable padding token ID for fixed-length caption targets.
            bos_token_id: Known start token clamped during training and sampling.
            eos_token_id: Learned caption termination token ID.
            embedding_std: Initial token-coordinate scale relative to unit diffusion noise.
            sampling_projection: Project each x0 estimate to a token embedding using
                the learned head or Euclidean nearest neighbor; none preserves old runs.
            noise_schedule: Forward cumulative signal schedule, cosine or sqrt.

        Raises:
            ValueError: Architecture, special tokens or sampling settings are invalid.
        """
        if (config.dim < 4 or config.dim % 2 or config.heads < 1 or config.dim % config.heads
                or config.layers < 1 or config.max_length < 3 or config.vocabulary_size < 5
                or config.visual_dim < 1 or config.ff_mult < 1 or not 0 <= config.dropout < 1
                or sampler not in ("ddim", "ddpm") or not 1 <= sampling_steps <= diffusion_steps
                or (sampler == "ddpm" and sampling_steps != diffusion_steps)
                or not math.isfinite(embedding_std) or embedding_std <= 0
                or sampling_projection not in ("none", "head", "nearest")):
            raise ValueError("Invalid continuous diffusion architecture or sampling configuration")
        super().__init__(config, pad_token_id, bos_token_id, eos_token_id)
        # Scale the existing draw to preserve the legacy RNG sequence and tied head.
        with torch.no_grad():
            self.embedding.weight.mul_(embedding_std / 0.02)
        self.sampling_projection = sampling_projection
        self.sampler = sampler
        self.sampling_steps, self.sampling_seed = sampling_steps, sampling_seed
        self.time = nn.Sequential(nn.Linear(config.dim, config.dim * 4), nn.SiLU(),
                                   nn.Linear(config.dim * 4, config.dim))
        self.output = nn.Linear(config.dim, config.dim)
        frequencies = torch.exp(-math.log(10000) * torch.arange(config.dim // 2,
                                 dtype=torch.float32) / (config.dim // 2))
        self.register_buffer("time_frequencies", frequencies, persistent=False)
        self.diffusion = GaussianDiffusion(diffusion_steps, noise_schedule)

    def denoise(self, noisy: torch.Tensor, timesteps: torch.Tensor,
                condition: torch.Tensor) -> torch.Tensor:
        """Estimate x0 with bidirectional attention and no oracle length/PAD mask.

        Args:
            noisy: Continuous noisy caption latents B,L,D.
            timesteps: Diffusion step indices B.
            condition: Unnoised projected image prefix B,1,D.

        Returns:
            Clean caption embedding estimates B,L,D.
        """
        phase = timesteps.float()[:, None] * self.time_frequencies[None]
        time = self.time(torch.cat((phase.cos(), phase.sin()), dim=-1))[:, None]
        return self.output(self.encode_latents(noisy + time, condition))

    def training_outputs(self, features: torch.Tensor, tokens: torch.Tensor) -> dict:
        """Noise full fixed-length captions and expose tensors for the independent loss.

        Args:
            features: Backbone patch features B,N,V.
            tokens: Full reference tokens with BOS/EOS and optional batch padding.

        Returns:
            Predicted/target embeddings, token logits, clean reconstruction logits and targets.

        Raises:
            ValueError: Reference captions exceed the fixed caption limit.
        """
        if tokens.ndim != 2 or not 2 <= tokens.shape[1] <= self.config.max_length:
            raise ValueError("Invalid fixed-length diffusion caption targets")
        targets = F.pad(tokens, (0, self.config.max_length - tokens.shape[1]), value=self.pad_token_id)
        clean = self.embedding(targets)
        timesteps = torch.randint(self.diffusion.steps, (len(tokens),), device=tokens.device)
        noisy = self.diffusion.add_noise(clean, timesteps, torch.randn_like(clean))
        noisy = torch.cat((clean[:, :1], noisy[:, 1:]), dim=1)
        prediction = self.denoise(noisy, timesteps, self.image_condition(features))
        return {"predicted_embeddings": prediction, "target_embeddings": clean.detach(),
                "logits": self.head(prediction), "embedding_logits": self.head(clean),
                "targets": targets, "timesteps": timesteps}

    @staticmethod
    def _noise(generators: list, shape: tuple, device: torch.device) -> torch.Tensor:
        """Draw per-image noise with private generators rather than the global training RNG.

        Args:
            generators: One device-local RNG per image.
            shape: Single caption latent shape L,D.
            device: Model device.

        Returns:
            Batched standard Gaussian noise B,L,D.
        """
        return torch.stack([torch.randn(shape, device=device, generator=rng) for rng in generators])

    def project_embeddings(self, prediction: torch.Tensor) -> torch.Tensor:
        """Map an x0 estimate to the declared token geometry before a reverse step.

        Args:
            prediction: Predicted clean caption embeddings B,L,D.

        Returns:
            Selected token embeddings, or unchanged predictions for legacy sampling.
        """
        if self.sampling_projection == "none":
            return prediction
        if self.sampling_projection == "head":
            token_ids = self.head(prediction).argmax(dim=-1)
        else:
            # The common ||x||² term does not affect the nearest-token index.
            with torch.autocast(prediction.device.type, enabled=False):
                weight = self.embedding.weight.float()
                distance = weight.square().sum(-1) - 2 * F.linear(prediction.float(), weight)
                token_ids = distance.argmin(dim=-1)
        return self.embedding(token_ids)

    @torch.no_grad()
    def generate(self, features: torch.Tensor, image_ids=None) -> torch.Tensor:
        """Denoise every position iteratively, then stop decoding at the first predicted EOS.

        Args:
            features: Backbone image features without any reference caption information.
            image_ids: Optional stable query IDs for batch/order-invariant private seeds.

        Returns:
            Fixed-width caption IDs B,L with BOS and padding after the first EOS.

        Raises:
            RuntimeError: Generation is requested in training mode.
            ValueError: Query identities do not match the image batch.
        """
        if self.training:
            raise RuntimeError("Call eval() before diffusion generation")
        identities = list(range(len(features))) if image_ids is None else list(image_ids)
        if len(identities) != len(features):
            raise ValueError("Provide one sampling identity per image")
        device = features.device
        generators = [torch.Generator(device=device).manual_seed(
            (self.sampling_seed + int(identity)) % (2**63 - 1)) for identity in identities]
        shape = (self.config.max_length, self.config.dim)
        noisy = self._noise(generators, shape, device)
        condition = self.image_condition(features)
        bos = self.embedding.weight[self.bos_token_id].view(1, 1, -1).expand(len(features), -1, -1)
        indices = torch.linspace(self.diffusion.steps - 1, 0, self.sampling_steps).round().long().tolist()
        noisy[:, :1] = bos
        for offset, step in enumerate(indices):
            times = torch.full((len(features),), step, device=device, dtype=torch.long)
            prediction = self.denoise(noisy, times, condition)
            prediction = self.project_embeddings(prediction)
            if self.sampler == "ddim":
                previous = indices[offset + 1] if offset + 1 < len(indices) else -1
                noisy = self.diffusion.ddim_step(noisy, prediction, step, previous)
            else:
                noisy = self.diffusion.ddpm_step(noisy, prediction, step,
                                                 self._noise(generators, shape, device))
            noisy[:, :1] = bos
        logits = self.head(noisy)
        logits[:, 1:, self.bos_token_id] = -torch.inf
        tokens = logits.argmax(dim=-1)
        tokens[:, 0] = self.bos_token_id
        # EOS remains model-predicted; do not force a reference length or a final EOS.
        return self.finish_tokens(tokens)
