"""Gaussian diffusion schedules with x0-based DDPM and DDIM updates."""

import math

import torch
from torch import nn


class GaussianDiffusion(nn.Module):
    """Own diffusion coefficients independently of caption denoiser architecture."""

    def __init__(self, steps: int = 2000, schedule: str = "cosine"):
        """Build variance coefficients in float64 and store them in float32.

        Args:
            steps: Number of forward diffusion steps.
            schedule: Cosine, or DiffCap's square-root cumulative signal schedule.

        Raises:
            ValueError: The diffusion chain has fewer than two steps.
        """
        super().__init__()
        if steps < 2 or schedule not in ("cosine", "sqrt"):
            raise ValueError("Gaussian diffusion requires at least two steps and a valid schedule")
        self.steps = steps
        grid = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        if schedule == "sqrt":
            cumulative = 1 - (grid + .0001).sqrt()
        else:
            cumulative = torch.cos((grid + .008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-8, .999)
        alphas = (1 - betas).cumprod(0)
        previous = torch.cat((torch.ones(1, dtype=torch.float64), alphas[:-1]))
        values = {"alpha_bar": alphas, "betas": betas,
                  "posterior_x0": betas * previous.sqrt() / (1 - alphas),
                  "posterior_xt": (1 - previous) * (1 - betas).sqrt() / (1 - alphas),
                  "posterior_variance": betas * (1 - previous) / (1 - alphas)}
        for name, value in values.items():
            self.register_buffer(name, value.float(), persistent=False)

    def add_noise(self, clean: torch.Tensor, timesteps: torch.Tensor,
                  noise: torch.Tensor) -> torch.Tensor:
        """Sample q(xt|x0) using supplied standard Gaussian noise.

        Args:
            clean: Clean caption embeddings B,L,D.
            timesteps: Zero-based diffusion indices B.
            noise: Standard normal samples with the same shape as clean.

        Returns:
            Noisy caption embeddings with the same shape as clean.
        """
        alpha = self.alpha_bar[timesteps][:, None, None]
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

    def ddim_step(self, noisy: torch.Tensor, prediction: torch.Tensor,
                  timestep: int, previous: int) -> torch.Tensor:
        """Apply deterministic eta=0 DDIM, including the final x0 reconstruction.

        Args:
            noisy: Current latent xt.
            prediction: Denoiser's x0 estimate.
            timestep: Current diffusion index.
            previous: Next lower index, or -1 for the final clean sample.

        Returns:
            Latent at the requested previous index.
        """
        if previous < 0:
            return prediction
        alpha, target = self.alpha_bar[timestep], self.alpha_bar[previous]
        noise = (noisy - alpha.sqrt() * prediction) / (1 - alpha).sqrt()
        return target.sqrt() * prediction + (1 - target).sqrt() * noise

    def ddpm_step(self, noisy: torch.Tensor, prediction: torch.Tensor,
                  timestep: int, noise: torch.Tensor) -> torch.Tensor:
        """Apply one adjacent fixed-small posterior DDPM step.

        Args:
            noisy: Current latent xt.
            prediction: Denoiser's x0 estimate.
            timestep: Current diffusion index.
            noise: Fresh standard normal samples, ignored on the final step.

        Returns:
            Previous latent, or the clean prediction at timestep zero.
        """
        if timestep == 0:
            return prediction
        mean = self.posterior_x0[timestep] * prediction + self.posterior_xt[timestep] * noisy
        return mean + self.posterior_variance[timestep].sqrt() * noise
