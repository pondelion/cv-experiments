"""Complementary Bernoulli corruption and shifted integer unmasking schedules."""

import math

import torch


def complementary_masks(batch: int, length: int, device: torch.device,
                        minimum_rate: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample two complementary answer masks without changing the known BOS.

    Args:
        batch: Number of original caption examples.
        length: Fixed caption length including known BOS.
        device: Target tensor device.
        minimum_rate: Symmetric cutoff for finite inverse corruption probabilities.

    Returns:
        Boolean masks B,2,L and their marginal masking probabilities B,2.

    Raises:
        ValueError: Dimensions or probability bounds are invalid.
    """
    if batch < 1 or length < 2 or not 0 < minimum_rate < .5:
        raise ValueError("Invalid complementary mask dimensions or rate")
    rates = minimum_rate + (1 - 2 * minimum_rate) * torch.rand(batch, 1, device=device)
    first = torch.rand(batch, length, device=device) < rates
    second = ~first
    first[:, 0] = False
    second[:, 0] = False
    return torch.stack((first, second), dim=1), torch.cat((rates, 1 - rates), dim=1)


def unmask_schedule(length: int, steps: int, shift: float = 1 / 3) -> list[int]:
    """Round shifted mask counts with at least one newly visible token each step.

    Args:
        length: Number of generated answer positions, excluding known BOS.
        steps: Denoiser evaluation count, no greater than the answer length.
        shift: LaViDa-style schedule parameter alpha; one gives a linear schedule.

    Returns:
        Strictly decreasing mask counts from length to zero, with steps+1 entries.

    Raises:
        ValueError: Length, steps or shift are invalid.
    """
    if not 1 <= steps <= length or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Masked diffusion steps must be between one and the answer length")
    counts = [length]
    for index in range(1, steps + 1):
        time = 1 - index / steps
        shifted = shift * time / (1 + (shift - 1) * time)
        requested = math.floor(length * shifted)
        counts.append(min(counts[-1] - 1, max(steps - index, requested)))
    return counts
