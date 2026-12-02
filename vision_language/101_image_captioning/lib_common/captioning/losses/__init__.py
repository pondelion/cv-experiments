"""Registered loss classes with explicit, serializable experiment configuration."""

import inspect

from .base import CaptionLoss
from .masked_diffusion import MaskedDiffusionLoss
from .continuous_diffusion import ContinuousDiffusionLoss
from .coca import CoCaLoss
from .cross_entropy import CaptionCrossEntropy


LOSS_BUILDERS = {"masked_diffusion": MaskedDiffusionLoss, "continuous_diffusion": ContinuousDiffusionLoss, "cross_entropy": CaptionCrossEntropy, "coca": CoCaLoss}
DEFAULT_LOSS = {"name": "cross_entropy", "kwargs": {"ignore_index": 0, "label_smoothing": 0.0}}


def build_loss(name: str = "cross_entropy", configuration: dict | None = None) -> tuple[CaptionLoss, dict]:
    """Construct an objective and record all constructor arguments including defaults.

    Args:
        name: Registered loss identifier.
        configuration: Constructor keyword arguments, usually from --loss-options.

    Returns:
        Loss module and canonical configuration stored with every checkpoint.

    Raises:
        ValueError: The objective name is not registered.
        TypeError: Constructor options are missing or unknown.
    """
    if name not in LOSS_BUILDERS:
        raise ValueError(f"Unknown caption loss: {name}")
    constructor = LOSS_BUILDERS[name]
    options = inspect.signature(constructor).bind(**(configuration or {}))
    options.apply_defaults()
    return constructor(**options.arguments), {"name": name, "kwargs": dict(options.arguments)}
