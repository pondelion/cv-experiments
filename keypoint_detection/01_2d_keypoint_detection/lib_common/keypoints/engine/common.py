"""Shared model/dataset construction and batch transfer."""

from __future__ import annotations

from pathlib import Path

import torch

from ..data.dataset import KeypointDataset
from ..data.full_image import FullImageDataset
from ..data.schema import schema_from_dict
from ..interfaces import FULL_IMAGE_MODELS
from ..models import KeypointModel, build_model


def make_dataset(
    root: Path, config: dict, split: str, training: bool = False
) -> KeypointDataset:
    """Build one split with exactly the configured point definition.

    Args:
        root: Repository root.
        config: Experiment configuration.
        split: train, val, or test.
        training: Enable explicit training augmentations.

    Returns:
        Lazy image dataset; images are not read during construction.
    """
    dataset_class = (
        FullImageDataset
        if config["model"] in FULL_IMAGE_MODELS
        else KeypointDataset
    )
    return dataset_class(
        root / config["datasets"][split],
        root / config["image_root"],
        schema_from_dict(config["schema"]),
        tuple(config["input_size"]),
        padding=config.get("padding", 1.25),
        training=training,
        flip_probability=config.get("flip_probability", 0.0)
        if training
        else 0.0,
        mask_source=config.get("mask_source", "none"),
        resize_mode=config.get("resize_mode", "stretch"),
        image_mean=tuple(config.get("image_mean", [0.485, 0.456, 0.406])),
        image_std=tuple(config.get("image_std", [0.229, 0.224, 0.225])),
        labeled_fraction=config.get("labeled_fraction", 1.0)
        if training
        else 1.0,
    )


def make_model(
    config: dict, initialize_backbone: bool = True
) -> KeypointModel:
    """Construct one model with offline checkpoint restore supported.

    Args:
        config: Validated architecture settings.
        initialize_backbone: Allow the configured pretrained backbone
            initialization.

    Returns:
        Model on CPU; moving it to a device is a caller decision.
    """
    return build_model(
        config["model"],
        len(config["schema"]["names"]),
        tuple(config["input_size"]),
        config.get("width", 128),
        pretrained=initialize_backbone and config.get("pretrained", False),
        frozen_backbone=config.get("frozen_backbone", False),
        backbone_name=config["backbone"],
        target=config.get("target", "gaussian"),
        edges=tuple(tuple(edge) for edge in config["schema"].get("edges", [])),
        num_queries=config.get("num_queries", 100),
        dkd_radius=config.get("dkd_radius", 2),
        decode_radius=config.get("decode_radius", 0.05),
        schema_sigmas=tuple(config["schema"].get("sigmas", ())) or None,
    )


def move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """Move tensor fields without mutating the source batch.

    Args:
        batch: CPU batch from the data loader.
        device: Explicit execution device.

    Returns:
        Tensor batch on that device.
    """
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


def loader_options(device: torch.device, workers: int = 0) -> dict:
    """Configure bounded data-loading parallelism without changing samples.

    Args:
        device: Explicit execution device.
        workers: Number of image-loading worker processes.

    Returns:
        Shared DataLoader keyword arguments.
    """
    if workers < 0:
        raise ValueError("num_workers must be nonnegative")
    options = {"num_workers": workers, "pin_memory": device.type == "cuda"}
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    return options
