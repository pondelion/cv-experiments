"""Atomic checkpoint writes scoped to an experiment run."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from .resume import capture_rng


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: dict,
    provenance: dict,
    epoch: int,
    best_score: float,
    criterion: torch.nn.Module | None = None,
    loader_generator: torch.Generator | None = None,
) -> None:
    """Save training state and dataset identity atomically.

    Args:
        loader_generator: Optional DataLoader random stream to preserve.
        path: Destination inside the experiment's own run directory.
        model: Complete keypoint model.
        optimizer: Current optimizer.
        scheduler: Learning-rate scheduler.
        config: Resolved experiment configuration.
        provenance: Verified common split hashes.
        epoch: Completed epoch index.
        best_score: Best selection score observed on val.
        criterion: Optional learned loss components, including residual flows.
    """
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "rng": capture_rng(),
            "loader_rng": loader_generator.get_state()
            if loader_generator is not None
            else None,
            "model": model.state_dict(),
            "criterion": criterion.state_dict()
            if criterion is not None
            else {},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config,
            "provenance": provenance,
            "epoch": epoch,
            "best_score": best_score,
        },
        temporary,
    )
    os.replace(temporary, path)
