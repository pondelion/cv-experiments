"""Single-run training with validation-only checkpoint selection."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import input_provenance
from ..config.implementation import require_aligned_implementation
from ..data.full_image import FullImageDataset, collate_instances
from ..losses import build_loss
from .checkpoint import save_checkpoint
from .common import make_dataset, make_model, move_batch
from .inference import evaluate_predictions, predict_dataset


def train(
    root: Path, config: dict, output_dir: Path, device_name: str = "cpu"
) -> None:
    """Train and select on val only; never automatically evaluate test.

    Args:
        root: Repository root.
        config: Validated experiment configuration.
        output_dir: New run directory; existing runs are never overwritten.
        device_name: Explicit torch device string.

    Raises:
        ValueError: Settings do not define a valid run.
        RuntimeError: A non-finite loss or selection metric is encountered.
    """
    require_aligned_implementation(config)
    epochs, batch_size = (
        int(config.get("epochs", 100)),
        int(config.get("batch_size", 2)),
    )
    if min(epochs, batch_size) < 1:
        raise ValueError("epochs and batch_size must be positive")
    provenance = input_provenance(root, config)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device_name)
    model = make_model(config).to(device)
    training = make_dataset(root, config, "train", training=True)
    validation = make_dataset(root, config, "val")
    loader = DataLoader(
        training,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_instances
        if isinstance(training, FullImageDataset)
        else None,
        generator=torch.Generator().manual_seed(seed),
    )
    criterion = build_loss(
        config["model"],
        tuple(config["input_size"]),
        target=config.get("target", "gaussian"),
        sigma_pixels=config.get("sigma_pixels", 4.0),
    ).to(device)
    optimizer = torch.optim.AdamW(
        (
            p
            for p in list(model.parameters()) + list(criterion.parameters())
            if p.requires_grad
        ),
        lr=config.get("learning_rate", 1e-3),
        weight_decay=config.get("weight_decay", 0.01),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    best_score = -math.inf
    for epoch in range(epochs):
        criterion.set_progress(epoch / max(epochs - 1, 1))
        model.train()
        sums: dict[str, float] = {}
        count = 0
        for cpu_batch in loader:
            batch = move_batch(cpu_batch, device)
            optimizer.zero_grad(set_to_none=True)
            masks = batch["masks"] if training.mask_source != "none" else None
            losses = criterion(model(batch["images"], masks=masks), batch)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError(
                    "Non-finite loss; stopping without "
                    "overwriting best checkpoint"
                )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()),
                config.get("max_grad_norm", 1.0),
            )
            optimizer.step()
            model.update_state()
            size = len(batch["images"])
            count += size
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.0) + value.detach().item() * size
        scheduler.step()
        records, coverage = predict_dataset(
            model, validation, device, batch_size
        )
        metrics = evaluate_predictions(root, config, "val", records)
        score = (
            metrics.get("scores", {}).get("AP")
            if metrics
            else -coverage["mean_normalized_error"]
        )
        if score is None or not math.isfinite(score):
            raise RuntimeError("Selection metric must be finite")
        summary = {
            "epoch": epoch + 1,
            "train": {k: v / count for k, v in sums.items()},
            "val": metrics,
            "mean_normalized_error": coverage["mean_normalized_error"],
            "selection_metric": "AP"
            if metrics
            else "negative_mean_normalized_error",
        }
        with (output_dir / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(summary, allow_nan=False) + "\n")
        if score > best_score:
            best_score = score
            save_checkpoint(
                output_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                config,
                provenance,
                epoch + 1,
                best_score,
                criterion,
            )
        save_checkpoint(
            output_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            config,
            provenance,
            epoch + 1,
            best_score,
            criterion,
        )
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "val_selection_score": score,
                    "train_loss": sums["total"] / count,
                }
            )
        )
