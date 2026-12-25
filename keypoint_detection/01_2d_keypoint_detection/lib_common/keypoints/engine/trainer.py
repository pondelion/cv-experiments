"""Single-run training with timed evaluation and validation-only selection."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import input_provenance
from ..config.implementation import require_aligned_implementation
from ..data.full_image import FullImageDataset, collate_instances
from ..data.sampling import MixedLabelBatchSampler
from ..losses import build_loss
from .checkpoint import save_checkpoint
from .common import loader_options, make_dataset, make_model, move_batch
from .evaluation_schedule import EvaluationSchedule
from .inference import evaluate_predictions, predict_dataset
from .logging import log_record, timestamp
from .resume import read_resume, restore_rng


def train(
    root: Path, config: dict, output_dir: Path, device_name: str = "cpu"
) -> None:
    """Train with timed validation and optional diagnostic test evaluation.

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
    resume_state = None
    if config.get("resume_from"):
        resume_state = read_resume(
            Path(config["resume_from"]), output_dir, config, provenance
        )
    output_dir.mkdir(parents=True, exist_ok=resume_state is not None)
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
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            config.get("gpu_memory_fraction", 0.75), device
        )
        torch.set_float32_matmul_precision("high")
    model = make_model(config).to(device)
    training = make_dataset(root, config, "train", training=True)
    validation = make_dataset(root, config, "val")
    loader_generator = torch.Generator().manual_seed(seed)
    if config.get("labeled_per_batch") is not None:
        available, hidden = [], []
        for i, row in enumerate(training.rows):
            (
                available if row["id"] in training.labeled_ids else hidden
            ).append(i)
        loader = DataLoader(
            training,
            batch_sampler=MixedLabelBatchSampler(
                available,
                hidden,
                batch_size,
                config["labeled_per_batch"],
                seed,
            ),
            **loader_options(device, config.get("num_workers", 0)),
        )
    else:
        loader = DataLoader(
            training,
            batch_size=batch_size,
            shuffle=True,
            **loader_options(device, config.get("num_workers", 0)),
            collate_fn=collate_instances
            if isinstance(training, FullImageDataset)
            else None,
            generator=loader_generator,
        )
    criterion = build_loss(
        config["model"],
        tuple(config["input_size"]),
        target=config.get("target", "gaussian"),
        sigma_pixels=config.get("sigma_pixels", 4.0),
        schema_rle_weights=tuple(config["schema"].get("rle_weights", ()))
        or None,
        schema_edges=tuple(
            tuple(edge) for edge in config["schema"].get("edges", ())
        ),
        schema_sigmas=tuple(config["schema"]["sigmas"])
        if config["schema"].get("sigmas") is not None
        else None,
    ).to(device)
    optimizer_class = {
        "AdamW": torch.optim.AdamW,
        "RMSprop": torch.optim.RMSprop,
    }[config.get("optimizer", "AdamW")]
    parameters = [
        p
        for p in list(model.parameters()) + list(criterion.parameters())
        if p.requires_grad
    ]
    if config.get("backbone_learning_rate") is not None:
        backbone_ids = {
            id(p)
            for name, p in model.named_parameters()
            if "backbone" in name and p.requires_grad
        }
        parameters = [
            {"params": [p for p in parameters if id(p) not in backbone_ids]},
            {
                "params": [p for p in parameters if id(p) in backbone_ids],
                "lr": config["backbone_learning_rate"],
            },
        ]
    optimizer = optimizer_class(
        parameters,
        lr=config.get("learning_rate", 1e-3),
        weight_decay=config.get("weight_decay", 0.01),
    )
    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        if config.get("scheduler") == "constant"
        else torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs
        )
    )
    amp = config.get("amp", False) and device.type == "cuda"
    schedule = EvaluationSchedule.from_config(config)
    test_data = None
    if schedule.test_every and "test" in config["datasets"]:
        test_data = make_dataset(root, config, "test")
    process_started = time.monotonic()
    log_every = int(config.get("log_every", 200))
    if log_every < 1:
        raise ValueError("log_every must be positive")
    best_score = -math.inf
    start_epoch = 0
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        criterion.load_state_dict(resume_state.get("criterion", {}))
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        start_epoch = resume_state["epoch"]
        best_score = resume_state["best_score"]
        restore_rng(resume_state.get("rng", {}))
        if resume_state.get("loader_rng") is not None:
            loader_generator.set_state(resume_state["loader_rng"])
        if isinstance(loader.batch_sampler, MixedLabelBatchSampler):
            loader.batch_sampler.epoch = start_epoch
        log_record(
            "resume",
            {
                "completed_epochs": start_epoch,
                "batch_size": batch_size,
                "rng_restored": bool(resume_state.get("rng")),
            },
            process_started,
        )
        del resume_state
    for epoch in range(start_epoch, epochs):
        criterion.set_progress(epoch / max(epochs - 1, 1))
        model.train()
        started = time.monotonic()
        sums: dict[str, float] = {}
        count = 0
        accumulation = config.get("gradient_accumulation", 1)
        for batch_index, cpu_batch in enumerate(loader):
            batch = move_batch(cpu_batch, device)
            if batch_index % accumulation == 0:
                optimizer.zero_grad(set_to_none=True)
            masks = batch["masks"] if training.mask_source != "none" else None
            model.set_training_targets(batch)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=amp
            ):
                output = model(batch["images"], masks=masks)
            losses = criterion(output, batch)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError(
                    "Non-finite loss; stopping without "
                    "overwriting best checkpoint"
                )
            group_start = batch_index // accumulation * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            (losses["total"] / group_size).backward()
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(
                loader
            ):
                if config.get("max_grad_norm", 1.0) is not None:
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters())
                        + list(criterion.parameters()),
                        config.get("max_grad_norm", 1.0),
                    )
                optimizer.step()
                model.update_state()
            step = epoch * len(loader) + batch_index + 1
            if (
                epoch == start_epoch and batch_index == 0
            ) or step % log_every == 0:
                log_record(
                    "train",
                    {
                        "step": step,
                        "epoch": epoch + (batch_index + 1) / len(loader),
                        "loss": losses["total"].detach().item(),
                        **{
                            k: v.detach().item()
                            for k, v in losses.items()
                            if k != "total"
                        },
                        "lr": optimizer.param_groups[0]["lr"],
                    },
                    process_started,
                )
            size = len(batch["images"])
            count += size
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.0) + value.detach().item() * size
        scheduler.step()
        train_seconds = time.monotonic() - started
        log_record(
            "epoch_end",
            {
                "epoch": epoch + 1,
                "step": (epoch + 1) * len(loader),
                "loss": sums["total"] / count,
                "lr": optimizer.param_groups[0]["lr"],
                "train_seconds": round(train_seconds, 2),
            },
            process_started,
        )
        metrics, coverage, score = {}, {}, None
        val_seconds = 0.0
        if schedule.due_val(epoch + 1, epochs):
            evaluation_started = time.monotonic()
            records, coverage = predict_dataset(
                model,
                validation,
                device,
                config.get("eval_batch_size", batch_size),
                num_workers=config.get("num_workers", 0),
                amp=amp,
            )
            metrics = evaluate_predictions(root, config, "val", records)
            val_seconds = time.monotonic() - evaluation_started
            score = (
                metrics.get("scores", {}).get("AP")
                if metrics
                else -coverage["mean_normalized_error"]
            )
            if score is None or not math.isfinite(score):
                raise RuntimeError("Selection metric must be finite")
            log_record(
                "eval",
                {
                    "epoch": epoch + 1,
                    "split": "val",
                    "checkpoint": "current",
                    **metrics.get("scores", {}),
                    "mean_normalized_error": coverage["mean_normalized_error"],
                    "seconds": round(val_seconds, 2),
                },
                process_started,
            )
            schedule.observe_val(
                epoch + 1,
                train_seconds,
                val_seconds,
                len(validation),
                len(test_data) if test_data is not None else 0,
            )
            log_record(
                "eval_policy",
                {
                    "epoch": epoch + 1,
                    "next_val_epoch": schedule.next_val,
                    "next_test_epoch": schedule.next_test
                    if test_data is not None
                    else None,
                    "estimated_test_seconds": schedule.estimated_test_seconds,
                    "test_time_budget_seconds": schedule.max_test_seconds,
                },
                process_started,
            )
        test_metrics = {}
        test_seconds = 0.0
        if test_data is not None and schedule.due_test(epoch + 1):
            evaluation_started = time.monotonic()
            test_records, _ = predict_dataset(
                model,
                test_data,
                device,
                config.get("eval_batch_size", batch_size),
                num_workers=config.get("num_workers", 0),
                amp=amp,
            )
            test_metrics = evaluate_predictions(
                root, config, "test", test_records
            )
            test_seconds = time.monotonic() - evaluation_started
            schedule.observe_test(epoch + 1, test_seconds)
            log_record(
                "eval",
                {
                    "epoch": epoch + 1,
                    "split": "test",
                    "checkpoint": "current",
                    **test_metrics.get("scores", {}),
                    "seconds": round(test_seconds, 2),
                },
                process_started,
            )
        summary = {
            "epoch": epoch + 1,
            "epoch_seconds": time.monotonic() - started,
            "train": {k: v / count for k, v in sums.items()},
            "val": metrics,
            "mean_normalized_error": coverage.get("mean_normalized_error"),
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "test": test_metrics,
            "test_seconds": test_seconds,
            **timestamp(process_started),
            "selection_metric": (
                "AP"
                if metrics
                else "negative_mean_normalized_error"
                if coverage
                else None
            ),
        }
        if device.type == "cuda":
            summary["cuda_peak_allocated_bytes"] = (
                torch.cuda.max_memory_allocated(device)
            )
            summary["cuda_peak_reserved_bytes"] = (
                torch.cuda.max_memory_reserved(device)
            )
        with (output_dir / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(summary, allow_nan=False) + "\n")
        if score is not None and score > best_score:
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
                loader_generator,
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
            loader_generator,
        )
