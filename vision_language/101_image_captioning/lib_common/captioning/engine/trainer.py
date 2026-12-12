"""Shared caption training, validation selection and convergence policy."""

import argparse
import json
from pathlib import Path
import random
import time
import importlib.metadata
from functools import partial

import torch
from torch.utils.data import DataLoader, RandomSampler

from vision_language.lib_common.runtime import (
    configure_device,
    verify_allocator,
    precision_context,
    log_event,
)
from .. import ROOT, ANNOTATIONS as DATASET
from ..data.io import portable, save_json, sha256
from ..data.dataset import CaptionDataset, collate_captions, load_coco_caption_split, load_refinement_pairs
from ..data.tokenizer import Vocabulary, ClipTokenizer, PretrainedTokenizer
from ..data.splits import load_split_set, provenance
from ..models import build_training_model, MODEL_BUILDERS
from ..losses import CaptionLoss, build_loss, LOSS_BUILDERS
from .checkpoint import read_checkpoint, restore_training_state, save_checkpoint, compact_checkpoint
from .inference import evaluate_split


DEFAULT_LR_SCHEDULER = {"name": "ReduceLROnPlateau", "mode": "max", "factor": 0.5,
                        "patience_epochs": 5, "threshold_raw": 0.005, "min_lr": 1e-6}


def early_stopping_status(history: list[dict], patience: int = 20,
                          min_delta: float = 0.005) -> dict:
    """Report validation selection and the remaining early-stopping patience.

    Args:
        history: Validation scores ordered by completed epoch.
        patience: Number of epochs without a meaningful improvement.
        min_delta: Required improvement in raw CIDEr-D units.

    Returns:
        Best checkpoint epoch and score, meaningful-improvement reference,
        elapsed and remaining patience, and the stopping decision. Scores are
        raw CIDEr-D values. The absolute best checkpoint and the min_delta
        reference are tracked separately because small gains still select weights.
    """
    best, last_improvement = float("-inf"), 0
    for point in history:
        score = point["scores"]["CIDEr_D"]
        if score > best + min_delta:
            best, last_improvement = score, point["epoch"]
    peak = max(history, key=lambda point: point["scores"]["CIDEr_D"], default=None)
    elapsed = history[-1]["epoch"] - last_improvement if history else 0
    return {"metric": "CIDEr_D", "mode": "max", "min_delta": min_delta,
            "best_epoch": peak["epoch"] if peak else None,
            "best_score": peak["scores"]["CIDEr_D"] if peak else None,
            "last_improvement_epoch": last_improvement if history else None,
            "reference_score": best if history else None,
            "epochs_without_improvement": elapsed, "patience": patience,
            "remaining_epochs": max(0, patience - elapsed),
            "stop_epoch_if_no_improvement": last_improvement + patience if history else None,
            "should_stop": bool(history) and elapsed >= patience}


def build_lr_scheduler(optimizer, configuration: dict):
    """Build the validation scheduler from the recorded training protocol.

    Args:
        optimizer: Optimizer with optional per-group minimum learning rates.
        configuration: Plateau mode, factor, patience, absolute threshold and minimum LR.

    Returns:
        Configured validation-based learning rate scheduler.

    Raises:
        ValueError: The requested scheduler is not supported.
    """
    if configuration["name"] != "ReduceLROnPlateau":
        raise ValueError("Unsupported learning rate scheduler")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=configuration["mode"], factor=configuration["factor"],
        patience=configuration["patience_epochs"], threshold=configuration["threshold_raw"],
        threshold_mode="abs",
        min_lr=[group.get("min_lr", configuration["min_lr"]) for group in optimizer.param_groups],
    )


def evaluate_training_split(model, dataset, vocabulary, args, split: str = "val") -> dict:
    """Evaluate every selected image with the inexpensive training-time caption metrics.

    Args:
        model: Custom caption decoder.
        dataset: Selected validation images with all references.
        vocabulary: Word or BPE tokenizer selected for this run.
        args: CLI configuration.
        split: val or test; periodic test artifacts are separate from final test results.

    Returns:
        Complete evaluation result with explicit image coverage.
    """
    prefix = "val" if split == "val" else "periodic_test"
    destination = args.experiment / "runs" / args.name / f"{prefix}.predictions.json"
    result = evaluate_split(model, dataset, vocabulary, args.batch_size,
                            DATASET / f"captions_{split}.json", destination,
                            tuple(
                                args.eval_metrics,
                            ), java_heap_mb=1024, timeout=180, workers=args.image_workers)
    save_json(destination.with_name(f"{prefix}.metrics.json"), result)
    return result


def train_one_epoch(model, loader, optimizer, criterion: CaptionLoss,
                    device: torch.device, args, epoch: int) -> dict:
    """Train one complete DataLoader epoch with the selected model and objective.

    Args:
        model: Model exposing forward_train(batch).
        loader: Finite DataLoader yielding complete effective batches.
        optimizer: Optimizer containing all trainable model and loss parameters.
        criterion: Loss defining its scalar computation and averaging denominator.
        device: Device configured with an explicit VRAM limit.
        args: Microbatch size, seed, warmup and logging options.
        epoch: Zero-based epoch index.

    Returns:
        Epoch loss, completed optimizer step count and progress log records.
    """
    model.train()
    criterion.train()
    generator = getattr(loader.sampler, "generator", None)
    if generator is not None:
        generator.manual_seed(args.seed + epoch)
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    step = epoch * len(loader)
    started = last_log = time.monotonic()
    total_loss = torch.zeros((), device=device)
    total_units = 0
    history = []
    for batch_index, batch in enumerate(loader):
        if criterion.requires_full_batch and args.batch_size < len(batch["image_ids"]):
            raise ValueError("This objective requires a full batch; microbatch splitting changes its negatives")
        optimizer.zero_grad(set_to_none=True)
        if step < args.warmup_steps:
            for group in optimizer.param_groups:
                group["lr"] = group.get("base_lr", args.lr) * (step + 1) / max(1, args.warmup_steps)
        denominator = criterion.normalizer(batch)
        if denominator <= 0:
            raise ValueError("Loss normalizer must be positive")
        batch_loss = torch.zeros((), device=device)
        # DataLoader owns shuffling and effective batches; slicing only bounds VRAM.
        for start in range(0, len(batch["image_ids"]), args.batch_size):
            micro = {key: value[start:start + args.batch_size] for key, value in batch.items()}
            units = criterion.normalizer(micro)
            if units <= 0:
                raise ValueError("Loss normalizer must be positive for each microbatch")
            for key, value in micro.items():
                if torch.is_tensor(value):
                    micro[key] = value.to(device, non_blocking=True)
            with precision_context(device):
                loss = criterion(model.forward_train(micro), micro)
            if loss.ndim != 0:
                raise ValueError("Caption losses must return a scalar mean")
            torch._assert_async(torch.isfinite(loss), "Non-finite training loss")
            weight = units / denominator
            (loss * weight).backward()
            batch_loss.add_(loss.detach(), alpha=weight)
        gradient = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=False)
        torch._assert_async(torch.isfinite(gradient), "Non-finite gradient norm")
        optimizer.step()
        step += 1
        total_loss.add_(batch_loss, alpha=denominator)
        total_units += denominator
        if time.monotonic() - last_log >= args.log_interval_seconds or batch_index + 1 == len(
            loader,
        ):
            elapsed = time.monotonic() - started
            record = {"event": "training", "step": step, "epoch": epoch + (batch_index + 1) / len(
                loader,
            ),
                      "train_loss": float(
                          total_loss,
                      ) / total_units, "lr": optimizer.param_groups[0]["lr"],
                      "gradient_norm_before_clip": float(gradient),
                      "learning_rates": [group["lr"] for group in optimizer.param_groups],
                      "elapsed_seconds": elapsed, "updates_per_second": (batch_index + 1) / elapsed}
            if device.type == "cuda":
                record.update(allocated_gib=torch.cuda.memory_allocated(device) / 2**30,
                              reserved_gib=torch.cuda.memory_reserved(device) / 2**30)
            log_event(record)
            history.append(record)
            last_log = time.monotonic()
    return {"step": step, "train_loss": float(total_loss) / total_units, "history": history}


def train(args: argparse.Namespace) -> dict:
    """Train the selected candidate, select checkpoints only on val and publish a portable run summary.

    Args:
        args: Validated command-line configuration.

    Returns:
        Run configuration, training history, validation metrics and diagnostics.

    Raises:
        ValueError: Configuration, provenance or selected image sets are inconsistent.
        torch.OutOfMemoryError: The explicit CUDA memory budget is exceeded.
    """
    experiment = args.experiment
    started = time.monotonic()
    definition = load_split_set(args.split_set)
    split_identity = provenance(definition)
    builder = MODEL_BUILDERS[args.model]
    pair_path = getattr(args, "refinement_pairs", None)
    init_path = getattr(args, "init_checkpoint", None)
    if builder.requires_initial_captions and pair_path is None:
        raise ValueError("Refinement training requires --refinement-pairs")
    if builder.requires_initial_checkpoint and not (init_path or args.resume):
        raise ValueError("Refinement training requires a B --init-checkpoint or a C --resume")
    if pair_path is not None and not builder.requires_initial_captions:
        raise ValueError("Pseudo-initial captions require a refinement model")
    initial_captions, pair_source = (load_refinement_pairs(pair_path, definition)
                                     if pair_path is not None else (None, None))
    resume_state = read_checkpoint(args.resume) if args.resume else None
    # Builders can preserve saved options when their defaults change between runs.
    args.resume_model_config = resume_state["metadata"].get("model_config") if resume_state else None
    initialization_source = (resume_state["metadata"].get("initialization_checkpoint")
                             if resume_state else None)
    args.epochs = args.epochs or definition["training_protocol"]["max_epochs"]
    args.batch_size = args.batch_size or definition["training_protocol"]["effective_batch_size"]
    protocol = {**definition["training_protocol"],
                "early_stopping": dict(definition["training_protocol"]["early_stopping"]),
                "lr_scheduler": {**DEFAULT_LR_SCHEDULER,
                                 **definition["training_protocol"].get("lr_scheduler", {})}}
    if getattr(args, "early_stopping_patience", None) is not None:
        protocol["early_stopping"]["patience_epochs"] = args.early_stopping_patience
    saved_scheduler = (resume_state["metadata"].get("training", {}).get("lr_scheduler")
                       if resume_state else None)
    if saved_scheduler is not None:
        protocol["lr_scheduler"] = dict(saved_scheduler)
    scheduler_patience = getattr(args, "lr_scheduler_patience", None)
    if scheduler_patience is not None:
        protocol["lr_scheduler"]["patience_epochs"] = scheduler_patience
    if args.epochs != protocol["max_epochs"] or protocol["effective_batch_size"] % args.batch_size:
        raise ValueError(
            'Use the fixed epoch budget and a micro-batch dividing its effective batch size',
        )
    effective_batch = protocol["effective_batch_size"]
    if resume_state and resume_state["metadata"].get("split_set") != split_identity:
        raise ValueError(
            'Checkpoint is not from this fixed split set; diagnostic checkpoints cannot resume',
        )
    device, resources = configure_device(args.device, args.max_vram_gib, args.reserve_free_gib,
                                         args.cpu_threads)
    verify_allocator(device, resources)
    # Initialize CUDA RNG only after applying the allocator cap.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    run = experiment / "runs" / args.name
    if args.resume and args.resume.resolve().parent != run.resolve():
        raise ValueError("Resume checkpoint must belong to the same --name run directory")
    if (run / "last.pt").exists() and not args.resume:
        raise FileExistsError("Run already exists; choose another --name or explicitly --resume")
    run.mkdir(parents=True, exist_ok=True)
    if args.tokenizer in ("clip", "hf"):
        constructor = ClipTokenizer if args.tokenizer == "clip" else PretrainedTokenizer
        vocabulary = constructor(args.tokenizer_name)
        args.token_ids = vocabulary.special_token_ids
    else:
        vocabulary = Vocabulary.from_training_file(
            DATASET / "captions_train.json", args.vocab_size, args.min_count,
            definition["image_ids"]["train"],
        )
    vocabulary.save(run / "vocabulary.json")
    loss_options = dict(args.loss_options)
    padding_option = LOSS_BUILDERS[args.loss].padding_option
    if padding_option is not None:
        loss_options.setdefault(padding_option, vocabulary.pad_token_id)
    criterion, loss_config = build_loss(args.loss, loss_options)
    criterion = criterion.to(device)
    if criterion.requires_full_batch and args.batch_size != effective_batch:
        raise ValueError("This objective requires --batch-size equal to the effective batch size")
    args.tokenizer_instance = vocabulary
    model, config = build_training_model(args.model, args, len(vocabulary.tokens))
    retrieval = getattr(model, "index", None)
    if retrieval is not None and retrieval.metadata["split_set"] != split_identity:
        raise ValueError("Retrieval index must match the selected training split set")
    if init_path is not None:
        initialization = read_checkpoint(init_path)
        if (initialization["metadata"].get("split_set") != split_identity
                or initialization["metadata"].get("vocabulary") != vocabulary.tokens
                or initialization["metadata"].get("tokenizer") != getattr(vocabulary, "configuration", None)):
            raise ValueError("Initialization checkpoint must use the same split and tokenizer")
        model.initialize_from_checkpoint(initialization)
        initialization_source = {"file": portable(init_path, ROOT), "sha256": sha256(init_path),
                                 "candidate": initialization["metadata"]["candidate"],
                                 "step": initialization["step"]}
        del initialization
    model = model.to(device)
    train_images, train_captions = load_coco_caption_split(
        DATASET / 'captions_train.json',
        image_ids=definition['image_ids']['train'],
    )
    val_images, val_captions = load_coco_caption_split(
        DATASET / 'captions_val.json',
        image_ids=definition['image_ids']['val'],
    )
    if train_images.keys() & val_images.keys():
        raise ValueError("Selected train and val images overlap")
    train_set = CaptionDataset(DATASET / "captions_train.json", train_images, train_captions,
                              model.transform, vocabulary, args.max_length,
                              initial_captions=initial_captions)
    val_set = CaptionDataset(DATASET / "captions_val.json", val_images, val_captions,
                            model.transform, vocabulary, args.max_length, first_only=True)
    test_set = None
    if args.test_every_epochs:
        test_images, test_captions = load_coco_caption_split(DATASET / "captions_test.json",
                                              image_ids=definition["image_ids"]["test"])
        test_set = CaptionDataset(DATASET / "captions_test.json", test_images, test_captions,
                                  model.transform, vocabulary, args.max_length, first_only=True)
    groups = model.optimizer_groups(args.lr, args.backbone_lr)
    loss_parameters = list(criterion.parameters())
    if loss_parameters:
        groups[0]["params"] = list(groups[0]["params"]) + loss_parameters
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=device.type == "cuda")
    scheduler = build_lr_scheduler(optimizer, protocol["lr_scheduler"])
    loader = DataLoader(
        train_set,
        batch_size=effective_batch,
        sampler=RandomSampler(train_set, generator=torch.Generator().manual_seed(args.seed)),
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=partial(collate_captions, pad_token_id=vocabulary.pad_token_id),
        num_workers=args.image_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.image_workers > 0,
        multiprocessing_context="spawn" if args.image_workers else None,
    )
    batches_per_epoch = len(loader)
    metadata = {"candidate": args.model, "split_set": split_identity,
                **model.experiment_metadata(args), "loss": loss_config,
                "vocabulary": vocabulary.tokens,
                "train_reference_sha256": sha256(DATASET / "captions_train.json"),
                "val_reference_sha256": sha256(DATASET / "captions_val.json"),
                "train_ids": sorted(train_images), "val_ids": sorted(val_images),
                "training": {"seed": args.seed, "batch_size": args.batch_size,
                             "effective_batch_size": effective_batch, "lr": args.lr,
                             "weight_decay": 0.01, "grad_clip": 1.0, "max_epochs": args.epochs,
                             "early_stopping": protocol["early_stopping"],
                             "warmup_steps": args.warmup_steps, "caption_pairs": len(train_set),
                             "shuffle": "DataLoader generator seeded with seed + epoch"}}
    # Preserve metadata of legacy runs; explicitly configured schedules are resumable.
    if scheduler_patience is not None or saved_scheduler is not None:
        metadata["training"]["lr_scheduler"] = dict(protocol["lr_scheduler"])
    if initialization_source is not None:
        metadata["initialization_checkpoint"] = initialization_source
    if pair_source is not None:
        metadata["refinement_data"] = pair_source
    if args.tokenizer in ("clip", "hf"):
        metadata["tokenizer"] = vocabulary.configuration
        metadata["condition"]["tokenizer"] = args.tokenizer
    if loss_parameters:
        metadata["parameters"]["loss_trainable"] = sum(
            (parameter.numel() for parameter in loss_parameters),
        )
    save_json(run / "config.json", {**metadata, "resources": resources,
                                   "evaluation_schedule": {"val_every_epochs": 1, "test_every_epochs": args.test_every_epochs,
                                                           "periodic_metrics": args.eval_metrics, "selection_split": "val"},
                                   "image_workers": args.image_workers,
                                   "input_pipeline": "torch Dataset and DataLoader",
                                   "fused_adamw": device.type == "cuda",
                                   "dtype": "bf16 autocast" if device.type == "cuda" else "float32"})
    first_step, best_score, history = 0, -1.0, []
    validation_history = []
    test_history = []
    if args.resume:
        first_step, best_score = restore_training_state(
            resume_state,
            model,
            optimizer,
            metadata,
            scheduler=scheduler,
            criterion=criterion,
        )
        del resume_state
        if (run / "history.json").exists():
            history = json.loads((run / "history.json").read_text())
            history = [item for item in history if item["step"] <= first_step]
    if args.resume and (run / "validation_history.json").exists():
        validation_history = [point for point in json.loads(
            (run / 'validation_history.json').read_text(),
        )
                              if point["step"] <= first_step]
    test_history_path = run / "test_history.json"
    if args.resume and test_history_path.exists():
        test_history = [point for point in json.loads(test_history_path.read_text())
                        if point["step"] <= first_step]
    log_event({"event": "start", "split_set": split_identity,
                      "train_images": len(train_images), "train_pairs": len(train_set),
                      "val_images": len(val_images), "max_epochs": args.epochs,
                      "early_stopping": protocol["early_stopping"], "condition": metadata["condition"],
                      "lr_scheduler": protocol["lr_scheduler"],
                      "parameters": metadata["parameters"], "resources": resources,
                      "resumed_from_step": first_step, "val_every_epochs": 1,
                      "test_every_epochs": args.test_every_epochs, "periodic_metrics": args.eval_metrics})
    if first_step % batches_per_epoch:
        raise ValueError("Resume requires an epoch-boundary checkpoint")
    start_epoch = first_step // batches_per_epoch
    last_evaluation = None
    # Every condition uses the same validation-based stopping rule and epoch cap.
    for epoch in range(start_epoch, args.epochs):
        epoch_result = train_one_epoch(model, loader, optimizer, criterion,
                                       device, args, epoch)
        completed = epoch_result["step"]
        history.extend(epoch_result["history"])
        evaluation_started = time.monotonic()
        last_evaluation = evaluate_training_split(model, val_set, vocabulary, args)
        evaluation_seconds = time.monotonic() - evaluation_started
        score = last_evaluation["scores"]["CIDEr_D"]
        previous_lrs = [group["lr"] for group in optimizer.param_groups]
        scheduler.step(score)
        current_lrs = [group["lr"] for group in optimizer.param_groups]
        validation_history.append({"step": completed, "epoch": epoch + 1,
                                   "scores": last_evaluation["scores"], "split_set": split_identity,
                                   "learning_rate": optimizer.param_groups[0]["lr"],
                                   "evaluation_seconds": evaluation_seconds})
        save_json(run / "validation_history.json", validation_history)
        if score > best_score:
            best_score = score
            save_checkpoint(
                run / 'best.pt',
                model,
                optimizer,
                metadata,
                completed,
                best_score,
                scheduler=scheduler,
                    criterion=criterion,
            )
        save_checkpoint(
            run / 'last.pt',
            model,
            optimizer,
            metadata,
            completed,
            best_score,
            scheduler=scheduler,
            criterion=criterion,
        )
        save_json(run / "history.json", history)
        stopping = early_stopping_status(
            validation_history, patience=protocol["early_stopping"]["patience_epochs"],
            min_delta=protocol["early_stopping"]["min_delta_raw"],
        )
        converged = stopping["should_stop"]
        log_event({"event":"validation_checkpoint", "step":completed, "epoch":epoch + 1,
                   "val":last_evaluation["scores"], "best_val_cider_d":best_score,
                   "checkpoint":"last.pt", "converged":converged,
                   "early_stopping": stopping,
                   "learning_rates": current_lrs,
                   "lr_reduced": any(after < before for before, after in zip(previous_lrs, current_lrs)),
                   "evaluation_seconds":evaluation_seconds})
        if args.test_every_epochs and (epoch + 1) % args.test_every_epochs == 0:
            evaluation_started = time.monotonic()
            test_result = evaluate_training_split(
                model,
                test_set,
                vocabulary,
                args,
                split='test',
            )
            evaluation_seconds = time.monotonic() - evaluation_started
            point = {"step": completed, "epoch": epoch + 1,
                     "scores": test_result["scores"], "split_set": split_identity,
                     "evaluated_images": test_result["coverage"]["evaluated_images"],
                     "evaluation_seconds": evaluation_seconds}
            test_history.append(point)
            save_json(test_history_path, test_history)
            log_event({"event": "periodic_test", **point, "checkpoint_selection": "val only"})
        if converged:
            break
    memory = {}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                  "allocator_limit_bytes": resources["allocator_limit_bytes"]}
    summary = {"candidate": args.model, "run": args.name,
               "status": "training finished; final test evaluation pending",
               "metadata": metadata, "resources": resources, "memory": memory,
               "dependencies": {name: importlib.metadata.version(
                   name,
               ) for name in ("torch", "timm")},
               "completed_steps": completed, "completed_epochs": epoch + 1,
               "converged": converged,
               "stop_reason": "early_stopping" if converged else "max_epochs",
               "resumed_from_step": first_step,
               "history": history,
               "best_val_cider_d": best_score, "early_stopping": stopping,
               "last_validation": last_evaluation, "elapsed_seconds": time.monotonic() - started,
               "artifacts": {"last_checkpoint": portable(run / "last.pt", ROOT),
                             "best_checkpoint": portable(run / "best.pt", ROOT)}}
    save_json(run / "training_summary.json", summary)
    log_event({"event":"training_finished", "final_test":"pending", "memory":memory})
    compact_checkpoint(run / "best.pt")
    return summary
