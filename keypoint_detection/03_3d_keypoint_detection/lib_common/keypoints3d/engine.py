"""Training loop shared by every 03xxx method.

One run = one configuration. The loop knows nothing about the methods:
it calls the ``PointModel`` hooks (fit_statistics, optim_parameters,
compute_loss, update_state, after_optimizer_step). Selection is on the
validation set only (lowest MPJPE; S0: lowest 2D pixel error); the test set
is scored at intervals for the curves and once with the best checkpoint.

Lifting methods (O3, P1, P7, P8) train on ground-truth 2D points and are
scored on the frozen 2D stage's predictions (``two_d_stage``) and, as an
upper bound of the lifting part, on ground-truth 2D (``gt2d_*`` keys).
"""

from __future__ import annotations

import datetime
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PointCropDataset
from .metrics import joint_errors
from .models import build_model
from .models.lifting import LiftingModel, load_two_d_stage
from .schema import load_schema
from .visualization import render_panel

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def log(path: Path, kind: str, values: dict) -> None:
    """Append one JSON line with wall-clock time and print it.

    Args:
        path: Log file.
        kind: Record type (train, epoch, val, test, ...).
        values: Payload.
    """
    record = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "kind": kind, **values}
    line = json.dumps(record)
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


def make_dataset(config: dict, split: str, schema, training: bool, load_images: bool) -> PointCropDataset:
    """Dataset of one split from the run configuration.

    Args:
        config: Run configuration with resolved paths.
        split: train / val / test.
        schema: Point definition.
        training: Enable flips.
        load_images: Decode images.

    Returns:
        The dataset.
    """
    spec = config["datasets"][split]
    mean, std = config.get("image_mean", IMAGENET[0]), config.get("image_std", IMAGENET[1])
    return PointCropDataset(
        spec["set"], spec["image_root"], schema, tuple(config["input_size"]), config.get("padding", 1.25),
        mean, std, training, config.get("flip_probability", 0.5), spec.get("limit"),
        load_images=load_images, perspective_center=config.get("perspective_center", False),
    )


def stack_dataset(dataset: PointCropDataset) -> dict[str, np.ndarray]:
    """All label arrays of a dataset (images skipped) for fit_statistics.

    Args:
        dataset: Dataset built with ``load_images=False, training=False``.

    Returns:
        Key -> (N, ...) array.
    """
    items = [dataset[i] for i in range(len(dataset))]
    return {k: torch.stack([it[k] for it in items]).numpy() for k in items[0] if k != "images"}


def to_device(batch: dict, device: torch.device) -> dict:
    """Move every tensor of a batch."""
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, dataset: PointCropDataset, device: torch.device, batch_size: int, workers: int) -> dict:
    """Score a dataset.

    Args:
        model: The model (eval mode is set here).
        dataset: Evaluation dataset (no flips).
        device: Device.
        batch_size: Batch size.
        workers: Loader workers.

    Returns:
        For 3D models: mpjpe, pa_mpjpe (mm) and ``predictions`` (id ->
        (K, 3) relative points in the set's camera frame). For S0:
        pixel_error (mean over points inside the crop).
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    preds, gts, ids, pixel_sum, pixel_count = [], [], [], 0.0, 0
    for cpu_batch in loader:
        batch = to_device(cpu_batch, device)
        output = model(batch)
        if model.task == "2d":
            size = torch.tensor(dataset.input_size[::-1], device=device, dtype=torch.float32)
            error = ((output["coordinates"] - batch["coordinates"]) * size).norm(dim=-1)
            inside = batch["inside"].float()
            pixel_sum += float((error * inside).sum())
            pixel_count += float(inside.sum())
            continue
        # Back to the set's camera frame: x = view^T x'  (row vectors: x' @ view).
        view = batch["view"]
        preds.append((output["relative"].float() @ view).cpu().numpy())
        gts.append((batch["points"] @ view).cpu().numpy())
        ids.extend(batch["annotation_id"].tolist())
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if model.task == "2d":
        return {"pixel_error": pixel_sum / max(pixel_count, 1)}
    pred, gt = np.concatenate(preds), np.concatenate(gts)
    errors = joint_errors(pred, gt)
    return {
        "mpjpe": float(errors["mpjpe"].mean()),
        "pa_mpjpe": float(errors["pa_mpjpe"].mean()),
        "predictions": dict(zip(ids, pred)),
    }


def score_all(model, dataset, device, config) -> tuple[dict, dict]:
    """Metrics for every input mode of the model.

    Returns:
        (metrics without predictions, predictions of the main mode).
    """
    batch_size, workers = config.get("eval_batch_size", 32), config.get("num_workers", 0)
    main = evaluate(model, dataset, device, batch_size, workers)
    predictions = main.pop("predictions", {})
    if isinstance(model, LiftingModel) and model.stage is not None:
        model.use_stage = False
        upper = evaluate(model, dataset, device, batch_size, workers)
        model.use_stage = True
        main.update({f"gt2d_{k}": v for k, v in upper.items() if k != "predictions"})
    return main, predictions


def build_optimizer(model, config: dict, steps_per_epoch: int):
    """Optimizer and per-step scheduler from the configuration.

    Schedules: ``cosine`` (common recipe, per step over all epochs),
    ``exponential_epoch`` (lr * gamma per epoch, FMPose3D), and
    ``exponential_step`` (lr * gamma ** (step / decay_steps), SimpleBaseline).

    Returns:
        (optimizer, scheduler).
    """
    parameters = model.optim_parameters()
    lr, wd = config.get("learning_rate", 1e-3), config.get("weight_decay", 0.01)
    if config.get("optimizer", "AdamW") == "Adam":
        optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=wd, amsgrad=config.get("amsgrad", False))
    else:
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=wd)
    total = config["epochs"] * steps_per_epoch
    kind = config.get("scheduler", "cosine")
    if kind == "cosine":
        factor = lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total))  # noqa: E731
    elif kind == "exponential_epoch":
        # After n epochs: every ``large_decay_every``-th epoch multiplies by
        # ``lr_gamma_large`` instead of ``lr_gamma`` (FMPose3D: 0.8 / 5, 0.98).
        every = config.get("large_decay_every", 0)
        large = config.get("lr_gamma_large", config["lr_gamma"])

        def factor(s: int) -> float:
            n = s // steps_per_epoch
            k = n // every if every else 0
            return large**k * config["lr_gamma"] ** (n - k)
    elif kind == "exponential_step":
        factor = lambda s: config["lr_gamma"] ** (s / config["lr_decay_steps"])  # noqa: E731
    else:
        raise ValueError(f"Unknown scheduler {kind!r}")
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def save_samples(model, dataset: PointCropDataset, predictions: dict, out_dir: Path, count: int) -> None:
    """JPEG panels of evenly spaced samples and their index.json.

    Args:
        model: Model (for the schema).
        dataset: Test dataset (images loaded).
        predictions: Annotation id -> relative points in the set's frame.
        out_dir: Folder to write.
        count: Number of samples.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    mean, std = dataset.mean, dataset.std
    index = []
    for i in np.linspace(0, len(dataset) - 1, count).astype(int):
        item = dataset[int(i)]
        aid = int(item["annotation_id"])
        if aid not in predictions:
            continue
        view = item["view"].numpy()
        image = ((item["images"].permute(1, 2, 0).numpy() * std + mean) * 255).clip(0, 255).astype(np.uint8)
        # Predictions are stored in the set's frame; draw in the crop's frame.
        panel = render_panel(image, item["intrinsics"].numpy(), item["points"].numpy(), predictions[aid] @ view.T,
                             model.schema.root_indices, model.schema.edges)
        name = f"{aid}.jpg"
        panel.save(out_dir / name, quality=85)
        index.append({"file": name, "annotation_id": aid})
    (out_dir / "index.json").write_text(json.dumps(index, indent=1) + "\n")


def train(config: dict, output_dir: Path, device_name: str) -> dict:
    """Run one configuration end to end.

    Args:
        config: Run configuration with resolved paths.
        output_dir: New run folder.
        device_name: torch device.

    Returns:
        Final test metrics of the best checkpoint.
    """
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    log_path = output_dir / "log.jsonl"
    seed = config.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device_name)
    started = time.monotonic()

    schema = load_schema(config["schema"])
    model = build_model(schema, config)
    stats_set = make_dataset(config, "train", schema, training=False, load_images=False)
    model.fit_statistics(stack_dataset(stats_set))
    del stats_set
    train_set = make_dataset(config, "train", schema, training=True, load_images=model.needs_images)
    if config.get("two_d_stage"):
        stage_spec = config["two_d_stage"]
        stage_config = json.loads(Path(stage_spec["config"]).read_text())
        model.attach_stage(load_two_d_stage(schema, stage_config, Path(stage_spec["checkpoint"])))
    model.to(device)
    val_set = make_dataset(config, "val", schema, training=False, load_images=model.needs_images)
    test_set = make_dataset(config, "test", schema, training=False, load_images=model.needs_images)
    workers = config.get("num_workers", 0)
    loader = DataLoader(train_set, batch_size=config.get("batch_size", 16), shuffle=True, drop_last=True,
                        num_workers=workers, generator=torch.Generator().manual_seed(seed),
                        persistent_workers=workers > 0)
    optimizer, scheduler = build_optimizer(model, config, len(loader))
    log(log_path, "start", {"train": len(train_set), "val": len(val_set), "test": len(test_set),
                            "steps_per_epoch": len(loader), "setup_seconds": round(time.monotonic() - started, 1)})
    key = "pixel_error" if model.task == "2d" else "mpjpe"
    best, step = math.inf, 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_started, sums, count = time.monotonic(), {}, 0
        for cpu_batch in loader:
            batch = to_device(cpu_batch, device)
            output = model(batch)
            losses = model.compute_loss(output, batch)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError(f"Non-finite loss at step {step}: {losses}")
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            if config.get("max_grad_norm", 1.0) is not None:
                torch.nn.utils.clip_grad_norm_(model.optim_parameters(), config.get("max_grad_norm", 1.0))
            optimizer.step()
            scheduler.step()
            model.update_state()
            extra = model.after_optimizer_step(output)
            step += 1
            values = {**{k: float(v.detach()) for k, v in losses.items()}, **extra}
            for name, value in values.items():
                sums[name] = sums.get(name, 0.0) + value
            count += 1
            if step == 1 or step % config.get("log_every", 100) == 0:
                log(log_path, "train", {"step": step, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **values})
        log(log_path, "epoch", {"epoch": epoch, "step": step, "seconds": round(time.monotonic() - epoch_started, 1),
                                **{k: v / max(count, 1) for k, v in sums.items()}})
        if epoch % config.get("val_every", 1) == 0 or epoch == config["epochs"]:
            metrics, _ = score_all(model, val_set, device, config)
            log(log_path, "val", {"epoch": epoch, "step": step, **metrics})
            if metrics[key] < best:
                best = metrics[key]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": metrics}, output_dir / "best.pt")
        if config.get("test_every") and epoch % config["test_every"] == 0 and epoch != config["epochs"]:
            metrics, _ = score_all(model, test_set, device, config)
            log(log_path, "test_interval", {"epoch": epoch, "step": step, **metrics})

    state = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    metrics, predictions = score_all(model, test_set, device, config)
    log(log_path, "test_best", {"best_epoch": state["epoch"], **metrics})
    final = {"best_epoch": state["epoch"], "val": state["val"], "test": metrics,
             "total_seconds": round(time.monotonic() - started, 1)}
    (output_dir / "metrics.json").write_text(json.dumps(final, indent=2) + "\n")
    if predictions:
        (output_dir / "test_predictions.json").write_text(json.dumps(
            [{"id": int(i), "joints_3d": np.round(p, 5).tolist()} for i, p in predictions.items()]) + "\n")
        sample_set = make_dataset(config, "test", schema, training=False, load_images=True)
        save_samples(model, sample_set, predictions, output_dir / "samples", config.get("num_samples", 8))
    return final
