"""Training loop, model selection on the COCO val pairs and the final test.

Every method uses the same data (COCO homography views), the same val
criterion (mean of the RANSAC homography-error AUCs at 1 / 3 / 5 px on the
500 COCO val pairs) and the same test (HPatches, MegaDepth-1500, exp04002).
Rule-based methods skip training and are only tested. Training runs in fp32
unless the config sets ``"precision": "bf16"`` (autocast on CUDA, as in the
official training of RIPE); evaluation is always fp32.

Outputs (same layout as exp01004): run folder ``runs/<name>/`` with
``history.jsonl`` (one record per log / eval, with wall-clock time, elapsed
seconds and epoch), ``best.pt`` / ``last.pt``, ``test.json`` (+ per-pair
jsonl); match images in ``results/samples/<name>/`` (+ index.json). Printed
lines are the run's text log (``runs/<name>.log``, stdout of the run).
"""

from __future__ import annotations

import datetime
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .benchmarks import CocoHomographyVal, HPatches, MegaDepth1500
from .data import CocoHomographyTrain
from .evaluate import evaluate_hpatches, evaluate_megadepth, extract_and_match
from .metrics import symmetric_transfer_error

BUDGET = {"coco_val": 1024, "hpatches": 1024, "megadepth1500": 2048}
VAL_KEY = "val_auc_mean"


def now() -> str:
    """ISO wall-clock time."""
    return datetime.datetime.now().isoformat(timespec="seconds")


def extractor_of(model, budget: int):
    """Callable image (1, 3, H, W) -> features, as the exp04002 evaluation expects."""
    def run(image: torch.Tensor) -> dict:
        return model.extract(image, budget)
    return run


def build_scheduler(optimizer, config: dict, steps: int):
    """LambdaLR from config["scheduler"]: constant / step / multistep / cosine / linear (+ warmup steps)."""
    kind = config.get("scheduler", "constant")
    warmup = config.get("warmup_steps", 0)

    def factor(step: int) -> float:
        scale = min(1.0, (step + 1) / warmup) if warmup else 1.0
        if kind == "step":
            scale *= config.get("gamma", 0.5) ** (step // config["step_size"])
        elif kind == "multistep":  # decay by gamma at each milestone, given as a fraction of all steps
            scale *= config.get("gamma", 0.5) ** sum(step >= f * steps for f in config["milestone_fractions"])
        elif kind == "cosine":  # down to final_lr_ratio (default 0), as CosineAnnealingLR's eta_min
            final = config.get("final_lr_ratio", 0.0)
            scale *= final + (1 - final) * 0.5 * (1 + math.cos(math.pi * min(step, steps) / steps))
        elif kind == "linear":
            final = config.get("final_lr_ratio", 0.0)
            scale *= 1 - (1 - final) * min(step, steps) / steps
        return scale

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def draw_matches(image0: torch.Tensor, image1: torch.Tensor, pts0: np.ndarray, pts1: np.ndarray,
                 homography: np.ndarray) -> np.ndarray:
    """Side-by-side views with matches: green within 3 px of the true homography, red otherwise.

    Args:
        image0 / image1: (3, H, W) in [0, 1].

    Returns:
        (H, W0 + W1, 3) BGR uint8.
    """
    canvas = np.concatenate([image0.permute(1, 2, 0).numpy(), image1.permute(1, 2, 0).numpy()], 1)
    canvas = cv2.cvtColor((canvas * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    offset = image0.shape[-1]
    errors = symmetric_transfer_error(pts0, pts1, homography) if len(pts0) else np.zeros(0)
    for (x0, y0), (x1, y1), error in zip(pts0, pts1, errors):
        color = (0, 200, 0) if error < 3 else (0, 0, 230)
        cv2.line(canvas, (int(x0), int(y0)), (int(x1) + offset, int(y1)), color, 1, cv2.LINE_AA)
    return canvas


class Trainer:
    """Train (if the method learns), select on val, test.

    Args:
        config: Merged run config (see exp04004 configs/base.json).
        model: The method.
        out: Run folder.
        datasets_root: ``datasets/``.
        device: Device.
    """

    def __init__(self, config: dict, model, out: Path, datasets_root: Path, device: torch.device) -> None:
        self.config, self.model, self.out, self.device = config, model.to(device), Path(out), device
        self.root = Path(datasets_root)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        sets = config["datasets"]
        self.val = CocoHomographyVal(self.root / sets["val"], self.root, limit=config.get("val_pairs"))
        self.hpatches = HPatches(self.root / sets["hpatches"])
        self.megadepth = MegaDepth1500(self.root / sets["megadepth1500"])
        self.log_file = self.out / "history.jsonl"
        self.started = time.time()

    def log(self, record: dict) -> None:
        """Append one record (wall-clock time, elapsed seconds, epoch) to history.jsonl and print it.

        The printed line ("[split] {json}") goes to runs/<name>.log, the stdout of the run (as in exp01004).
        """
        head = {"time": now(), "elapsed_s": round(time.time() - self.started, 1)}
        if "step" in record and self.config.get("steps_per_epoch"):
            head["epoch"] = round(record["step"] / self.config["steps_per_epoch"], 3)
        record = {**head, **record}
        with self.log_file.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[{record.get('split', 'train')}] {json.dumps(record)}", flush=True)

    @torch.no_grad()
    def validate(self) -> dict:
        """Homography AUCs on the COCO val pairs (the model-selection criterion)."""
        self.model.eval()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        summary, _ = evaluate_hpatches(extractor_of(self.model, BUDGET["coco_val"]), self.val, self.device)
        summary[VAL_KEY] = float(np.mean([summary[f"H_error_ransac@{t}px"] for t in (1, 3, 5)]))
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.model.train()
        return summary

    @torch.no_grad()
    def test_hpatches(self) -> tuple[dict, list]:
        """HPatches (also run at intervals during training)."""
        self.model.eval()
        result = evaluate_hpatches(extractor_of(self.model, BUDGET["hpatches"]), self.hpatches, self.device)
        self.model.train()
        return result

    def train(self) -> None:
        """Step-based training with periodic val / test; keeps best.pt (val) and last.pt."""
        config = self.config
        if config.get("train_data") == "synthetic_shapes":  # SuperPoint stage 1 (MagicPoint pre-training)
            from .synthetic_shapes import SyntheticShapesTrain
            train_set = SyntheticShapesTrain(self.root / config["synthetic_cache"], limit=config.get("train_limit"))
        else:
            train_set = CocoHomographyTrain(self.root / config["datasets"]["train"], self.root,
                                            view_size=tuple(config["view_size"]), n_views=self.model.n_views,
                                            photometric=config.get("photometric", True),
                                            limit=config.get("train_limit"), source_crop=config.get("source_crop"))
        loader = torch.utils.data.DataLoader(train_set, batch_size=config["batch_size"], shuffle=True,
                                             num_workers=config["num_workers"], drop_last=True,
                                             persistent_workers=config["num_workers"] > 0)
        optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[config["optimizer"]]
        optimizer = optimizer_class(self.model.optim_parameters(), lr=config["learning_rate"],
                                    weight_decay=config.get("weight_decay", 0.0))
        steps, accumulation = config["steps"], config.get("grad_accumulation", 1)
        scheduler = build_scheduler(optimizer, config, steps)
        best, best_step, step, started = -1.0, 0, 0, time.time()
        anchor, anchor_step = -1.0, 0  # val at the last clear improvement (early stopping)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.model.train()
        iterator = iter(loader)
        while step < steps:
            totals: dict = {}
            for _ in range(accumulation):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
                # "precision": "bf16" = bf16 autocast of the forward (methods whose official training uses it);
                # CUDA only (the CPU oneDNN here has no bf16 backward), CPU smoke runs stay fp32
                with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                    enabled=config.get("precision") == "bf16" and self.device.type == "cuda"):
                    loss, logs = self.model.training_loss(batch, step)
                (loss / accumulation).backward()
                for key, value in logs.items():
                    totals[key] = totals.get(key, 0.0) + value / accumulation
            if config.get("max_grad_norm"):
                torch.nn.utils.clip_grad_norm_(self.model.optim_parameters(), config["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if hasattr(self.model, "after_optimizer_step"):
                self.model.after_optimizer_step(step)
            if step % config["log_every"] == 0 or step == steps:
                self.log({"step": step, "lr": scheduler.get_last_lr()[0], "seconds": time.time() - started, **totals})
            if not config["val_every"]:
                # Intermediate stage without descriptors (MagicPoint): no val; the last weights are kept.
                if step == steps:
                    state = {"model": self.model.state_dict(), "step": step}
                    torch.save(state, self.out / "last.pt")
                    torch.save(state, self.out / "best.pt")
            elif step % config["val_every"] == 0 or step == steps:
                summary = self.validate()
                # best.pt = highest val so far (checkpoint selection unchanged). Early stopping counts from the
                # last *clear* improvement: val above the score at that point by min_improvement (relative,
                # e.g. 0.01 = +1%), so that small noisy gains on a plateau do not reset the patience.
                improved = summary[VAL_KEY] > best
                if improved:
                    best, best_step = summary[VAL_KEY], step
                clear = summary[VAL_KEY] > anchor * (1 + config.get("min_improvement", 0.0))
                if clear:
                    anchor, anchor_step = summary[VAL_KEY], step
                # Early-stopping state in every val record: best so far, and how long until the run stops
                # if val does not clearly improve (patience_steps = patience_epochs in steps).
                per_epoch = config.get("steps_per_epoch") or 1
                patience = config.get("patience_steps")
                left = None if not patience else max(0, anchor_step + patience - step)
                stopping = patience is not None and not clear and left == 0
                self.log({"step": step, "split": "val", **summary, "improved": improved, "best_val": best,
                          "best_step": best_step, "best_epoch": round(best_step / per_epoch, 3),
                          "clear_improvement": clear, "clear_best_val": anchor,
                          "clear_best_epoch": round(anchor_step / per_epoch, 3),
                          "epochs_since_clear_best": round((step - anchor_step) / per_epoch, 3),
                          "epochs_until_early_stop": None if left is None else round(left / per_epoch, 3),
                          "early_stop": stopping})
                state = {"model": self.model.state_dict(), "step": step, "val": summary[VAL_KEY]}
                torch.save(state, self.out / "last.pt")
                if improved:
                    torch.save(state, self.out / "best.pt")
                if stopping:  # no clear improvement for patience_steps (patience_epochs) steps
                    break
            if config.get("test_every") and step % config["test_every"] == 0 and step != steps:
                summary, _ = self.test_hpatches()
                self.log({"step": step, "split": "test_hpatches", **summary})

    @torch.no_grad()
    def test(self, benchmarks: tuple[str, ...] = ("coco_val", "hpatches", "megadepth1500")) -> dict:
        """Final test with best.pt (learned methods) on all benchmarks; also saves sample images."""
        if self.model.trainable:
            state = torch.load(self.out / "best.pt", map_location=self.device, weights_only=True)
            self.model.load_state_dict(state["model"])
        self.model.eval()
        results = {}
        for name in benchmarks:
            extractor = extractor_of(self.model, BUDGET[name])
            if name == "megadepth1500":
                summary, records = evaluate_megadepth(extractor, self.megadepth, self.device)
            else:
                dataset = self.val if name == "coco_val" else self.hpatches
                summary, records = evaluate_hpatches(extractor, dataset, self.device)
            results[name] = summary
            with (self.out / f"test_{name}.pairs.jsonl").open("w") as f:
                f.writelines(json.dumps(r) + "\n" for r in records)
            self.log({"split": f"final_{name}", **summary})
        (self.out / "test.json").write_text(json.dumps(results, indent=1) + "\n")
        self.save_samples()
        return results

    @torch.no_grad()
    def save_samples(self) -> None:
        """Match images of the first val pairs (JPEG) and an index for the results site."""
        folder = self.out.parent.parent / "results" / "samples" / self.out.name  # <exp>/results/samples/<name>/
        folder.mkdir(parents=True, exist_ok=True)
        index = []
        for i in range(min(self.config.get("num_samples", 6), len(self.val))):
            pair = self.val[i]
            pts0, pts1, info = extract_and_match(extractor_of(self.model, BUDGET["coco_val"]), pair.image0,
                                                 pair.image1, self.device)
            canvas = draw_matches(pair.image0, pair.image1, pts0, pts1, pair.homography)
            name = f"val_{i:02d}.jpg"
            cv2.imwrite(str(folder / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
            index.append({"file": name, "pair": pair.name, "num_matches": info["num_matches"]})
        (folder / "index.json").write_text(json.dumps(index, indent=1) + "\n")
