"""Training loop, model selection on the COCO val pairs and the final test (05xxx).

Same protocol as the 04xxx engine: COCO homography training pairs, the
val criterion = mean of the RANSAC homography-error AUCs at 1 / 3 / 5 px on
the 500 COCO val pairs, the test = COCO val pairs, HPatches and
MegaDepth-1500 with the exp05002 evaluation (fixed SIFT features for the
sparse methods: 1,024 points, 2,048 on MegaDepth). Rule-based methods skip
training. Training runs in fp32 unless ``"precision": "bf16"``.

Outputs in the run folder: ``config.json``, ``log.jsonl`` (wall-clock time in
every record), ``best.pt`` / ``last.pt``, ``test.json`` + per-pair jsonl,
``samples/`` (match images of a few val pairs + index.json).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CocoHomographyPairs
from .evaluate import evaluate_homography, evaluate_pose
from .models.base import ModelPairMatcher
from .shared04 import CocoHomographyVal, HPatches, MegaDepth1500, build_scheduler, draw_matches, now

BUDGET = {"coco_val": 1024, "hpatches": 1024, "megadepth1500": 2048}
VAL_KEY = "val_auc_mean"


class Trainer:
    """Train (if the method learns), select on val, test.

    Args:
        config: Merged run config (exp05004 configs/base.json + method config).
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
        self.log_file = self.out / "log.jsonl"

    def log(self, record: dict) -> None:
        """Append one record (with wall-clock time)."""
        with self.log_file.open("a") as f:
            f.write(json.dumps({"time": now(), **record}) + "\n")

    def matcher(self, benchmark: str) -> ModelPairMatcher:
        """The method as a pair matcher with the benchmark's keypoint budget."""
        return ModelPairMatcher(self.model, BUDGET[benchmark], self.device)

    @torch.no_grad()
    def validate(self) -> dict:
        """Homography AUCs on the COCO val pairs (the model-selection criterion)."""
        self.model.eval()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        summary, _ = evaluate_homography(self.matcher("coco_val"), self.val)
        summary[VAL_KEY] = float(np.mean([summary[f"H_error_ransac@{t}px"] for t in (1, 3, 5)]))
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.model.train()
        return summary

    @torch.no_grad()
    def test_hpatches(self) -> dict:
        """HPatches summary (also at intervals during training)."""
        self.model.eval()
        summary, _ = evaluate_homography(self.matcher("hpatches"), self.hpatches)
        self.model.train()
        return summary

    def train(self) -> None:
        """Step-based training with periodic val / test; keeps best.pt (val) and last.pt."""
        config = self.config
        train_set = CocoHomographyPairs(self.root / config["datasets"]["train"], self.root,
                                        view_size=tuple(config["view_size"]), photometric=config.get("photometric", True),
                                        limit=config.get("train_limit"),
                                        num_keypoints=config["train_keypoints"] if self.model.uses_features else None)
        loader = torch.utils.data.DataLoader(train_set, batch_size=config["batch_size"], shuffle=True,
                                             num_workers=config["num_workers"], drop_last=True,
                                             persistent_workers=config["num_workers"] > 0)
        optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[config["optimizer"]]
        optimizer = optimizer_class(self.model.optim_parameters(), lr=config["learning_rate"],
                                    weight_decay=config.get("weight_decay", 0.0))
        steps, accumulation = config["steps"], config.get("grad_accumulation", 1)
        scheduler = build_scheduler(optimizer, config, steps)
        best, step, started = -1.0, 0, time.time()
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
                with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                    enabled=config.get("precision") == "bf16" and self.device.type == "cuda"):
                    loss, logs = self.model.training_loss(batch, step)
                (loss / accumulation).backward()
                for key, value in {"loss": loss.item(), **logs}.items():
                    totals[key] = totals.get(key, 0.0) + value / accumulation
            if config.get("max_grad_norm"):
                torch.nn.utils.clip_grad_norm_(self.model.optim_parameters(), config["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % config["log_every"] == 0 or step == steps:
                self.log({"step": step, "lr": scheduler.get_last_lr()[0], "seconds": time.time() - started, **totals})
            if step % config["val_every"] == 0 or step == steps:
                summary = self.validate()
                self.log({"step": step, "split": "val", **summary})
                state = {"model": self.model.state_dict(), "step": step, "val": summary[VAL_KEY]}
                torch.save(state, self.out / "last.pt")
                if summary[VAL_KEY] > best:
                    best = summary[VAL_KEY]
                    torch.save(state, self.out / "best.pt")
            if config.get("test_every") and step % config["test_every"] == 0 and step != steps:
                self.log({"step": step, "split": "test_hpatches", **self.test_hpatches()})

    @torch.no_grad()
    def test(self, benchmarks: tuple[str, ...] = ("coco_val", "hpatches", "megadepth1500")) -> dict:
        """Final test with best.pt (learned methods) on all benchmarks; also saves sample images."""
        if self.model.trainable:
            state = torch.load(self.out / "best.pt", map_location=self.device, weights_only=True)
            self.model.load_state_dict(state["model"])
        self.model.eval()
        results = {}
        for name in benchmarks:
            if name == "megadepth1500":
                summary, records = evaluate_pose(self.matcher(name), self.megadepth)
            else:
                summary, records = evaluate_homography(self.matcher(name), self.val if name == "coco_val"
                                                       else self.hpatches)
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
        folder = self.out / "samples"
        folder.mkdir(exist_ok=True)
        matcher, index = self.matcher("coco_val"), []
        for i in range(min(self.config.get("num_samples", 6), len(self.val))):
            pair = self.val[i]
            result = matcher(pair.image0, pair.image1)
            canvas = draw_matches(pair.image0, pair.image1, result.points0, result.points1, pair.homography)
            name = f"val_{i:02d}.jpg"
            cv2.imwrite(str(folder / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
            index.append({"file": name, "pair": pair.name, "num_matches": len(result.points0)})
        (folder / "index.json").write_text(json.dumps(index, indent=1) + "\n")
