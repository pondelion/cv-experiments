"""Train (if learned) and test one 04xxx method.

A method config (configs/<id>.json) is merged over configs/base.json (nested
"model" dicts are merged too). ``--smoke`` runs a few steps on a few images
to check that everything runs end to end.

Usage (from the repository root):
    .venv/bin/python -u keypoint_detection/04_local_feature_detection/exp04004_arch_comparison/run.py \
        --config o1_harris_descriptor [--smoke] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from local_features.engine import Trainer  # noqa: E402
from local_features.models import build_model  # noqa: E402

REPOSITORY = HERE.parents[2]

SMOKE = {"steps": 2, "batch_size": 2, "grad_accumulation": 1, "num_workers": 0, "train_limit": 8, "val_pairs": 4,
         "log_every": 1, "val_every": 2, "test_every": 0, "num_samples": 2}


def load_config(name: str) -> dict:
    """Base config merged with the method config."""
    base = json.loads((HERE / "configs" / "base.json").read_text())
    method = json.loads((HERE / "configs" / f"{name}.json").read_text())
    model = {**base.get("model", {}), **method.get("model", {})}
    # Files of other runs (a teacher checkpoint, exported labels) are given relative to this folder.
    for key, value in model.items():
        if key.endswith(("_checkpoint", "_path")) and value is not None:
            model[key] = str(HERE / value)
    return {**base, **method, "model": model, "name": name}


def resolve_epochs(config: dict) -> None:
    """Turn the epoch-based settings into steps, keeping the shape of the official schedule.

    ``steps`` in a method config is the official length (optimizer steps). With ``epochs`` set,
    the run length becomes epochs x (training images / samples per optimizer step), and every
    step-based schedule value (warmup, step decay, the methods' own ``schedule_steps``) is scaled
    by new / official steps. Val, the HPatches test during training and early stopping are given
    in epochs too (``val_every_epochs``, ``test_every_epochs``, ``patience_epochs``).
    """
    if not config.get("epochs"):
        return
    images = len(json.loads((REPOSITORY / "datasets" / config["datasets"]["train"]).read_text())["file_names"])
    per_epoch = images / (config["batch_size"] * config.get("grad_accumulation", 1))  # optimizer steps per epoch
    steps = max(1, math.ceil(config["epochs"] * per_epoch))
    ratio = steps / config["steps"]
    for key in ("warmup_steps", "step_size"):
        if config.get(key):
            config[key] = max(1, round(config[key] * ratio))
    if config["model"].get("schedule_steps"):
        config["model"]["schedule_steps"] = steps
    config.update(official_steps=config["steps"], steps=steps, steps_per_epoch=per_epoch)
    if config["val_every"]:  # intermediate stages without val (MagicPoint) keep 0
        config["val_every"] = max(1, round(config["val_every_epochs"] * per_epoch))
        # 0 = test only once at the end (with the best-on-val checkpoint)
        config["test_every"] = round(config["test_every_epochs"] * per_epoch) if config["test_every_epochs"] else 0
        # whole number of val intervals (20 / 5 = 4 vals), so rounding cannot add an extra interval
        config["patience_steps"] = config["val_every"] * max(1, round(config["patience_epochs"] / config["val_every_epochs"]))


class SmallBenchmark:
    """First N items of a benchmark (smoke runs)."""

    def __init__(self, dataset, n: int) -> None:
        self.dataset, self.n = dataset, n

    def __len__(self) -> int:
        return min(self.n, len(self.dataset))

    def __getitem__(self, index: int):
        return self.dataset[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    resolve_epochs(config)
    if args.smoke:
        intermediate = config["val_every"] == 0
        config.update(SMOKE)
        config["val_every"] = 0 if intermediate else config["val_every"]
        config["model"].update(config.get("smoke_model", {}))
    torch.manual_seed(config["seed"])
    # Run name = config + backbone / training data / length (as exp01004 / exp00402), e.g.
    # o1_harris_descriptor_cnxtt_cocohomo2k_ep100; methods without training keep the config name.
    name = args.config + (f"_{config['run_tag']}" if config.get("run_tag") else "")
    out = Path(args.out) if args.out else HERE / "runs" / (name + ("_SMOKETEST" if args.smoke else ""))
    model = build_model(config)
    trainer = Trainer(config, model, out, REPOSITORY / "datasets", torch.device(args.device))
    if args.smoke:
        trainer.hpatches = SmallBenchmark(trainer.hpatches, 3)
        trainer.megadepth = SmallBenchmark(trainer.megadepth, 2)
    if model.trainable:
        trainer.train()
    if config["val_every"] == 0:  # intermediate stage (e.g. MagicPoint): weights only, no test
        return
    results = trainer.test()
    print(json.dumps({k: {m: round(v, 4) for m, v in s.items() if "auc" in m.lower() or "@" in m}
                      for k, s in results.items()}, indent=1))


if __name__ == "__main__":
    main()
