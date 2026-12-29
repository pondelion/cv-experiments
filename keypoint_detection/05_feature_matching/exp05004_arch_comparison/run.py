"""Train (if learned) and test one 05xxx method.

A method config (configs/<id>.json) is merged over configs/base.json (nested
"model" dicts too). ``--smoke`` runs a few steps on a few images and a few
test pairs to check that everything runs end to end.

Usage (from the repository root):
    .venv/bin/python -u keypoint_detection/05_feature_matching/exp05004_arch_comparison/run.py \
        --config p2_lightglue [--smoke] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from feature_matching.engine import Trainer  # noqa: E402
from feature_matching.models import build_model  # noqa: E402

REPOSITORY = HERE.parents[2]

SMOKE = {"steps": 2, "batch_size": 2, "grad_accumulation": 1, "num_workers": 0, "train_limit": 8, "val_pairs": 2,
         "log_every": 1, "val_every": 2, "test_every": 0, "num_samples": 1}


def load_config(name: str) -> dict:
    """Base config merged with the method config."""
    base = json.loads((HERE / "configs" / "base.json").read_text())
    method = json.loads((HERE / "configs" / f"{name}.json").read_text())
    return {**base, **method, "model": {**base.get("model", {}), **method.get("model", {})}, "name": name}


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
    parser.add_argument("--model", default="{}", help='JSON merged into config["model"] (e.g. a smaller input '
                                                      "for CPU smoke runs)")
    args = parser.parse_args()
    config = load_config(args.config)
    config["model"].update(json.loads(args.model))
    if args.smoke:
        config.update(SMOKE)
    torch.manual_seed(config["seed"])
    out = Path(args.out) if args.out else HERE / "runs" / (args.config + ("_SMOKETEST" if args.smoke else ""))
    model = build_model(config)
    trainer = Trainer(config, model, out, REPOSITORY / "datasets", torch.device(args.device))
    if args.smoke:
        trainer.hpatches = SmallBenchmark(trainer.hpatches, 2)
        trainer.megadepth = SmallBenchmark(trainer.megadepth, 1)
    if model.trainable:
        trainer.train()
    results = trainer.test()
    print(json.dumps({k: {m: round(v, 4) for m, v in s.items() if "@" in m and "/" not in m}
                      for k, s in results.items()}, indent=1))


if __name__ == "__main__":
    main()
