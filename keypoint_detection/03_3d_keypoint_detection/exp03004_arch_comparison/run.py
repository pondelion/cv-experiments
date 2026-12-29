"""Train and score one exp03004 configuration.

A method config holds only what differs from ``configs/base.json`` (the
common recipe); ``"base"`` names the file it extends. Paths in configs are
relative to the repository root.

Usage (from the repository root):
    .venv/bin/python -u keypoint_detection/03_3d_keypoint_detection/exp03004_arch_comparison/run.py \
        --config o1_direct_regression --device cuda
    # Code check only: 8 objects per split, 1 epoch, CPU.
    .venv/bin/python ... run.py --config o1_direct_regression --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "lib_common"))

from keypoints3d.engine import train  # noqa: E402

PATH_KEYS = ("schema", "body_model_dir", "nlf_canonical", "nlf_gps")


def load_config(name: str) -> dict:
    """Read a config and the base files it extends (later keys win).

    Args:
        name: File stem in ``configs/``.

    Returns:
        Merged configuration with ``run_name``.
    """
    config = json.loads((HERE / "configs" / f"{name}.json").read_text())
    if "base" in config:
        base = load_config(config.pop("base"))
        base.pop("run_name", None)
        config = {**base, **config}
    config.setdefault("run_name", name)
    return config


def resolve(config: dict) -> dict:
    """Make every path absolute (relative to the repository root)."""
    out = dict(config)
    for key in PATH_KEYS:
        if key in out:
            out[key] = str(REPOSITORY / out[key])
    out["datasets"] = {
        split: {**spec, "set": str(REPOSITORY / spec["set"]), "image_root": str(REPOSITORY / spec["image_root"])}
        for split, spec in config["datasets"].items()
    }
    if out.get("two_d_stage"):
        out["two_d_stage"] = {k: str(REPOSITORY / v) for k, v in out["two_d_stage"].items()}
    return out


def main() -> None:
    """Parse arguments and train."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="config file stem in configs/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="8 objects per split, 1 epoch")
    parser.add_argument("--output", help="run folder (default runs/<run_name>)")
    parser.add_argument("--two-d-stage", help="S0 run folder to use instead of the config's (repo-relative)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.two_d_stage:
        config["two_d_stage"] = {"config": f"{args.two_d_stage}/config.json",
                                 "checkpoint": f"{args.two_d_stage}/best.pt"}
    if args.smoke:
        config.update(epochs=1, num_workers=0, batch_size=4, eval_batch_size=4, num_samples=2,
                      run_name=config["run_name"] + "_SMOKETEST")
        for spec in config["datasets"].values():
            spec["limit"] = 8
        # Prepared files that do not exist yet are left out of a code check.
        for key in PATH_KEYS[2:]:
            if key in config and not (REPOSITORY / config[key]).exists():
                print(f"smoke: {config.pop(key)} missing, {key} left out")
        if config.get("two_d_stage") and not (REPOSITORY / config["two_d_stage"]["checkpoint"]).exists():
            print("smoke: 2D stage missing, lifting evaluated on ground-truth 2D only")
            config.pop("two_d_stage")
    output = Path(args.output) if args.output else HERE / "runs" / config["run_name"]
    print(json.dumps(train(resolve(config), output, args.device), indent=2))


if __name__ == "__main__":
    main()
