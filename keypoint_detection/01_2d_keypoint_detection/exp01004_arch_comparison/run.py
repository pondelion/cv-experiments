"""Inspect configurations or explicitly run image-only keypoint experiments."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
sys.path.insert(0, os.environ.get("CV_KEYPOINT_LIB", str(TASK / "lib_common")))


def main() -> None:
    """Dispatch configuration, training, and prediction commands."""
    from keypoints.config import load_config
    from keypoints.config.implementation import require_aligned_implementation

    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    describe = subcommands.add_parser(
        "describe", help="Read config only; no torch, image, model, or GPU"
    )
    describe.add_argument("--config", type=Path, required=True)
    training = subcommands.add_parser("train")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--output-dir", type=Path, required=True)
    prediction = subcommands.add_parser("predict")
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument(
        "--config",
        type=Path,
        help="Required for official implementation checkpoints",
    )
    prediction.add_argument("--output-dir", type=Path, required=True)
    prediction.add_argument("--split", choices=("val", "test"), default="val")
    prediction.add_argument("--batch-size", type=int, default=2)
    for command in (training, prediction):
        command.add_argument(
            "--execute",
            action="store_true",
            help="Explicitly allow model execution",
        )
        command.add_argument(
            "--device",
            default="cpu",
            help="Device to use; never selects CUDA automatically",
        )
        command.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.command == "describe":
        config = load_config(args.config)
        print(json.dumps(config, indent=2))
        return
    if not args.execute:
        parser.error(
            "Model execution requires --execute; "
            "use describe for metadata-only inspection"
        )
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "train":
        selected_config = load_config(args.config)
        try:
            require_aligned_implementation(selected_config)
        except ValueError as error:
            parser.error(str(error))
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from keypoints.engine import predict, train

    if args.command == "train":
        config = load_config(args.config)
        if config.get("backend") == "ultralytics":
            from keypoints.integrations.ultralytics.pipeline import (
                train_official,
            )

            train_official(ROOT, config, args.output_dir, args.device)
        else:
            train(ROOT, config, args.output_dir, args.device)
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        if args.config is not None:
            config = load_config(args.config)
            if config.get("backend") != "ultralytics":
                parser.error(
                    "--config on predict selects the official backend"
                )
            from keypoints.integrations.ultralytics.pipeline import (
                predict_official,
            )

            predict_official(
                ROOT,
                config,
                args.checkpoint,
                args.output_dir,
                args.split,
                args.device,
                args.batch_size,
            )
            return
        predict(
            ROOT,
            args.checkpoint,
            args.output_dir,
            args.split,
            args.device,
            args.batch_size,
        )


if __name__ == "__main__":
    main()
