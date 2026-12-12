"""Shared caption experiment CLI with one model-independent command surface."""

import argparse
import json
import math
from pathlib import Path
import re

import torch

from . import ROOT, ANNOTATIONS as DATASET
from .data.io import portable, save_json
from .data.splits import DEFAULT_SET, load_split_set, provenance
from .evaluation import METRICS
from .losses import LOSS_BUILDERS
from .models import MODEL_BUILDERS
from .models.transformer_captioner import DEFAULT_BACKBONE
from .reporting import render_results
from .engine.trainer import train
from .engine.inference import run_prediction, prepare_refinement_pairs


def run_conditions(args: argparse.Namespace) -> None:
    """Run registered backbone and freeze-policy conditions sequentially.

    Args:
        args: Shared resource limits and split-set selection.

    Raises:
        RuntimeError: A condition fails; no fallback changes its training settings.
    """
    import os
    import subprocess

    experiment = args.experiment
    definition = load_split_set(args.split_set)
    identity = provenance(definition)
    configuration = json.loads((experiment / "conditions.json").read_text())
    progress_path = experiment / "runs/comparison_progress.json"
    progress = {"split_set": identity, "image_size": configuration["image_size"], "conditions": []}
    for condition in configuration["conditions"]:
        if not condition.get("enabled", True):
            continue
        name = condition["name"]
        run = experiment / "runs" / name
        run.mkdir(parents=True, exist_ok=True)
        finished = experiment / "results" / f"{name}.test.json"
        if finished.exists():
            record = json.loads(finished.read_text())
            if record["split_set"] != identity:
                raise ValueError("Existing result uses another split set")
            progress["conditions"].append({"name": name, "status": "completed"})
            save_json(progress_path, progress)
            continue
        common = ["--split-set", args.split_set, "--max-vram-gib", str(args.max_vram_gib),
                  "--reserve-free-gib", str(
                      args.reserve_free_gib,
                  ), "--cpu-threads", str(
                      args.cpu_threads,
                  ),
                  "--image-workers", str(args.image_workers),
                  "--log-interval-seconds", str(args.log_interval_seconds),
                  "--test-every-epochs", str(args.test_every_epochs)]
        summary_path = run / "training_summary.json"
        if summary_path.exists() and json.loads(summary_path.read_text()).get(
            'status',
            '',
        ).startswith(
            'training finished',
        ):
            command = ["evaluate", "--checkpoint", portable(run / "best.pt", ROOT),
                       "--split", "test", "--output", portable(
                           run / 'test.predictions.json',
                           ROOT,
                       )] + common
        else:
            command = ["train", "--model", configuration["candidate"], "--name", name,
                       "--image-size", str(configuration["image_size"]), "--batch-size", "32",
                       "--backbone", condition.get("backbone", DEFAULT_BACKBONE),
                       "--tokenizer", condition.get("tokenizer", "word"),
                       "--tokenizer-name", condition.get(
                           'tokenizer_name',
                           'openai/clip-vit-base-patch16',
                       ),
                       "--max-length", str(condition.get("max_length", 40)),
                       "--train-backbone" if condition["train_backbone"] else "--freeze-backbone",
                       "--final-test"] + common
            if (run / "last.pt").exists():
                command += ["--resume", portable(run / "last.pt", ROOT)]
        command = [".venv/bin/python", "-u", portable(experiment / "run.py", ROOT)] + command
        with (run / "training.log").open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS":"2",
                                                                    "OPENBLAS_NUM_THREADS":"1"})
        entry = {"name": name, "pid": process.pid, "status": "running", "command": command}
        progress["conditions"].append(entry)
        save_json(progress_path, progress)
        code = process.wait()
        entry["status"] = "completed" if code == 0 else "failed"
        entry["exit_code"] = code
        save_json(progress_path, progress)
        if code:
            raise RuntimeError(f"Condition {name} failed; inspect its training.log")


def arguments() -> argparse.Namespace:
    """Parse bounded training options with an explicit CUDA allocator cap.

    Returns:
        Validated argument namespace.
    """
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmark", help="Bounded A throughput measurement for split design")
    commands.add_parser("report", help="Rebuild shared test summary, val curves and fixed previews")
    resources = argparse.ArgumentParser(add_help=False)
    resources.add_argument("--split-set", default=DEFAULT_SET)
    resources.add_argument("--device", default="cuda:0")
    resources.add_argument("--max-vram-gib", type=float, default=15.0)
    resources.add_argument("--reserve-free-gib", type=float, default=2.0)
    resources.add_argument("--cpu-threads", type=int, default=2)
    resources.add_argument("--image-workers", type=int, default=4)
    resources.add_argument("--test-every-epochs", type=int, default=5,
                           help="Evaluate the full test split every N epochs; 0 disables periodic test")
    resources.add_argument("--log-interval-seconds", type=float, default=300,
                           help="Training progress interval in seconds; epoch validation is always logged")
    commands.add_parser(
        'compare',
        parents=[resources],
        help='Run registered backbone conditions sequentially',
    )
    parser = commands.add_parser("train", parents=[resources], help="Train a registered candidate")
    parser.add_argument("--model", choices=tuple(MODEL_BUILDERS), default="A")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model-options", type=json.loads, default={},
                        help="Complete model constructor overrides as JSON")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, metavar="TIMM_MODEL_NAME")
    parser.add_argument("--backbone-options", type=json.loads, default={},
                        help="Additional timm model constructor arguments as JSON")
    parser.add_argument(
        '--no-pretrained-backbone',
        dest='pretrained_backbone',
        action='store_false',
    )
    parser.set_defaults(pretrained_backbone=True)
    parser.add_argument("--lm-name", default=None)
    parser.add_argument("--lm-lr", type=float, default=3e-5)
    lm_policy = parser.add_mutually_exclusive_group()
    lm_policy.add_argument("--train-lm", dest="train_lm", action="store_true")
    lm_policy.add_argument("--freeze-lm", dest="train_lm", action="store_false")
    parser.set_defaults(train_lm=None)
    lm_initialization = parser.add_mutually_exclusive_group()
    lm_initialization.add_argument("--no-pretrained-lm", dest="pretrained_lm", action="store_false")
    lm_initialization.add_argument("--pretrained-lm", dest="pretrained_lm", action="store_true",
                                   help="Use pretrained language weights only outside the scratch category")
    parser.set_defaults(pretrained_lm=False)
    parser.add_argument("--projector-hidden-dim", type=int)
    parser.add_argument("--projector-depth", type=int, default=4)
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--query-dim", type=int, default=256)
    parser.add_argument("--query-heads", type=int, default=8)
    parser.add_argument("--query-layers", type=int, default=4)
    parser.add_argument("--query-dropout", type=float, default=0.1)
    parser.add_argument("--unimodal-layers", type=int)
    parser.add_argument("--caption-queries", type=int, default=32)
    parser.add_argument("--contrastive-dim", type=int, default=256)
    parser.add_argument("--contrastive-temperature", type=float, default=0.07)
    parser.add_argument("--rfi-stages", type=int, nargs="+", default=[2, 5, 8])
    parser.add_argument("--rfi-keep-ratio", type=float, default=0.7)
    parser.add_argument("--rfi-scorer-dim", type=int, default=128)
    parser.add_argument("--disable-rfi", dest="rfi_enabled", action="store_false")
    parser.set_defaults(rfi_enabled=True)
    parser.add_argument("--diffusion-steps", type=int, default=2000)
    parser.add_argument("--diffusion-schedule", choices=("cosine", "sqrt"), default=None,
                        help="H noise schedule (new runs: cosine; resume: saved setting)")
    parser.add_argument("--sampling-steps", type=int, default=None)
    parser.add_argument("--diffusion-sampler", choices=("ddim", "ddpm"), default="ddim")
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--diffusion-embedding-std", type=float, default=None,
                        help="H token initialization std (new runs: 0.02; resume: saved setting)")
    parser.add_argument("--diffusion-projection", choices=("none", "head", "nearest"), default=None,
                        help="H x0 projection (new runs: head; resume: saved setting)")
    parser.add_argument("--mask-schedule-shift", type=float, default=1 / 3)
    parser.add_argument("--minimum-mask-rate", type=float, default=0.01)
    parser.add_argument("--feature-layers", type=int, nargs="+", default=[5, 8, 11])
    parser.add_argument("--connector-dim", type=int, default=768)
    parser.add_argument("--connector-heads", type=int, default=8)
    parser.add_argument("--connector-layers", type=int, default=2)
    parser.add_argument("--connector-dropout", type=float, default=0.1)
    parser.add_argument("--max-visual-tokens", type=int, default=1024)
    parser.add_argument("--refinement-pairs", type=Path,
                        help="Train-only annotation-indexed pseudo-initial caption JSON")
    parser.add_argument("--clip-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--retrieval-index", type=Path)
    parser.add_argument("--retrieval-k", type=int, default=4)
    parser.add_argument("--retrieval-caption-length", type=int, default=25)
    parser.add_argument("--cross-attention-reduction", type=int, default=4)
    parser.add_argument("--vip-samples", type=int, default=200)
    parser.add_argument("--vip-alpha", type=float, default=5.0)
    parser.add_argument("--vip-hidden-dim", type=int)
    parser.add_argument("--vip-heads", type=int, default=12)
    parser.add_argument("--vip-dropout", type=float, default=0.1)
    parser.add_argument("--vip-evaluation-seed", type=int, default=42)
    parser.add_argument("--vip-text-feature-source", choices=("lm_embeddings", "clip"),
                        default="lm_embeddings", help="Scratch text features by default; clip preserves legacy models")
    parser.add_argument("--loss", choices=tuple(LOSS_BUILDERS), default=None)
    parser.add_argument("--loss-options", type=json.loads, default={},
                        help='Loss constructor options as a JSON object')
    parser.add_argument(
        '--epochs',
        type=int,
        help='Maximum epochs from the shared protocol; validation early stopping may finish sooner',
    )
    parser.add_argument("--early-stopping-patience", type=int, default=5,
                        help="Epochs without validation improvement (default: 5 for validation every epoch)")
    parser.add_argument("--lr-scheduler-patience", type=int, default=None,
                        help="Plateau scheduler patience; default uses the protocol or saved run")
    parser.add_argument("--batch-size", type=int, help="Default: fixed split-set training protocol")
    parser.add_argument("--image-size", type=int, choices=(224, 384, 512), default=384)
    update_policy = parser.add_mutually_exclusive_group()
    update_policy.add_argument("--train-backbone", dest="train_backbone", action="store_true")
    update_policy.add_argument("--freeze-backbone", dest="train_backbone", action="store_false")
    parser.set_defaults(train_backbone=None)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=40)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--tokenizer", choices=("word", "clip", "hf"), default=None,
                        help="Word vocabulary, CLIP BPE, or the selected pretrained LM tokenizer")
    parser.add_argument("--tokenizer-name", default=None,
                        help="Pretrained tokenizer repository; defaults to the selected LM for B")
    parser.add_argument(
        '--eval-metrics',
        nargs='+',
        choices=METRICS,
        default=['bleu', 'rouge', 'cider'],
    )
    checkpoint_source = parser.add_mutually_exclusive_group()
    checkpoint_source.add_argument("--resume", type=Path)
    checkpoint_source.add_argument("--init-checkpoint", type=Path,
                                   help="Initialize weights only; C uses a trained B checkpoint")
    parser.add_argument(
        '--final-test',
        action='store_true',
        help='After training, evaluate best.pt on fixed test and update report',
    )
    for command in ("predict", "evaluate", "prepare-refinement-pairs"):
        inference = commands.add_parser(
            command,
            parents=[resources],
            help='Generate/evaluate fixed split IDs',
        )
        inference.add_argument("--checkpoint", type=Path, required=True)
        inference.add_argument("--output", type=Path, required=True)
        inference.add_argument(
            '--split',
            choices=('val', 'test'),
            default='test' if command == 'evaluate' else 'val',
        )
        inference.add_argument("--batch-size", type=int, default=8)
        if command == "evaluate":
            inference.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    index_parser = commands.add_parser("build-retrieval-index", parents=[resources],
                                       help="Build a train-only index; image features are the scratch-category default")
    index_parser.add_argument("--clip-name", default="openai/clip-vit-base-patch32")
    index_parser.add_argument("--lm-name", default="gpt2")
    index_parser.add_argument("--batch-size", type=int, default=64)
    index_parser.add_argument("--embedding-modality", choices=("image", "text"), default="image")
    index_parser.add_argument("--image-size", type=int, default=384)
    index_parser.add_argument("--output", type=Path, required=True)
    args = root_parser.parse_args()
    if args.command in ("predict", "evaluate", "prepare-refinement-pairs"):
        split = "train" if args.command == "prepare-refinement-pairs" else args.split
        reference = DATASET / f"captions_{split}.json"
        if args.batch_size < 1 or args.output.resolve() in {args.checkpoint.resolve(), reference.resolve()}:
            inference.error("Invalid batch size or output overwrites checkpoint/references")
        return args
    if args.command != "train":
        return args
    if (not isinstance(
        args.loss_options,
        dict,
    ) or not re.fullmatch(
        '[A-Za-z0-9_-]+',
        args.name,
    ) or (args.batch_size is not None and args.batch_size < 1)
            or (args.epochs is not None and args.epochs < 1) or args.test_every_epochs < 0 or args.warmup_steps < 0
            or not math.isfinite(args.log_interval_seconds) or args.log_interval_seconds < 1
            or (args.early_stopping_patience is not None and args.early_stopping_patience < 1)
            or (args.lr_scheduler_patience is not None and args.lr_scheduler_patience < 0)
            or args.image_workers < 1 or args.backbone_lr <= 0 or not math.isfinite(
                args.backbone_lr,
            )
            or args.lr <= 0 or not math.isfinite(args.lr) or "cider" not in args.eval_metrics):
        parser.error(
            'Invalid run name, limits or learning rate; CIDEr is required for checkpoint selection',
        )
    return args


def main(experiment: Path) -> None:
    """Dispatch commands using the caller's experiment directory.

    Args:
        experiment: Directory containing run.py, conditions, runs and results.
    """
    args = arguments()
    if args.command == "train":
        builder = MODEL_BUILDERS[args.model]
        if args.sampling_steps is None:
            args.sampling_steps = builder.default_sampling_steps
        if args.loss is None:
            args.loss = builder.default_loss
        if args.lm_name is None:
            args.lm_name = builder.default_lm_name
        if args.train_lm is None:
            args.train_lm = builder.default_train_lm
        if args.train_backbone is None:
            args.train_backbone = builder.default_train_backbone
        if args.tokenizer is None:
            args.tokenizer = MODEL_BUILDERS[args.model].default_tokenizer
        if args.tokenizer_name is None:
            args.tokenizer_name = args.lm_name if args.tokenizer == "hf" else "openai/clip-vit-base-patch16"
    args.experiment = experiment
    if args.command == "train":
        train(args)
        if args.final_test:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            evaluation = argparse.Namespace(**vars(args))
            evaluation.command, evaluation.split = "evaluate", "test"
            evaluation.checkpoint = experiment / "runs" / args.name / "best.pt"
            evaluation.output = experiment / "runs" / args.name / "test.predictions.json"
            evaluation.batch_size = min(args.batch_size, 8)
            evaluation.metrics = list(METRICS)
            run_prediction(evaluation)
    elif args.command in ("predict", "evaluate"):
        run_prediction(args)
    elif args.command == "prepare-refinement-pairs":
        prepare_refinement_pairs(args)
    elif args.command == "compare":
        run_conditions(args)
    elif args.command == "build-retrieval-index":
        from .data.retrieval import build_caption_index
        build_caption_index(args)
    elif args.command == "benchmark":
        from .data.planning import benchmark_training
        benchmark_training()
    else:
        render_results(experiment, load_split_set())
