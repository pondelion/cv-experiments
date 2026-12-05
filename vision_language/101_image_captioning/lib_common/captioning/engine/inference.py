"""Batched model inference and shared split evaluation, without teacher forcing."""

import argparse
import json
import math
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vision_language.lib_common.runtime import (
    configure_device,
    verify_allocator,
    precision_context,
    log_event,
)
from .. import ROOT
from ..data.io import portable, save_json, sha256
from ..data.dataset import (
    CaptionDataset, collate_captions, load_coco_caption_split,
    build_refinement_pairs, load_refinement_pairs,
)
from ..data.tokenizer import Vocabulary, PretrainedTokenizer, tokenizer_from_metadata
from ..data.splits import load_split_set, provenance
from ..models import build_model, model_config_from_metadata
from ..models.base import CaptionModel
from ..evaluation import evaluate_captions
from ..reporting import render_results
from .checkpoint import read_checkpoint, cleanup_completed_run


@torch.no_grad()
def predict(model: CaptionModel, dataset: CaptionDataset,
            vocabulary: Vocabulary | PretrainedTokenizer, batch_size: int,
            workers: int = 0) -> list[dict]:
    """Generate one caption per image using a standard PyTorch DataLoader.

    Args:
        model: Caption model exposing generate(features).
        dataset: Evaluation dataset containing one row per image.
        vocabulary: Checkpoint vocabulary used to decode generated tokens.
        batch_size: Images processed in parallel.
        workers: Number of image loading workers.

    Returns:
        Generated captions sorted by image ID.
    """
    device = next(model.parameters()).device
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=partial(collate_captions, pad_token_id=vocabulary.pad_token_id),
        num_workers=workers,
        pin_memory=device.type == "cuda",
        multiprocessing_context="spawn" if workers else None,
    )
    model_training = model.training
    model.eval()
    predictions = []
    try:
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            with precision_context(device):
                tokens = model.generate_batch(images, batch["image_ids"]).cpu().tolist()
            predictions.extend(
                {"image_id": image_id, "caption": vocabulary.decode(caption)}
                for image_id, caption in zip(batch["image_ids"], tokens)
            )
    finally:
        model.train(model_training)
    return sorted(predictions, key=lambda row: row["image_id"])


def evaluate_split(model, dataset, vocabulary, batch_size: int,
                   reference: Path, output: Path, metrics: tuple[str, ...],
                   java_heap_mb: int = 2048, timeout: float = 1800, workers: int = 0) -> dict:
    """Generate all selected captions and evaluate the same image IDs.

    Args:
        model: Caption model exposing its autoregressive generate method.
        dataset: Selected images and their reference captions.
        vocabulary: Checkpoint vocabulary for generated token decoding.
        batch_size: Images processed in parallel.
        reference: COCO caption reference JSON.
        output: Destination for generated predictions.
        metrics: Caption metrics requested by the evaluation protocol.
        java_heap_mb: Maximum Java evaluation heap in MiB.
        timeout: Maximum time per evaluation backend in seconds.
        workers: Number of DataLoader image workers.

    Returns:
        Scores, exact coverage and evaluation provenance.
    """
    save_json(output, predict(model, dataset, vocabulary, batch_size, workers))
    result = evaluate_captions(reference, output, metrics=metrics,
                              image_ids=sorted(dataset.images),
                              instance_paths=[ROOT / "datasets/coco/annotations/instances_val2017.json",
                                              ROOT / "datasets/coco/annotations/instances_train2017.json"],
                              java_heap_mb=java_heap_mb, timeout=timeout)
    return result


def prepare_refinement_pairs(args: argparse.Namespace) -> None:
    """Generate B drafts from training images and align them with training annotations.

    Args:
        args: B checkpoint, output pair file and bounded inference resources.

    Raises:
        ValueError: The checkpoint is not the scratch-trained B or drafts are incomplete.
    """
    state = read_checkpoint(args.checkpoint)
    if (state["metadata"]["candidate"] not in ("B", "visual_prefix_captioner")
            or state["metadata"]["model_config"]["pretrained_lm"]):
        raise ValueError("Refinement preparation requires the scratch-trained B checkpoint")
    del state
    generated = args.output.with_name(args.output.stem + ".predictions.json")
    inference = argparse.Namespace(**vars(args))
    inference.command, inference.split, inference.output = "predict", "train", generated
    log_event({"event": "refinement_pairs_preparation_started",
               "checkpoint": portable(args.checkpoint, ROOT),
               "output": portable(args.output, ROOT)})
    run_prediction(inference)
    definition = load_split_set(args.split_set)
    source = {"method": "B greedy drafts from fixed training images; no target text input",
              "training_overlap": "B was trained on the same training split",
              "generation": json.loads(generated.with_suffix(".provenance.json").read_text())}
    document = build_refinement_pairs(
        ROOT / definition["splits"]["train"]["reference"],
        json.loads(generated.read_text()), definition, source,
    )
    save_json(args.output, document)
    load_refinement_pairs(args.output, definition)
    log_event({"event": "refinement_pairs_prepared", "pairs": len(document["pairs"]),
               "output": portable(args.output, ROOT)})


def run_prediction(args: argparse.Namespace) -> None:
    """Load a checkpoint and generate captions with the shared model factory.

    Args:
        args: Validated prediction options.
    """
    experiment = args.experiment
    state = read_checkpoint(args.checkpoint)
    metadata = state["metadata"]
    definition = load_split_set(args.split_set)
    split_identity = provenance(definition)
    if metadata.get("split_set") != split_identity:
        raise ValueError(
            'Checkpoint is not from this fixed split set; diagnostic checkpoints are excluded',
        )
    reference = ROOT / definition["splits"][args.split]["reference"]
    if args.command == "evaluate" and args.split == "test":
        summary_path = args.checkpoint.parent / "training_summary.json"
        if args.checkpoint.name != "best.pt" or not summary_path.exists():
            raise ValueError(
                'Final test evaluation requires completed training and val-selected best.pt',
            )
        summary = json.loads(summary_path.read_text())
        finished = summary.get("converged") or summary.get("stop_reason") == "max_epochs"
        if not finished or summary["metadata"]["split_set"] != split_identity:
            raise ValueError("Training is unfinished or its split set differs")
    device, resources = configure_device(args.device, args.max_vram_gib, args.reserve_free_gib,
                                         args.cpu_threads)
    verify_allocator(device, resources)
    condition = metadata.get("condition", {"image_size": 224, "train_backbone": False})
    vocabulary = tokenizer_from_metadata(metadata)
    configuration = model_config_from_metadata(metadata)
    max_length = configuration.get("max_length", metadata.get("decoder", {}).get("max_length", 40))
    model = build_model(metadata["candidate"], configuration).to(device)
    model.load_weights(state)
    source = metadata.get("backbone", {})
    images, captions = load_coco_caption_split(
        reference,
        image_ids=definition['image_ids'][args.split],
    )
    dataset = CaptionDataset(
        reference,
        images,
        captions,
        model.transform,
        vocabulary,
        max_length,
        first_only=True,
    )
    predictions = predict(model, dataset, vocabulary, args.batch_size, args.image_workers)
    save_json(args.output, predictions)
    save_json(args.output.with_suffix(".image_ids.json"), sorted(images))
    save_json(args.output.with_suffix(".provenance.json"), {
        "checkpoint": portable(args.checkpoint, ROOT), "checkpoint_sha256": sha256(args.checkpoint),
        "training_step": state["step"], "split": args.split, "split_set": split_identity,
        "reference_sha256": sha256(reference), "image_ids": sorted(images),
        "generation": {"strategy": "greedy", "max_length_including_bos_eos": max_length},
        "resources": resources, "backbone": source})
    if args.command == "evaluate":
        result = evaluate_captions(reference, args.output, metrics=tuple(args.metrics),
                    image_ids=sorted(images),
                    instance_paths=[ROOT / "datasets/coco/annotations/instances_val2017.json",
                                    ROOT / "datasets/coco/annotations/instances_train2017.json"],
                    java_heap_mb=2048, timeout=1800)
        training_run = args.checkpoint.parent
        selected_epoch = state["step"] / math.ceil(
            metadata['training']['caption_pairs'] / metadata['training']['effective_batch_size'],
        )
        result.update({"candidate": metadata["candidate"], "run": training_run.name, "condition": condition,
                       "selected_epoch": selected_epoch,
                       "validation_history": json.loads(
                           (training_run / 'validation_history.json').read_text(),
                       ),
                       "prediction_path": portable(args.output, ROOT),
                       "split_set": split_identity, "split": args.split,
                       "checkpoint": portable(
                           args.checkpoint,
                           ROOT,
                       ), "training_step": state["step"]})
        save_json(args.output.with_suffix(".metrics.json"), result)
        if args.split == "test":
            if args.checkpoint.name != "best.pt":
                raise ValueError("Final test report must use the val-selected best.pt")
            save_json(experiment / "results" / f"{training_run.name}.test.json", result)
            render_results(experiment, definition)
            cleanup_completed_run(training_run)
    log_event({"event":"evaluation_finished" if args.command=="evaluate" else "prediction_finished",
               "images":len(predictions), "output":portable(args.output, ROOT)})
