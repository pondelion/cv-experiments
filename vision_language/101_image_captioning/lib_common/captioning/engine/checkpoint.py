"""Lossless training resume and bounded checkpoint retention."""

from pathlib import Path
import random

import torch

from ..losses import DEFAULT_LOSS
from ..models import model_config_from_metadata


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer,
                    metadata: dict, step: int, best_score: float, scheduler=None, criterion=None) -> None:
    """Atomically save the complete model, optimizer and RNG state.

    Args:
        path: Destination checkpoint.
        model: Complete image captioning model.
        optimizer: AdamW state.
        metadata: Portable model/data configuration and vocabulary.
        step: Completed optimizer updates.
        best_score: Best validation CIDEr-D so far.
        scheduler: Optional stateful learning-rate scheduler.
        criterion: Optional objective with parameters or buffers needed for resume.
    """
    state = {"metadata": metadata, "model": model.checkpoint_state(), "format_version": 2, "optimizer": optimizer.state_dict(),
             "step": step, "best_score": best_score, "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
             "python_rng": random.getstate()}
    if criterion is not None:
        state["criterion"] = criterion.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_checkpoint(path: Path) -> dict:
    """Read portable tensor/optimizer metadata on CPU without arbitrary object loading.

    Args:
        path: Serialized training checkpoint.

    Returns:
        Checkpoint state dictionary.
    """
    return torch.load(path, map_location="cpu", weights_only=True)


def restore_training_state(state: dict, model: torch.nn.Module, optimizer,
                           metadata: dict, scheduler=None, criterion=None) -> tuple[int, float]:
    """Restore trainable weights, optimizer and RNG after checking run compatibility.

    Args:
        state: Checkpoint loaded on CPU.
        model: Trainable caption model on the configured device.
        optimizer: Newly initialized optimizer with the expected parameters.
        metadata: Expected model, vocabulary, data and optimizer configuration.
        scheduler: Optional scheduler whose plateau state must be restored.
        criterion: Selected objective whose state must be restored unchanged.

    Returns:
        Completed update count and best validation score.

    Raises:
        ValueError: The checkpoint belongs to an incompatible configuration.
    """
    # Checkpoints predating the loss registry used this exact default objective.
    # Only that implicit configuration is migrated; a different loss is rejected.
    saved_metadata = {"loss": DEFAULT_LOSS, **state["metadata"]}
    expected_metadata = {"loss": DEFAULT_LOSS, **metadata}
    for values in (saved_metadata, expected_metadata):
        if values.get("candidate") in ("A", "transformer_captioner") and "backbone" in values:
            values["model_config"] = model_config_from_metadata(values)
            source = values["backbone"]
            values["backbone"] = {"model": source["model"],
                                  "pretrained": source.get("pretrained", True)}
    if saved_metadata != expected_metadata:
        raise ValueError(
            'Resume architecture, vocabulary, data, loss or optimizer configuration changed',
        )
    if criterion is not None:
        if "criterion" not in state and criterion.state_dict():
            raise ValueError("Checkpoint is missing state required by the selected loss")
        criterion.load_state_dict(state.get("criterion", {}))
    elif state.get("criterion"):
        raise ValueError("Resuming a stateful loss requires its criterion instance")
    model.load_weights(state)
    # Preserve the chosen execution backend when resuming a non-fused checkpoint.
    # The loader then places Adam step tensors on CUDA for the fused kernel.
    saved_optimizer = {
        **state['optimizer'],
        'param_groups': [dict(group) for group in state['optimizer']['param_groups']],
    }
    for saved, current in zip(saved_optimizer["param_groups"], optimizer.param_groups):
        saved["fused"] = current.get("fused", False)
        if saved["fused"]:
            saved["foreach"] = False
    optimizer.load_state_dict(saved_optimizer)
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    if next(model.parameters()).is_cuda and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["best_score"]


def compact_checkpoint(path: Path) -> None:
    """Keep lossless inference weights after convergence, removing optimizer state.

    Args:
        path: Selected best checkpoint, compacted before final provenance is hashed.
    """
    state = read_checkpoint(path)
    if state.get("inference_only"):
        return
    retained = {key: state[key] for key in ("metadata", "model", "encoder", "format_version", "step", "best_score") if key in state}
    retained["inference_only"] = True
    temporary = path.with_suffix(".tmp")
    torch.save(retained, temporary)
    temporary.replace(path)


def cleanup_completed_run(directory: Path) -> None:
    """Delete resumable state and duplicate intermediates only after final test succeeds.

    Args:
        directory: Completed experiment run, with best.pt already compacted.
    """
    for filename in ("last.pt", "val.predictions.json", "val.metrics.json", "test.predictions.metrics.json"):
        (directory / filename).unlink(missing_ok=True)
    summary = directory / "training_summary.json"
    if summary.exists():
        import json
        from ..data.io import save_json
        data = json.loads(summary.read_text())
        data["artifacts"]["last_checkpoint"] = None
        data["status"] = "completed; final test evaluated; best inference weights retained"
        save_json(summary, data)
