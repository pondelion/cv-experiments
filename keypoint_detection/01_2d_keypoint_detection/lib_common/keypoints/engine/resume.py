"""Resume the same experiment without repeating completed epochs."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

CONDITION_FIELDS = (
    "model",
    "backbone",
    "schema",
    "input_size",
    "width",
    "pretrained",
    "epochs",
    "seed",
    "target",
    "datasets",
)


def read_resume(
    path: Path, output_dir: Path, config: dict, provenance: dict
) -> dict:
    """Read only an explicit checkpoint from this run and check its condition.

    Args:
        path: Existing checkpoint created by this experiment.
        output_dir: Same model/condition run directory.
        config: Current config; runtime batch/memory settings may change.
        provenance: Current verified dataset identity.

    Returns:
        Trusted local checkpoint state.

    Raises:
        ValueError: Directory, condition or dataset identity differs.
    """
    if path.resolve().parent != output_dir.resolve():
        raise ValueError("Resume checkpoint must belong to the same run")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if any(
        state["config"].get(key) != config.get(key) for key in CONDITION_FIELDS
    ):
        raise ValueError("Resume cannot change the experiment condition")
    if state["provenance"] != provenance:
        raise ValueError("Resume dataset identity differs")
    return state


def capture_rng() -> dict[str, Any]:
    """Capture random streams for subsequent checkpoint resumes.

    Returns:
        Python, numpy, CPU torch and initialized CUDA random states.
    """
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64)),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_initialized()
        else [],
    }


def restore_rng(state: dict[str, Any]) -> None:
    """Restore a checkpoint's recorded random streams without new seeds.

    Args:
        state: Previously captured random states; empty for older checkpoints.
    """
    if not state:
        return
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            numpy_state["keys"].numpy().astype(np.uint32),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch"])
    if state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])
