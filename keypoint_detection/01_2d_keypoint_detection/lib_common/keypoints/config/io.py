"""Lightweight experiment JSON validation."""

from __future__ import annotations

import json
from pathlib import Path

from ..data.schema import schema_from_dict
from ..interfaces import MODEL_NAMES as ARCHITECTURES
from ..interfaces import OFFICIAL_MODELS


def load_config(path: Path) -> dict:
    """Validate configuration without allocating models.

    Args:
        path: Experiment JSON configuration.

    Returns:
        Validated configuration dictionary.

    Raises:
        ValueError: Settings are unsupported or would mix incompatible inputs.
    """
    value = json.loads(path.read_text())
    schema_from_dict(value["schema"])
    if value["model"] not in (*ARCHITECTURES, *OFFICIAL_MODELS):
        raise ValueError("Use a registered keypoint architecture")
    if not isinstance(value.get("backbone"), str) or not value["backbone"]:
        raise ValueError("backbone must name a timm model")
    backend = value.get("backend", "self")
    if backend not in ("self", "ultralytics"):
        raise ValueError("Unsupported implementation backend")
    if (backend == "ultralytics") != (value["model"] in OFFICIAL_MODELS):
        raise ValueError(
            "Official model and backend must be selected together"
        )
    if backend == "ultralytics":
        official = value["official"]
        if official["source"] != "vendor/ultralytics":
            raise ValueError("Official code must come from vendor/ultralytics")
        if value["input_size"][0] != value["input_size"][1]:
            raise ValueError("Official YOLO uses square training image sizes")
    h, w = value["input_size"]
    if type(h) is not int or type(w) is not int or min(h, w) < 32:
        raise ValueError("input_size must contain integer dimensions >= 32")
    width = value.get("width", 128)
    if type(width) is not int or width < 8 or width % 8:
        raise ValueError("width must be a positive multiple of eight")
    mask_source = value.get("mask_source", "none")
    if (value["model"] == "mask_probability") != (mask_source != "none"):
        raise ValueError(
            "Mask input must be explicit and used only for mask_probability"
        )
    if mask_source not in ("none", "ground_truth"):
        raise ValueError(
            "Only explicit none/ground_truth mask sources are implemented"
        )
    if value.get("target", "gaussian") not in ("gaussian", "disk"):
        raise ValueError("Unsupported target representation")
    spatial_models = {
        "deconv_heatmap",
        "unet_heatmap",
        "plain_heatmap",
        "spatial_context",
        "integral",
    }
    if (
        value.get("target", "gaussian") == "disk"
        and value["model"] not in spatial_models
    ):
        raise ValueError("Disk supervision requires a spatial/integral head")
    fraction = value.get("labeled_fraction", 1.0)
    if not isinstance(fraction, (float, int)) or not 0 < fraction <= 1:
        raise ValueError("labeled_fraction must be in (0, 1]")
    if value["model"] == "teacher_reviewer" and fraction == 1:
        raise ValueError(
            "Specify a labeled_fraction below one for semi-supervision"
        )
    if value["model"] == "dkd":
        radius = value.get("dkd_radius", 2)
        if type(radius) is not int or radius < 1:
            raise ValueError("dkd_radius must be a positive integer")
    queries = value.get("num_queries", 100)
    if type(queries) is not int or queries < 1:
        raise ValueError("num_queries must be a positive integer")
    return value
