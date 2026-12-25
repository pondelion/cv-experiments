"""Metadata-only configuration of the vendored YOLO pose comparison."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path


def model_definition(config: dict, original: dict) -> dict:
    """Replace backbone stages while retaining official neck/head definitions.

    Args:
        config: Experiment settings with explicit timm stage metadata.
        original: Official YOLO26 pose YAML loaded as a dictionary.

    Returns:
        Independent official model definition with a timm backbone.

    Raises:
        ValueError: The source graph no longer matches the reviewed layout.
    """
    if len(original["backbone"]) != 11 or original["head"][-1][2] != "Pose26":
        raise ValueError("Official graph changed; review the backbone adapter")
    metadata = config["official"]["backbone_features"]
    channels = metadata["channels"]
    indices = metadata["indices"]
    if len(channels) != 3 or len(indices) != 3:
        raise ValueError("Official PAN requires three timm feature stages")
    result = copy.deepcopy(original)
    result.update(
        nc=1, kpt_shape=[len(config["schema"]["names"]), 3], scale="l"
    )
    result["backbone"] = [
        [
            -1,
            1,
            "TimmBackbone",
            [
                channels[-1],
                config["backbone"],
                indices,
                config.get("pretrained", False),
            ],
        ],
        [0, 1, "Index", [channels[0], 0]],
        [0, 1, "Index", [channels[1], 1]],
        [0, 1, "Index", [channels[2], 2]],
        *copy.deepcopy(original["backbone"][9:]),
    ]
    # Original P3/P4/SPPF-attention sources become nodes 1/2/5. Head nodes
    # shift by five; all official block parameters remain unchanged.
    mapping = {4: 1, 6: 2, 10: 5}
    for layer in result["head"]:
        source = layer[0]
        sources = source if isinstance(source, list) else [source]
        mapped = [
            index if index < 0 else mapping[index] if index < 11 else index - 5
            for index in sources
        ]
        layer[0] = mapped if isinstance(source, list) else mapped[0]
    return result


def train_arguments(
    config: dict,
    data_path: Path,
    output_dir: Path,
    device_name: str,
) -> dict:
    """Keep official training logic and explicitly constrain infrastructure.

    Args:
        config: Shared data and comparison settings.
        data_path: Converted train/val dataset definition.
        output_dir: Reserved new run directory.
        device_name: Explicit CPU or CUDA device string.

    Returns:
        Arguments passed unchanged to the official train method.
    """
    arguments = {
        "data": str(data_path),
        "epochs": config["epochs"],
        "batch": config["batch_size"],
        "imgsz": config["input_size"][0],
        "device": device_name.removeprefix("cuda:"),
        "workers": config.get("num_workers", 0),
        "pretrained": False,
        "seed": config.get("seed", 42),
        "project": str(output_dir.parent),
        "name": output_dir.name,
        "exist_ok": True,
        "plots": False,
        "amp": False,
        "save": True,
        "val": True,
    }

    if config.get("official_input") == "gt_crops":
        # Match the common crop experiments: only horizontal flip augmentation.
        arguments.update(
            mosaic=0.0,
            mixup=0.0,
            cutmix=0.0,
            copy_paste=0.0,
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            perspective=0.0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            flipud=0.0,
            fliplr=config.get("flip_probability", 0.5),
        )
    return arguments


def source_identity(root: Path, config: dict) -> dict:
    """Record exact official files without importing or constructing a model.

    Args:
        root: Repository root.
        config: Official source settings.

    Returns:
        Version requirement, source directory, and SHA-256 identities.
    """
    source = root / config["official"]["source"]
    files = [
        config["official"]["model_yaml"],
        "ultralytics/nn/modules/block.py",
        "ultralytics/nn/modules/head.py",
        "ultralytics/utils/loss.py",
        "ultralytics/models/yolo/pose/train.py",
    ]
    return {
        "source": config["official"]["source"],
        "version": config["official"]["version"],
        "files": {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in files
        },
    }
