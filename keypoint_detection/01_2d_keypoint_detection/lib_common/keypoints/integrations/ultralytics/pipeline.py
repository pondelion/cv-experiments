"""Explicitly gated official YOLO training and common COCO evaluation."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from ...config import input_provenance
from .configuration import model_definition, source_identity, train_arguments
from .data import prepare_data


def official_api(root: Path, config: dict) -> Any:
    """Import only the configured vendored implementation in offline mode.

    Args:
        root: Repository root.
        config: Versioned official source settings.

    Returns:
        Vendored ultralytics module.

    Raises:
        RuntimeError: The official source or version differs.
    """
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["YOLO_OFFLINE"] = "1"
    source = (root / config["official"]["source"]).resolve()
    sys.path.insert(0, str(source))
    module = importlib.import_module("ultralytics")
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Expected the vendored Ultralytics implementation")
    if module.__version__ != config["official"]["version"]:
        raise RuntimeError(
            "Official version changed; review and update config"
        )
    return module


def train_official(
    root: Path,
    config: dict,
    output_dir: Path,
    device_name: str = "cpu",
) -> None:
    """Train the official pose pipeline from YAML without a pose checkpoint.

    Args:
        root: Repository root.
        config: Validated official comparison settings.
        output_dir: New run directory; never overwrite an existing run.
        device_name: Explicit execution device.
    """
    import torch
    import yaml

    if device_name != "cpu":
        torch.cuda.set_per_process_memory_fraction(
            config.get("gpu_memory_fraction", 0.75), 0
        )
    provenance = input_provenance(root, config)
    identity = source_identity(root, config)
    output_dir.mkdir(parents=True, exist_ok=False)
    for filename, value in (
        ("config.json", config),
        ("provenance.json", provenance),
        ("official_source.json", identity),
    ):
        (output_dir / filename).write_text(json.dumps(value, indent=2) + "\n")
    if config.get("official_input") == "gt_crops":
        from .crop_data import prepare_crop_data

        data_path = prepare_crop_data(root, config, output_dir / "data")
    else:
        data_path = prepare_data(root, config, output_dir / "data")
    original = yaml.safe_load(
        (
            root
            / config["official"]["source"]
            / config["official"]["model_yaml"]
        ).read_text()
    )
    model_path = output_dir / "yolo26l-pose.yaml"
    model_path.write_text(
        yaml.safe_dump(model_definition(config, original), sort_keys=False)
    )
    api = official_api(root, config)
    model = api.YOLO(str(model_path), task="pose")
    arguments = train_arguments(config, data_path, output_dir, device_name)
    model.train(**arguments)
    # The official best checkpoint is selected by its own val fitness.
    effective = vars(model.trainer.args)
    (output_dir / "official_train_args.json").write_text(
        json.dumps(effective, indent=2, default=str) + "\n"
    )


def result_records(result: Any, image_id: int, config: dict) -> list[dict]:
    """Convert official original-image keypoints using official box scores.

    Args:
        result: One official Results object from predict.
        image_id: Source image ID.
        config: Ordered point schema and target category.

    Returns:
        COCO keypoint predictions without changing official ranking scores.

    Raises:
        ValueError: Official output point count differs from the schema.
    """
    if result.keypoints is None or result.boxes is None:
        return []
    points = result.keypoints.data.detach().cpu().numpy()
    if points.shape[1:] != (len(config["schema"]["names"]), 3):
        raise ValueError("Official prediction schema mismatch")
    scores = result.boxes.conf.detach().cpu().tolist()
    return [
        {
            "image_id": image_id,
            "category_id": config["schema"].get("category_id", 1),
            "keypoints": point.reshape(-1).tolist(),
            "score": float(score),
        }
        for point, score in zip(points, scores)
    ]


def predict_official(
    root: Path,
    config: dict,
    checkpoint: Path,
    output_dir: Path,
    split: str = "val",
    device_name: str = "cpu",
    batch_size: int = 2,
) -> None:
    """Export every split image and evaluate through the shared evaluator.

    Args:
        root: Repository root.
        config: Original official training configuration.
        checkpoint: Run-local weights/best.pt or weights/last.pt.
        output_dir: New prediction directory.
        split: val or test.
        device_name: Explicit execution device.
        batch_size: Accepted shared CLI setting; official export is image-wise.

    Raises:
        ValueError: Saved configuration, split, or source identity differs.
    """
    if config.get("official_input") == "gt_crops":
        from .gt_crops import evaluate_gt_crops

        evaluate_gt_crops(
            root,
            checkpoint.parent.parent,
            split,
            device_name,
            batch_size,
            destination=output_dir,
        )
        return

    from ...engine.inference import evaluate_predictions

    if split not in ("val", "test") or batch_size < 1:
        raise ValueError("Invalid split or batch size")
    run = checkpoint.parent.parent
    if config != json.loads((run / "config.json").read_text()):
        raise ValueError("Use the original official run configuration")
    if input_provenance(root, config) != json.loads(
        (run / "provenance.json").read_text()
    ):
        raise ValueError("Dataset identity differs from official training")
    if source_identity(root, config) != json.loads(
        (run / "official_source.json").read_text()
    ):
        raise ValueError("Official source changed since training")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    model = official_api(root, config).YOLO(str(checkpoint), task="pose")
    data = json.loads((root / config["datasets"][split]).read_text())
    image_root = (root / config["image_root"]).resolve()
    records, processed = [], []
    for image in data["images"]:
        path = (image_root / image["file_name"]).resolve()
        if not path.is_relative_to(image_root):
            raise ValueError("Image path escapes image_root")
        result = model.predict(
            source=str(path),
            imgsz=config["input_size"][0],
            conf=0.0,
            rect=False,
            max_det=config.get("num_queries", 100),
            device=device_name.removeprefix("cuda:"),
            verbose=False,
        )[0]
        records.extend(result_records(result, image["id"], config))
        processed.append(image["id"])
    metrics = evaluate_predictions(root, config, split, records)
    coverage = {
        "evaluation_image_ids": processed,
        "images": len(processed),
        "box_source": "predicted",
        "backend": "ultralytics",
        "batch_size": 1,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    for filename, value in (
        ("predictions.json", records),
        ("metrics.json", metrics),
        ("coverage.json", coverage),
    ):
        (output_dir / filename).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n"
        )
