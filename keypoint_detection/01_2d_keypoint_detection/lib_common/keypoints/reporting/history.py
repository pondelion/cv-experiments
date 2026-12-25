"""Read validation measurements and final scores without model execution."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunHistory:
    """Keep one model condition and its measured validation epochs.

    Attributes:
        identifier: Comparison-table ID.
        name: Model-condition directory name.
        config: Saved training settings.
        final: Final common evaluation, or None while incomplete.
        metrics: Actual (epoch, raw score) samples per metric.
        source: Validation evaluator recorded in the source file.
    """

    identifier: str
    name: str
    config: dict[str, Any]
    final: dict[str, Any] | None = None
    metrics: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    source: str = "common COCO evaluator"

    @property
    def family(self) -> str:
        """Separate input information and label budgets before comparison."""
        if self.config.get("official_input") == "gt_crops":
            return "paper"
        if self.config.get("labeled_fraction", 1.0) < 1:
            return "limited_labels"
        if self.config.get("mask_source", "none") != "none":
            return "gt_mask"
        if self.config["model"] in ("instances", "yolo26", "yolo26_official"):
            return "full_image"
        return "original" if self.identifier.startswith("O") else "paper"


def valid_score(value: Any) -> float | None:
    """Accept finite metric values and leave missing measurements absent.

    Args:
        value: Scalar read from the saved history.

    Returns:
        Raw score, or None for unavailable/invalid measurements.
    """
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def read_metrics(
    run: Path, official: bool
) -> dict[str, list[tuple[int, float]]]:
    """Read common JSONL or official pose AP columns at measured epochs only.

    Args:
        run: Model-condition directory.
        official: Use official results.csv instead of common history.jsonl.

    Returns:
        AP and AP50 samples without filling unevaluated epochs.
    """
    result: dict[str, list[tuple[int, float]]] = {"AP": [], "AP50": []}
    if official:
        path = run / "results.csv"
        if not path.exists():
            return result
        complete_lines = [
            line
            for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n")
        ]
        rows = [
            {k.strip(): v for k, v in row.items()}
            for row in csv.DictReader(complete_lines)
        ]
        for row in rows:
            epoch = int(float(row["epoch"]))
            for key, column in (
                ("AP", "metrics/mAP50-95(P)"),
                ("AP50", "metrics/mAP50(P)"),
            ):
                score = valid_score(row.get(column))
                if score is not None:
                    result[key].append((epoch, score))
        return result
    path = run / "history.jsonl"
    if not path.exists():
        return result
    for line in path.read_text().splitlines(keepends=True):
        # A training process may be appending its last line right now.
        if not line.endswith("\n"):
            break
        row = json.loads(line)
        scores = row.get("val", {}).get("scores", {})
        for key, samples in result.items():
            score = valid_score(scores.get(key))
            if score is not None:
                samples.append((int(row["epoch"]), score))
    return result


def collect_runs(experiment: Path) -> list[RunHistory]:
    """Collect the current single-seed ImageNet comparison.

    Epochs are not filtered: P13 was trained for 300 epochs. The curves keep
    the shared 0-100 epoch axis, so its later epochs fall outside the plot.

    Args:
        experiment: Experiment directory containing runs and comparisons.

    Returns:
        Available runs in comparison-table order, including active histories.

    Raises:
        ValueError: Multiple runs would silently duplicate a comparison ID.
    """
    catalog = json.loads((experiment / "comparisons.json").read_text())
    available: dict[str, RunHistory] = {}
    for path in sorted((experiment / "runs").glob("*/config.json")):
        config = json.loads(path.read_text())
        if (
            config.get("pretrained") is not True
            or config.get("seed", 42) != 42
        ):
            continue
        key = config["comparison_id"]
        if key in available:
            raise ValueError(f"Duplicate comparison run: {key}")
        run = path.parent
        summary = experiment / "results" / f"{run.name}.json"
        final = json.loads(summary.read_text()) if summary.exists() else None
        if final is not None and not final.get("test_scores"):
            final = None
        official = config["model"] == "yolo26_official"
        available[key] = RunHistory(
            key,
            run.name,
            config,
            final,
            read_metrics(run, official),
            "official pose validator" if official else "common COCO evaluator",
        )
    return [available[row["id"]] for row in catalog if row["id"] in available]
