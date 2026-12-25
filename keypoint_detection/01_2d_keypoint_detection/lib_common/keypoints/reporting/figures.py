"""Create one graph per file with its legend on the right."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from .discussion import NAMES
from .history import RunHistory

if TYPE_CHECKING:
    from matplotlib.figure import Figure


# Short names keep all model identities readable in the outside legend.
LEGEND_NAMES = {
    "O1": "Gaussian",
    "O2": "Binary map",
    "O3": "Coordinate",
    "O4": "Map+Offset",
    "O5": "Graph",
    "P1": "SimpleBaseline",
    "P2a": "U-Net Gaussian",
    "P2b": "U-Net Binary",
    "P3": "SimCC",
    "P4": "RTMPose",
    "P5": "SCN",
    "P6": "ProbPose",
    "P7": "PMPose",
    "P8": "Integral",
    "P9": "DSNT",
    "P10": "RLE",
    "P11": "Structured loss",
    "P12": "DARK",
    "P13": "ED-Pose",
    "P14a": "TRS Supervised",
    "P14b": "TRS",
    "P15": "Spatial-Aware",
    "P16": "YOLO26 Custom",
    "P17": "DKD",
    "R1": "YOLO26 Official",
    "R2": "YOLO26 GT crop",
}


def make_curve_figure(runs: list[RunHistory], metric: str) -> Figure:
    """Draw all measured conditions on one axes with a right-side legend.

    Args:
        runs: Histories with their input and label conditions recorded.
        metric: Saved validation metric to display, AP or AP50.

    Returns:
        Figure containing exactly one graph; no image files are read.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(12.5, 6.0))
    identifiers = list(NAMES)
    colors = [plt.get_cmap("tab20")(i) for i in range(20)]
    colors += [plt.get_cmap("Dark2")(i) for i in range(8)]
    maximum = max(
        (
            score * 100
            for run in runs
            for _, score in run.metrics.get(metric, [])
        ),
        default=0,
    )
    plotted = 0
    for run in runs:
        samples = run.metrics.get(metric, [])
        if not samples:
            continue
        epochs, scores = zip(*samples)
        qualifier = {
            "gt_mask": "GT mask",
            "full_image": "full image",
            "limited_labels": "10% labels",
        }.get(run.family)
        label = f"{run.identifier} {LEGEND_NAMES[run.identifier]}"
        if qualifier:
            label += f" ({qualifier})"
        index = identifiers.index(run.identifier)
        axis.plot(
            epochs,
            [value * 100 for value in scores],
            label=label,
            color=colors[index % len(colors)],
            linestyle="-" if run.final is not None else "--",
            marker="o",
            markersize=1.8,
            linewidth=1.35,
        )
        plotted += 1
    axis.set(
        title=f"Validation {metric} / ImageNet ResNet50 / seed 42",
        xlabel="Epoch",
        ylabel=f"Val {metric} x 100",
        xlim=(0, 100),
        ylim=(0, max(10, math.ceil(maximum / 10) * 10)),
    )
    axis.grid(alpha=0.22)
    if plotted:
        axis.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0,
            ncol=1,
            fontsize=8.5,
            frameon=False,
        )
    else:
        axis.text(
            0.5,
            0.5,
            "No validation measurements yet",
            transform=axis.transAxes,
            ha="center",
        )
    figure.subplots_adjust(left=0.08, right=0.70, bottom=0.13, top=0.9)
    figure.text(
        0.08,
        0.025,
        "Dots: measured epochs. Solid: final test evaluated. "
        "Dashed: final test pending.",
        fontsize=9,
    )
    return figure


def render_curves(runs: list[RunHistory], destination: Path) -> None:
    """Write separate AP/AP50 graphs from recorded scalar values only.

    Args:
        runs: Histories with input and label conditions recorded.
        destination: Output directory for PNG and exact source measurements.
    """
    from matplotlib import pyplot as plt

    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "score_scale": 100,
        "unevaluated_epochs": "omitted",
        "runs": [
            {
                "id": r.identifier,
                "run": r.name,
                "family": r.family,
                "completed": r.final is not None,
                "evaluator": r.source,
                "metrics": r.metrics,
            }
            for r in runs
        ],
    }
    (destination / "validation_history.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    for metric, filename in (
        ("AP", "validation_ap.png"),
        ("AP50", "validation_ap50.png"),
    ):
        figure = make_curve_figure(runs, metric)
        temporary = destination / (filename + ".tmp")
        figure.savefig(
            temporary, format="png", dpi=135, pil_kwargs={"compress_level": 9}
        )
        temporary.replace(destination / filename)
        plt.close(figure)
