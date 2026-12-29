"""Collect finished exp04004 runs into results/ and print the README tables.

For every run folder with a ``test.json`` (same layout as exp01004):
  - ``results/<name>.json``: method id, run settings, the checkpoint chosen on
    val (step / epoch / val score), early stopping, training time and the test
    values of the three benchmarks.
  - ``results/curves/<name>.png``: val score (mean homography AUC 1 / 3 / 5 px)
    against epoch, with the chosen epoch marked; ``results/curves/validation_auc.png``: all
    learned runs in one plot (solid = finished, dashed = still training).
Then prints one markdown table per benchmark (rows in configs order, runs that
are not finished yet are shown as 未測定).

Usage (from the repository root):
    .venv/bin/python keypoint_detection/04_local_feature_detection/exp04004_arch_comparison/make_results.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS, RESULTS = HERE / "runs", HERE / "results"
VAL_KEY = "val_auc_mean"

# Table rows: method id, label, run folder (final stage of multi-stage methods).
ROWS = [
    ("R1", "SIFT", "r1_sift"),
    ("R2", "ORB", "r2_orb"),
    ("R3", "AKAZE", "r3_akaze"),
    ("R4", "BRISK", "r4_brisk"),
    ("O1", "Harris の角 + 学習した記述子", "o1_harris_descriptor_cnxtt_cocohomo2k_ep100"),
    ("O2", "8×8 の区画ごとの検出", "o2_cell_detector_cnxtt_cocohomo2k_ep100"),
    ("O3", "O2 + 全解像度の記述子", "o3_full_resolution_cnxtt_cocohomo2k_ep100"),
    ("O4", "O3 + 画像全体の attention", "o4_global_attention_cnxtt_cocohomo2k_ep100"),
    ("P1", "SuperPoint", "p1_superpoint_cnxtt_cocohomo2k_ep100"),
    ("P2", "ALIKED", "p2_aliked_mnv4s_cocohomo2k_ep100"),
    ("P3", "XFeat", "p3_xfeat_mnv4s_cocohomo2k_ep100"),
    ("P4", "SiLK", "p4_silk_cnxtt_cocohomo2k_ep100"),
    ("P5", "RDD", "p5_rdd_cnxtt_cocohomo2k_ep100"),
    ("P6", "RIPE", "p6_ripe_cnxtt_cocohomo2k_ep100"),
    ("P7", "TraqPoint", "p7_traqpoint_cnxtt_cocohomo2k_ep100"),
]
# Short names for the legend of the val curve figure (1-2 words, as exp01004).
LEGEND_NAMES = {"R1": "SIFT", "R2": "ORB", "R3": "AKAZE", "R4": "BRISK", "O1": "Harris+Descriptor",
                "O2": "Cell detector", "O3": "Full-res descriptor", "O4": "Global attention", "P1": "SuperPoint",
                "P2": "ALIKED", "P3": "XFeat", "P4": "SiLK", "P5": "RDD", "P6": "RIPE", "P7": "TraqPoint"}


def history(run: Path) -> list[dict]:
    """Records of runs/<name>/history.jsonl."""
    path = run / "history.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def summarize(method_id: str, run: Path) -> dict:
    """results/<name>.json content of one finished run (and its val curve)."""
    config = json.loads((run / "config.json").read_text())
    records = history(run)
    vals = [r for r in records if r.get("split") == "val"]
    best = max(vals, key=lambda r: r[VAL_KEY]) if vals else None
    stop = next((r for r in records if r.get("early_stop")), None)
    train = [r for r in records if "seconds" in r]
    summary = {
        "id": method_id, "name": run.name, "epochs_max": config.get("epochs"), "steps_max": config.get("steps"),
        "steps_per_epoch": config.get("steps_per_epoch"),
        "selected_step": best["step"] if best else None, "selected_epoch": best.get("epoch") if best else None,
        "val_score": best[VAL_KEY] if best else None,
        "early_stop": {"step": stop["step"], "epoch": stop.get("epoch")} if stop else None,
        "train_hours": round(train[-1]["seconds"] / 3600, 2) if train else 0.0,
        "test": json.loads((run / "test.json").read_text()),
    }
    if vals:
        (RESULTS / "curves").mkdir(parents=True, exist_ok=True)
        x = [r.get("epoch", r["step"]) for r in vals]
        plt.figure(figsize=(5, 3.2))
        plt.plot(x, [r[VAL_KEY] for r in vals], marker="o", ms=3)
        plt.axvline(best.get("epoch", best["step"]), color="gray", ls="--", lw=1)
        plt.xlabel("epoch" if "epoch" in vals[0] else "step")
        plt.ylabel("val: mean homography AUC (1/3/5 px)")
        plt.title(run.name, fontsize=7)
        plt.tight_layout()
        plt.savefig(RESULTS / "curves" / f"{run.name}.png", dpi=110)
        plt.close()
    return summary


def fmt(values: list) -> str:
    return " / ".join(f"{v:.3f}" for v in values)


def tables(summaries: dict[str, dict]) -> str:
    """One markdown table per benchmark."""
    out = []
    specs = [
        ("HPatches", "hpatches", "ホモグラフィ誤差の AUC（RANSAC、1 / 3 / 5 px）", "対応点の正解率（1 / 3 px）",
         lambda s: [s[f"H_error_ransac@{t}px"] for t in (1, 3, 5)], lambda s: [s["mprec@1px"], s["mprec@3px"]]),
        ("COCO の val", "coco_val", "ホモグラフィ誤差の AUC（RANSAC、1 / 3 / 5 px）", "対応点の正解率（1 / 3 px）",
         lambda s: [s[f"H_error_ransac@{t}px"] for t in (1, 3, 5)], lambda s: [s["mprec@1px"], s["mprec@3px"]]),
        ("MegaDepth-1500", "megadepth1500", "姿勢誤差の AUC（5 / 10 / 20 度）", "エピポーラ誤差の正解率（1e-4 / 5e-4 / 1e-3）",
         lambda s: [s[f"rel_pose_error@{t}deg"] for t in (5, 10, 20)],
         lambda s: [s[f"mepi_prec@{t}"] for t in ("1e-4", "5e-4", "1e-3")]),
    ]
    for title, key, auc_name, prec_name, auc, prec in specs:
        out += [f"#### {title}", "", f"| 方式 | {auc_name} | {prec_name} | 対応点の数 | 選んだ epoch |",
                "|---|---|---|---|---|"]
        for method_id, label, name in ROWS:
            s = summaries.get(name)
            if s is None:
                out.append(f"| {method_id} {label} | 未測定 | 未測定 | 未測定 | 未測定 |")
                continue
            t = s["test"][key]
            epoch = "—" if s["selected_epoch"] is None else f"{s['selected_epoch']:.0f}"
            out.append(f"| {method_id} {label} | {fmt(auc(t))} | {fmt(prec(t))} | {t['mnum_matches']:.1f} | {epoch} |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    summaries = {}
    for method_id, _, name in ROWS:
        run = RUNS / name
        if (run / "test.json").exists():
            summaries[name] = summarize(method_id, run)
            (RESULTS / f"{name}.json").write_text(json.dumps(summaries[name], indent=1) + "\n")
    combined_curve()
    print(tables(summaries))


def combined_curve() -> None:
    """results/curves/validation_auc.png: val score of every learned run (finished or running) against epoch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Same figure format as exp01004 (lib_common/keypoints/reporting/figures.py): one axes, legend outside
    # on the right with "ID + short name", tab20 colors by ID, solid = test done, dashed = test pending.
    figure, axis = plt.subplots(figsize=(12.5, 6.0))
    colors = [plt.get_cmap("tab20")(i) for i in range(20)]
    maximum, plotted = 0.0, 0
    for index, (method_id, _, name) in enumerate(ROWS):
        run = RUNS / name
        vals = [r for r in history(run) if r.get("split") == "val"] if (run / "history.jsonl").exists() else []
        if not vals:
            continue
        scores = [r[VAL_KEY] for r in vals]
        maximum = max(maximum, *scores)
        axis.plot([r["epoch"] for r in vals], scores, label=f"{method_id} {LEGEND_NAMES[method_id]}",
                  color=colors[index % len(colors)], linestyle="-" if (run / "test.json").exists() else "--",
                  marker="o", markersize=1.8, linewidth=1.35)
        plotted += 1
    axis.set(title="Validation mean homography AUC (1/3/5 px) / COCO val 500 pairs", xlabel="Epoch",
             ylabel="Val mean homography AUC", xlim=(0, 100), ylim=(0, max(0.1, math.ceil(maximum * 10) / 10)))
    axis.grid(alpha=0.22)
    if plotted:
        axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, ncol=1, fontsize=8.5, frameon=False)
    else:
        axis.text(0.5, 0.5, "No validation measurements yet", transform=axis.transAxes, ha="center")
    figure.subplots_adjust(left=0.08, right=0.70, bottom=0.13, top=0.9)
    figure.text(0.08, 0.025, "Dots: measured epochs. Solid: final test evaluated. Dashed: final test pending.", fontsize=9)
    (RESULTS / "curves").mkdir(parents=True, exist_ok=True)
    # bbox_inches="tight": crop the empty margin left of the legend area (only change from exp01004)
    figure.savefig(RESULTS / "curves" / "validation_auc.png", dpi=135, bbox_inches="tight", pad_inches=0.1,
                   pil_kwargs={"compress_level": 9})
    plt.close(figure)


if __name__ == "__main__":
    main()
