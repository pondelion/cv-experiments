"""Publish result sections while preserving the precision table."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .discussion import NAMES, render_discussion, score
from .figures import render_curves
from .history import RunHistory, collect_runs

TABLE_START = "<!-- KEYPOINT_RESULTS_START -->"
TABLE_END = "<!-- KEYPOINT_RESULTS_END -->"
ANALYSIS_START = "<!-- KEYPOINT_ANALYSIS_START -->"
ANALYSIS_END = "<!-- KEYPOINT_ANALYSIS_END -->"


def replace_sections(text: str, analysis: str) -> str:
    """Keep table values intact and install the three requested sections.

    Args:
        text: Current README, possibly refreshed by the existing queue writer.
        analysis: Validation figures and measured discussion in Markdown.

    Returns:
        README with one result heading, test table, curves and discussion.

    Raises:
        ValueError: The existing result table markers are missing.
    """
    if TABLE_START not in text or TABLE_END not in text:
        raise ValueError("Existing test summary markers are required")
    start = text.index(TABLE_START)
    end = text.index(TABLE_END, start) + len(TABLE_END)
    prefix, table, suffix = text[:start], text[start:end], text[end:]
    table = table.replace("## 精度比較", "### ① test セットの精度")
    if "### ① test セットの精度" not in table:
        table = table.replace(
            TABLE_START, TABLE_START + "\n### ① test セットの精度\n", 1
        )
    table = table.replace("\n### 正解 bbox", "\n#### 正解 bbox")
    table = table.replace("\n### 画像全体入力", "\n#### 画像全体入力")
    if "\n## 結果\n" not in prefix:
        prefix = prefix.rstrip() + "\n\n## 結果\n\n"
    replacement = (
        ANALYSIS_START + "\n" + analysis.rstrip() + "\n" + ANALYSIS_END
    )
    if ANALYSIS_START in suffix:
        left = suffix.index(ANALYSIS_START)
        right = suffix.index(ANALYSIS_END, left) + len(ANALYSIS_END)
        suffix = suffix[:left] + replacement + suffix[right:]
    else:
        suffix = "\n\n" + replacement + "\n" + suffix
    return prefix + table + suffix


def update_representative(
    text: str, experiment: Path, runs: list[RunHistory]
) -> str:
    """Select an existing sample from the highest test-AP completed model.

    Args:
        text: Current README with its prediction visualization section.
        experiment: Experiment directory.
        runs: Saved final evaluations; no images are opened or regenerated.

    Returns:
        README referencing the highest-scoring available sample image.
    """
    candidates = sorted(
        (run for run in runs if run.final is not None), key=score, reverse=True
    )
    chosen = None
    sample = None
    for run in candidates:
        files = sorted(
            (experiment / "results/samples" / run.name / "test").glob("*.jpg")
        )
        if files:
            chosen, sample = run, files[0]
            break
    if chosen is None or sample is None or "## 予測可視化" not in text:
        return text
    sample_note = ""
    selection_path = experiment / "results/samples/representative_selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if selection["run"] == chosen.name:
            selected = selection["selected"]
            selected_path = experiment / selected["file"]
            if selected_path in files:
                sample = selected_path
                sample_note = (
                    f" この画像単独のAPは{selected['AP'] * 100:.2f}。"
                    "共通6サンプルから選定した例で、全体APとは異なる。"
                )
    relative = sample.relative_to(experiment).as_posix()
    heading = text.index("## 予測可視化")
    start_marker = "<!-- KEYPOINT_REPRESENTATIVE_START -->"
    end_marker = "<!-- KEYPOINT_REPRESENTATIVE_END -->"
    condition_note = (
        "GT bboxごとにキーポイントを推定する方式。"
        "GTで位置が未登録の点と接続線は両側で省略し、登録済みの遮蔽点は表示する。"
        if chosen.family != "full_image"
        else "画像全体から対象とキーポイントを同時に予測する方式。"
    )
    block = (
        start_marker
        + "\n"
        + f"代表例：{chosen.identifier} / {NAMES[chosen.identifier]}"
        + f"（test AP {score(chosen):.2f}）。"
        + sample_note
        + "\n"
        + condition_note
        + "\n\n"
        + f"![{chosen.identifier} の予測例]({relative})\n"
        + end_marker
    )
    if start_marker in text[heading:]:
        start = text.index(start_marker, heading)
        end = text.index(end_marker, start) + len(end_marker)
        return text[:start] + block + text[end:]
    match = re.search(r"!\[[^\]\n]*\]\([^\n)]+\)", text[heading:])
    if match is None:
        return text
    start, end = heading + match.start(), heading + match.end()
    return text[:start] + block + text[end:]


def publish(experiment: Path) -> dict[str, int]:
    """Generate CPU-only figures and update discussion from saved evaluations.

    Args:
        experiment: Experiment directory containing README, runs and results.

    Returns:
        Number of final evaluations and available validation histories.
    """
    destination = experiment / "results/curves"
    destination.mkdir(parents=True, exist_ok=True)
    runs = collect_runs(experiment)
    total = len(json.loads((experiment / "comparisons.json").read_text()))
    render_curves(runs, destination)
    analysis = "\n".join(
        [
            "### ② val 精度の epoch 推移",
            "",
            "![val APのepoch推移](results/curves/validation_ap.png)",
            "",
            "![val AP50のepoch推移](results/curves/validation_ap50.png)",
            "",
            (
                "実測epochを点で示し、未評価epochの値は補完しない。"
                "実線は最終test評価済み、破線は最終test評価前の条件。"
                "入力情報・ラベル予算が異なる条件の直接順位付けはしない。"
            ),
            (
                "R1のval曲線は公式pose validatorの値で、他方式の共通COCO評価とは"
                "区別する。test表は全方式で共通COCO評価。"
                "P13 は 300 epochs 学習したが、横軸を他の方式とそろえて 100 epoch までを表示する。"
            ),
            "[図の元データ](results/curves/validation_history.json)",
            "",
            render_discussion(runs, total),
        ]
    )
    readme = experiment / "README.md"
    content = replace_sections(readme.read_text(), analysis)
    readme.write_text(update_representative(content, experiment, runs))
    return {
        "final_evaluations": sum(r.final is not None for r in runs),
        "validation_histories": sum(bool(r.metrics["AP"]) for r in runs),
    }
