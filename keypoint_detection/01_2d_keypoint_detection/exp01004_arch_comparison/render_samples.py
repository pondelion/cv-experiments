"""Render shared test samples from every available trained condition."""

from __future__ import annotations

import html
import json
import random
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[2]
sys.path.insert(0, str(EXP.parent / "lib_common"))


def main() -> None:
    """Save six common test images per checkpoint and a browsable gallery."""
    from keypoints.visualization.drawing import render_comparison
    from keypoints.visualization.records import iter_records

    runs = []
    for run in sorted((EXP / "runs").iterdir()):
        if not run.is_dir() or not (run / "config.json").exists():
            continue
        cfg = json.loads((run / "config.json").read_text())
        # Main-table runs only: ImageNet backbone, seed 42. Epochs differ per
        # method (P13 uses 300), and old runs live in runs/_archive/.
        if (
            cfg.get("pretrained") is True
            and cfg.get("seed", 42) == 42
            and (run / "evaluation_test/predictions.json").exists()
        ):
            runs.append(run)
    if not runs:
        return
    config = json.loads((runs[0] / "config.json").read_text())
    dataset = json.loads((ROOT / config["datasets"]["test"]).read_text())
    category_id = config["schema"].get("category_id", 1)
    annotations: dict[int, list[dict]] = {}
    for row in sorted(dataset["annotations"], key=lambda r: r["id"]):
        if (
            row["category_id"] == category_id
            and not row.get("iscrowd", 0)
            and any(v > 0 for v in row.get("keypoints", [])[2::3])
        ):
            annotations.setdefault(row["image_id"], []).append(row)
    image_ids = sorted(random.Random(0).sample(sorted(annotations), 6))
    images = {row["id"]: row for row in dataset["images"]}
    destination = EXP / "results/samples"
    destination.mkdir(parents=True, exist_ok=True)
    index = {
        "split": "test",
        "selection_seed": 0,
        "image_ids": image_ids,
        "selection": "Uniform sample of images with labeled instances",
        "legend": (
            "GT: filled=visible, hollow=occluded, unknown points omitted. "
            "GT-box predictions: only GT-labeled points shown, including "
            "occluded points; full-image predictions are unmasked. Colors separate "
            "instances within each panel; they do not assert GT matching."
        ),
        "conditions": [],
    }
    for run in runs:
        cfg = json.loads((run / "config.json").read_text())
        if cfg["datasets"]["test"] != config["datasets"]["test"] or any(
            cfg["schema"].get(key) != config["schema"].get(key)
            for key in (
                "names",
                "edges",
                "flip_indices",
                "sigmas",
                "category_id",
            )
        ):
            raise ValueError("Shared samples require the same test schema")
        saved = run / "evaluation_test/predictions.json"
        records = iter_records(saved)
        selected: dict[int, list[dict]] = {i: [] for i in image_ids}
        full_image = (
            cfg["model"] in ("instances", "yolo26", "yolo26_official")
            and cfg.get("official_input") != "gt_crops"
        )
        threshold = 0.25 if full_image else None
        target_ids = None
        if not full_image:
            coverage = json.loads(
                (run / "evaluation_test/coverage.json").read_text()
            )
            missed = set(coverage.get("missed_annotation_ids", []))
            target_ids = iter(
                annotation_id
                for annotation_id in coverage["processed_annotation_ids"]
                if annotation_id not in missed
            )
        for row in records:
            if target_ids is not None:
                row = {**row, "annotation_id": next(target_ids)}
            if row["image_id"] in selected and (
                threshold is None or row["score"] >= threshold
            ):
                selected[row["image_id"]].append(row)
        status = "completed"
        label = (
            "score >= 0.25"
            if full_image
            else "GT bbox + GT mask"
            if cfg["model"] == "mask_probability"
            else "GT bbox"
        )
        condition = {
            "condition": run.name,
            "id": cfg["comparison_id"],
            "status": status,
            "score_threshold": threshold,
            "prediction_source": str(saved.relative_to(EXP)),
            "samples": [],
        }
        for image_id in image_ids:
            rows = selected[image_id]
            # Keep original crop order; confidence sorting changes GT colors.
            if full_image:
                rows.sort(key=lambda row: row["score"], reverse=True)
            relative = Path(run.name) / "test" / f"{image_id:012d}.jpg"
            render_comparison(
                ROOT / cfg["image_root"] / images[image_id]["file_name"],
                annotations[image_id],
                rows,
                cfg["schema"].get("edges", []),
                f"{cfg['comparison_id']} | {run.name} | {status}",
                destination / relative,
                label,
                uses_gt_boxes=not full_image,
            )
            condition["samples"].append(
                {
                    "image_id": image_id,
                    "file": relative.as_posix(),
                    "n_gt": len(annotations[image_id]),
                    "n_pred": len(rows),
                }
            )
        index["conditions"].append(condition)
        print(f"Rendered {run.name}: {len(image_ids)} images", flush=True)
    (destination / "index.json").write_text(
        json.dumps(index, indent=2, allow_nan=False) + "\n"
    )
    # GitHub shows README.md with inline images (an .html file is shown as
    # source), so the gallery is this Markdown page: 2 panels per row.
    markdown = [
        "# 予測の見本（全条件）",
        "",
        "全条件で同じ test 6 枚（seed 0 で無作為抽出）。各画像は左が正解、右が予測。",
        "",
        "- 正解の塗りつぶし点は見える点、白抜き点は隠れた点。位置が未登録の点と接続線は正解・予測の両方で省略",
        "- 色は 1 枚の中で人物を区別するだけで、正解と予測の対応は示さない",
        "- 切り出し方式は正解 bbox を入力し、予測の確信度で点を除外しない。"
        "一体型（P13・P16・R1）は画像全体を入力し、表示だけ人物の確信度 0.25 以上に絞る（AP の計算には使っていない）",
        "",
    ]
    for condition in sorted(index["conditions"], key=lambda c: c["id"]):
        markdown += [f"## {condition['id']}", "", f"`{condition['condition']}`", ""]
        markdown += [
            f'<img src="{html.escape(sample["file"], quote=True)}" width="49%">'
            for sample in condition["samples"]
        ]
        markdown.append("")
    (destination / "README.md").write_text("\n".join(markdown))


if __name__ == "__main__":
    main()
