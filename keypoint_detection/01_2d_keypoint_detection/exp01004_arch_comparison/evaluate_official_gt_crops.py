"""Evaluate official R1 best weights on GT crops without retraining."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[2]
sys.path.insert(0, str(EXP.parent / "lib_common"))


def update_results(run: Path) -> None:
    """Publish completed crop evaluation separately from full-image results.

    Args:
        run: Official run with both additional split evaluations completed.
    """
    evaluations = {
        split: json.loads(
            (run / f"evaluation_{split}_gt_crops/metrics.json").read_text()
        )
        for split in ("val", "test")
    }
    output = EXP / "results/official_gt_crops.json"
    output.write_text(json.dumps(evaluations, indent=2) + "\n")
    val = evaluations["val"]["scores"]
    test = evaluations["test"]["scores"]
    start = "<!-- OFFICIAL_GT_CROPS_START -->"
    end = "<!-- OFFICIAL_GT_CROPS_END -->"
    block = "\n".join(
        [
            start,
            "#### 公式R1：GT bbox crop入力での追加評価",
            "",
            "| 入力条件 | val AP | test AP | test AP50 | test AP75 | test AR |",
            "|---|---:|---:|---:|---:|---:|",
            (
                "| [R1 / GT bbox crop](results/official_gt_crops.json) | "
                f"{val['AP'] * 100:.2f} | {test['AP'] * 100:.2f} | "
                f"{test['AP50'] * 100:.2f} | {test['AP75'] * 100:.2f} | "
                f"{test['AR'] * 100:.2f} |"
            ),
            "",
            (
                "他方式と同じGT bbox crop（256×192、余白1.25倍）を入力し、"
                "公式API内部で256×256へletterboxする。両splitとも共通COCO評価。"
            ),
            "",
            "<details>",
            "<summary>追加評価の条件</summary>",
            "",
            (
                "画像全体で学習したR1のbest重みを再利用し、推論入力のみ変更。"
                "GT cropで学習した公式モデルの結果ではない。"
                "YOLOの検出headは残り、crop内で与えたGT bboxとIoU最大の検出を選ぶ。"
                "GTキーポイントによる選択は行わず、検出なしは未検出として評価する。"
                "確信度は公式検出scoreを使う。推論入力の比較であり、"
                "学習条件までcrop方式と一致させた比較ではない。"
            ),
            "",
            "</details>",
            end,
        ]
    )
    readme = EXP / "README.md"
    content = readme.read_text()
    if start in content:
        begin = content.index(start)
        finish = content.index(end, begin) + len(end)
        content = content[:begin] + block + content[finish:]
    else:
        marker = "<!-- KEYPOINT_RESULTS_END -->"
        content = content.replace(marker, marker + "\n\n" + block, 1)
    readme.write_text(content)


def main() -> None:
    """Export val/test GT-crop predictions using bounded GPU memory."""
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from keypoints.integrations.ultralytics.gt_crops import evaluate_gt_crops

    run = (
        EXP
        / "runs/yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100"
    )
    for split in ("val", "test"):
        output = run / f"evaluation_{split}_gt_crops/metrics.json"
        if output.exists():
            print(f"Already evaluated: {split}", flush=True)
            continue
        torch.cuda.set_per_process_memory_fraction(0.12, 0)
        result = evaluate_gt_crops(ROOT, run, split, batch_size=8)
        print(json.dumps({"split": split, **result}), flush=True)
    update_results(run)


if __name__ == "__main__":
    main()
