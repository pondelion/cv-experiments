"""少数の COCO val 参照文から既知の予測を作り、評価コードを確認する。"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib_common"))

from captioning.data.io import save_json
from captioning.evaluation import METRICS, evaluate_captions


ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    """正解参照の再出力と画像をずらした出力を、小さな val subset で比較する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results/checks")
    parser.add_argument("--java-heap-mb", type=int, default=1536)
    args = parser.parse_args()
    if not 2 <= args.count <= 32:
        parser.error("Checks use 2 to 32 val images")
    reference = ROOT / "datasets/coco_caption_karpathy/annotations/captions_val.json"
    document = json.loads(reference.read_text())
    ids = [image["id"] for image in document["images"][:args.count]]
    first = {}
    for annotation in document["annotations"]:
        if annotation["image_id"] in ids:
            first.setdefault(annotation["image_id"], annotation["caption"])
    save_json(args.output_dir / "image_ids.json", ids)
    summary = {"purpose": "evaluator verification, not model performance",
               "subset_images": args.count, "checks": {}}
    for scenario in ("reference_copy", "shifted"):
        predictions = [{
            'image_id': image_id,
            'caption': first[ids[(j + (scenario == 'shifted')) % len(ids)]],
        }
                       for j, image_id in enumerate(ids)]
        path = args.output_dir / f"{scenario}.predictions.json"
        save_json(path, predictions)
        result = evaluate_captions(reference, path, image_ids=ids, metrics=METRICS,
                                  instance_paths=[ROOT / "datasets/coco/annotations/instances_val2017.json",
                                                  ROOT / "datasets/coco/annotations/instances_train2017.json"],
                                  java_heap_mb=args.java_heap_mb, timeout=180)
        save_json(args.output_dir / f"{scenario}.metrics.json", result)
        summary["checks"][scenario] = result["scores"]
        print(scenario, json.dumps(result["scores"]), flush=True)
    good, shifted = (summary["checks"][name] for name in ("reference_copy", "shifted"))
    for metric in ("CIDEr_D", "ROUGE_L", "METEOR", "SPICE"):
        if not good[metric] > shifted[metric]:
            raise AssertionError(f"Reference copy should beat shifted captions: {metric}")
    if good["CHAIR_i"] != 0 or good["CHAIR_s"] != 0:
        raise AssertionError(
            'Reference captions must not hallucinate against the same ground truth',
        )
    save_json(args.output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
