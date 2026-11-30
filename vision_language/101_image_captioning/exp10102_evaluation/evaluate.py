"""COCO Karpathy split の保存済み caption を評価する CLI。"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib_common"))

from captioning.evaluation.backends import DEFAULT_CACHE
from captioning.data.io import save_json
from captioning.evaluation import METRICS, evaluate_captions
from captioning.data.splits import DEFAULT_SET, load_split_set, provenance


ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    """CLI 引数を検証し、厳密な coverage で評価して結果を保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-set", default=DEFAULT_SET)
    parser.add_argument(
        '--diagnostic',
        action='store_true',
        help='Allow explicit non-comparison references/IDs',
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--references", type=Path, help="省略時は準備済み Karpathy split")
    parser.add_argument("--image-ids", type=Path, help="subset を評価するときの整数 ID リスト JSON")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--instances", type=Path, nargs="+", default=[
        ROOT / "datasets/coco/annotations/instances_val2017.json",
        ROOT / "datasets/coco/annotations/instances_train2017.json"])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--java-heap-mb", type=int, default=2048)
    args = parser.parse_args()
    if (args.references or args.image_ids) and not args.diagnostic:
        parser.error(
            'Custom references/image IDs require --diagnostic; comparison uses the fixed split set',
        )
    definition = load_split_set(args.split_set)
    reference = args.references or ROOT / f"datasets/coco_caption_karpathy/annotations/captions_{args.split}.json"
    if args.output.resolve() in {reference.resolve(), args.predictions.resolve()}:
        parser.error("Output must not overwrite references or predictions")
    ids = (json.loads(args.image_ids.read_text()) if args.image_ids else
           None if args.diagnostic else definition["image_ids"][args.split])
    if ids is not None and not isinstance(ids, list):
        parser.error("--image-ids must contain a JSON list")
    result = evaluate_captions(reference, args.predictions, metrics=tuple(args.metrics),
                              image_ids=ids, instance_paths=args.instances,
                              cache_dir=args.cache_dir, timeout=args.timeout,
                              java_heap_mb=args.java_heap_mb)
    result["split_set"] = provenance(definition) if not args.diagnostic else None
    result["comparison_eligible"] = not args.diagnostic
    result["split"] = args.split if not args.references else "custom"
    save_json(args.output, result)
    print(json.dumps({"coverage": {k: v for k, v in result["coverage"].items() if k != "image_ids"},
                      "scores": result["scores"], "scores_x100": result["scores_x100"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
