"""Evaluate saved keypoint predictions; does not load models or download data."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib_common'))
from coco_evaluation import evaluate_files


def main():
    """Evaluate the full selected annotation set unless an explicit subset is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--image-ids', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ids = json.loads(args.image_ids.read_text()) if args.image_ids else None
    result = evaluate_files(args.references, args.predictions, ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['scores_x100'], indent=2))


if __name__ == '__main__':
    main()
