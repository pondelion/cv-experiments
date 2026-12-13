"""Check at most eight real COCO images using ground truth and shifted points."""
import copy
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib_common'))
from coco_evaluation import evaluate, sha256

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def main():
    """Save a small evaluator check; no image decode, model, or GPU is used."""
    source = ROOT/'datasets/sets/keypoint_detection/coco_keypoints_2k_v1_val.json'
    data = json.loads(source.read_text())
    valid = [a for a in data['annotations'] if a['num_keypoints'] > 0 and not a['iscrowd']]
    ids = sorted({a['image_id'] for a in valid})[:8]
    data['images'] = [i for i in data['images'] if i['id'] in ids]
    data['annotations'] = [a for a in data['annotations'] if a['image_id'] in ids]
    rows = []
    for a in valid:
        if a['image_id'] not in ids:
            continue
        points = a['keypoints'].copy()
        points[2::3] = [float(v > 0) for v in points[2::3]]
        rows.append({'image_id': a['image_id'], 'category_id': 1, 'keypoints': points, 'score': 1.})
    shifted = copy.deepcopy(rows)
    for row in shifted:
        row['keypoints'][0::3] = [x+100 for x in row['keypoints'][0::3]]
    result = {'purpose': 'evaluator validation, not model performance', 'source_sha256': sha256(source),
              'ground_truth_as_prediction': evaluate(data, rows), 'shifted_x_100px': evaluate(data, shifted),
              'no_predictions': evaluate(data, [])}
    if not result['ground_truth_as_prediction']['scores']['AP'] > result['shifted_x_100px']['scores']['AP']:
        raise AssertionError('Shifted keypoints should reduce AP')
    path = HERE/'results/checks.json';path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: v['scores']['AP'] for k, v in result.items() if isinstance(v, dict)}, indent=2))


if __name__ == '__main__':
    main()
