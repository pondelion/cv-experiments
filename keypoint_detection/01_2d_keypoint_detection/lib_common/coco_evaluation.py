"""Validate saved COCO 17-keypoint predictions and run official COCOeval."""
import contextlib
import copy
import hashlib
import importlib.metadata
import inspect
import io
import json
import math
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

KEYPOINT_NAMES = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
                  'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                  'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
                  'left_knee', 'right_knee', 'left_ankle', 'right_ankle')

METRICS = ('AP', 'AP50', 'AP75', 'AP_medium', 'AP_large',
           'AR', 'AR50', 'AR75', 'AR_medium', 'AR_large')


def sha256(path):
    """Hash the exact input file bytes."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_predictions(rows, image_ids):
    """Reject invalid results without dropping low-score or out-of-frame points.

    Args:
        rows: COCO result dictionaries, one per predicted person.
        image_ids: Exact image IDs submitted for evaluation.

    Raises:
        ValueError: An invalid ID, category, score, or keypoint array is found.
    """
    if not isinstance(rows, list):
        raise ValueError('Predictions must be a JSON list')
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Each prediction must be a dictionary')
        if type(row.get('image_id')) is not int or row['image_id'] not in image_ids:
            raise ValueError('Unknown or invalid image_id')
        if type(row.get('category_id')) is not int or row['category_id'] != 1:
            raise ValueError('Only category_id=1 (person) is supported')
        score = row.get('score')
        if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Person score must be finite in [0,1]')
        kpts = row.get('keypoints')
        if not isinstance(kpts, list) or len(kpts) != 51:
            raise ValueError('Expected exactly 17 (x,y,confidence) triples')
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in kpts):
            raise ValueError('Keypoint values must be finite numbers')
        if any(not 0 <= c <= 1 for c in kpts[2::3]):
            raise ValueError('Predicted keypoint confidence must be in [0,1], not COCO ground-truth v')
        if 'bbox' in row or 'segmentation' in row:
            raise ValueError('Use keypoints-only results; remove bbox/segmentation to avoid loadRes branch ambiguity')


def evaluate(ground_truth, predictions, image_ids=None):
    """Run official keypoint evaluation on an explicit image universe.

    Args:
        ground_truth: COCO keypoint dataset dictionary.
        predictions: List of COCO keypoint result dictionaries.
        image_ids: Optional subset. Defaults to all ground-truth images.

    Returns:
        Dictionary of raw and percent metrics, counts, and official settings.
    """
    available = {i['id'] for i in ground_truth['images']}
    if image_ids is None:
        selected = sorted(available)
    else:
        if not isinstance(image_ids, list) or any(type(i) is not int for i in image_ids):
            raise ValueError('image_ids must be an integer list')
        if len(image_ids) != len(set(image_ids)) or not set(image_ids) <= available:
            raise ValueError('Invalid or duplicate evaluation image IDs')
        selected = sorted(image_ids)
    if not selected:
        raise ValueError('Evaluation image set must not be empty')
    categories = ground_truth.get('categories', [])
    if len(categories) != 1 or categories[0]['id'] != 1 or tuple(categories[0].get('keypoints', [])) != KEYPOINT_NAMES:
        raise ValueError('Expected COCO person category with the official 17-keypoint order')
    validate_predictions(predictions, set(selected))
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(ground_truth)
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(copy.deepcopy(predictions))
        else:
            # COCO.loadRes indexes result[0]; explicitly support no detections.
            dt = COCO()
            dt.dataset = {'images': copy.deepcopy(ground_truth['images']),
                          'categories': copy.deepcopy(categories), 'annotations': []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, 'keypoints')
        evaluator.params.imgIds = selected
        evaluator.params.catIds = [1]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    raw = {k: (None if v < 0 else float(v)) for k, v in zip(METRICS, evaluator.stats)}
    return {'scores': raw, 'scores_x100': {k: None if v is None else v * 100 for k, v in raw.items()},
            'images': len(selected), 'image_ids': selected, 'predictions': len(predictions),
            'images_with_predictions': len({r['image_id'] for r in predictions}),
            'evaluator': {'name': 'pycocotools.COCOeval', 'version': importlib.metadata.version('pycocotools'),
                          'source_sha256': sha256(inspect.getfile(COCOeval)), 'numpy': np.__version__,
                          'iouType': 'keypoints', 'maxDets': evaluator.params.maxDets,
                          'oks_thresholds': evaluator.params.iouThrs.tolist(),
                          'sigmas': evaluator.params.kpt_oks_sigmas.tolist()}}


def evaluate_files(references, predictions, image_ids=None):
    """Evaluate saved JSON and attach source hashes."""
    result = evaluate(json.loads(Path(references).read_text()),
                      json.loads(Path(predictions).read_text()), image_ids)
    result['inputs'] = {'references_sha256': sha256(references), 'predictions_sha256': sha256(predictions)}
    return result
