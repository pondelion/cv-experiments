"""Small CPU-only tests for evaluator semantics and official parity."""
import contextlib
import copy
import io
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'lib_common'))
from coco_evaluation import KEYPOINT_NAMES, METRICS, evaluate
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def fixture():
    """Return two annotated people plus one negative image."""
    kpts = [v for i in range(17) for v in (70 + i, 75 + i, 2)]
    gt = {'info': {}, 'images': [{'id': i, 'width': 320, 'height': 320} for i in (1, 2, 3)],
          'categories': [{'id': 1, 'name': 'person', 'keypoints': list(KEYPOINT_NAMES)}],
          'annotations': [{'id': i, 'image_id': i, 'category_id': 1,
                           'bbox': [40, 40, 140, 140], 'area': 19600,
                           'iscrowd': 0, 'num_keypoints': 17, 'keypoints': kpts.copy()} for i in (1, 2)]}
    rows = [{'image_id': i, 'category_id': 1, 'score': 0.8,
             'keypoints': [v for j in range(17) for v in (70+j, 75+j, 1)]} for i in (1, 2)]
    return gt, rows


class EvaluationTests(unittest.TestCase):
    def test_official_parity(self):
        gt, rows = fixture()
        wrapped = evaluate(gt, rows)['scores']
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(); coco.dataset = copy.deepcopy(gt); coco.createIndex()
            dt = coco.loadRes(copy.deepcopy(rows))
            ev = COCOeval(coco, dt, 'keypoints'); ev.evaluate(); ev.accumulate(); ev.summarize()
        for key, value in zip(METRICS, ev.stats):
            if value < 0:
                self.assertIsNone(wrapped[key])
            else:
                self.assertAlmostEqual(wrapped[key], value)
        self.assertAlmostEqual(wrapped['AP'], 1.)

    def test_empty_predictions_and_missing_image_predictions(self):
        gt, rows = fixture()
        self.assertEqual(evaluate(gt, [])['scores']['AP'], 0.)
        self.assertLess(evaluate(gt, rows[:1])['scores']['AR'], 1.)
        self.assertEqual(evaluate(gt, rows)['images'], 3)

    def test_shift_and_false_positive_reduce_ap(self):
        gt, rows = fixture()
        shifted = copy.deepcopy(rows)
        shifted[0]['keypoints'][0::3] = [x + 200 for x in shifted[0]['keypoints'][0::3]]
        false_positive = dict(copy.deepcopy(rows[0]), image_id=3, score=0.99)
        self.assertLess(evaluate(gt, shifted)['scores']['AP'], 1.)
        self.assertLess(evaluate(gt, [false_positive] + rows)['scores']['AP'], 1.)

    def test_unlabeled_keypoint_is_ignored(self):
        gt, rows = fixture()
        gt['annotations'][0]['keypoints'][2] = 0
        gt['annotations'][0]['num_keypoints'] = 16
        rows[0]['keypoints'][0] = -9999
        self.assertAlmostEqual(evaluate(gt, rows)['scores']['AP'], 1.)

    def test_prediction_confidence_does_not_mask_oks(self):
        gt, rows = fixture()
        for row in rows:
            row['keypoints'][2::3] = [0]*17
        self.assertAlmostEqual(evaluate(gt, rows)['scores']['AP'], 1.)

    def test_invalid_predictions(self):
        gt, rows = fixture()
        for field, value in [('image_id', 999), ('category_id', 2), ('score', float('nan')),
                             ('keypoints', [0]*50), ('bbox', [0, 0, 1, 1])]:
            with self.subTest(field=field):
                bad = copy.deepcopy(rows); bad[0][field] = value
                with self.assertRaises(ValueError): evaluate(gt, bad)
        bad = copy.deepcopy(rows); bad[0]['keypoints'][2] = 2
        with self.assertRaises(ValueError): evaluate(gt, bad)
        wrong = copy.deepcopy(gt)
        wrong['categories'][0]['keypoints'].reverse()
        with self.assertRaises(ValueError): evaluate(wrong, rows)

    def test_subset_requires_explicit_valid_ids(self):
        gt, rows = fixture()
        with self.assertRaises(ValueError): evaluate(gt, rows, [1])
        with self.assertRaises(ValueError): evaluate(gt, rows, [1, 1])
        self.assertAlmostEqual(evaluate(gt, rows[:1], [1])['scores']['AP'], 1.)

    def test_no_ground_truth_has_undefined_score(self):
        gt, _ = fixture()
        self.assertIsNone(evaluate(gt, [], [3])['scores']['AP'])


if __name__ == '__main__':
    unittest.main()
