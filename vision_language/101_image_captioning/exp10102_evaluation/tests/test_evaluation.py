"""既知の入力・coverage の異常・公式 scorer との一致を検証する。"""

import json
from pathlib import Path
import sys
import tempfile
import subprocess
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.evaluation import backends
from captioning.evaluation.chair import ObjectNormalizer, compute, ground_truth
from captioning.data.io import (
    iter_coco_json_records,
    load_coco_caption_predictions,
    validate_coco_caption_image_ids,
)
from captioning.evaluation import evaluate_captions


REFERENCES = {1: ["a person rides a bicycle", "a man rides a bike"],
              2: ["a dog sits on a chair", "a dog is sitting on the chair"],
              3: ["a red car is parked", "the red car is parked"]}


class EvaluationTests(unittest.TestCase):
    """評価値・対応 ID・物体語の例外を検証する。"""

    def setUp(self) -> None:
        """外部データを変更しない独立したテスト入力を作る。"""
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.refs = self.root / "references.json"
        annotations = [{"id": i * 10 + j, "image_id": i, "caption": text}
                       for i, texts in REFERENCES.items() for j, text in enumerate(texts)]
        self.refs.write_text(json.dumps({"images": [{"id": i} for i in REFERENCES],
                                         "annotations": annotations}))
        self.predictions = self.root / "predictions.json"
        self.write_predictions({i: texts[0] for i, texts in REFERENCES.items()})

    def tearDown(self) -> None:
        """一時入力を解放する。"""
        self.directory.cleanup()

    def write_predictions(self, values: dict[int, str]) -> None:
        """与えられた文を COCO result 形式で保存する。

        Args:
            values: image ID と予測文。
        """
        self.predictions.write_text(json.dumps([{"image_id": i, "caption": text}
                                                for i, text in values.items()]))

    def test_coverage_errors(self) -> None:
        """欠落・余剰・重複 ID・曖昧な ID 型を検出する。"""
        for predictions in ({1: "x"}, {1: "x", 2: "x", 3: "x", 4: "x"}):
            with self.assertRaises(ValueError):
                validate_coco_caption_image_ids(REFERENCES, predictions)
        with self.assertRaises(ValueError):
            validate_coco_caption_image_ids(REFERENCES, {1: "x"}, [1, 1])
        for rows in ([{"image_id": 1, "caption": "a"}, {"image_id": 1, "caption": "b"}],
                     [{"image_id": True, "caption": "a"}],
                     [{"image_id": 1, "caption": 1}],
                     [{"image_id": 1, "caption": "bad ||| protocol"}]):
            self.predictions.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                load_coco_caption_predictions(self.predictions)

    def test_empty_caption_is_retained(self) -> None:
        """空文を欠落と区別し、tokenizer が画像の対応を失わないことを確認する。"""
        tokenized = backends.tokenize({1: [""], 2: ["A CAT!"], 3: [" "]},
                                      backends.DEFAULT_CACHE, 30)
        self.assertEqual(tokenized, {1: [""], 2: ["a cat"], 3: [""]})
        self.write_predictions({1: "", 2: " ", 3: ""})
        result = evaluate_captions(self.refs, self.predictions, metrics=("bleu", "rouge", "cider"))
        self.assertEqual(result["coverage"]["empty_predictions"], 3)
        self.assertTrue(all(abs(value) < 1e-8 for value in result["scores"].values()))

    def test_matches_official_scorers(self) -> None:
        """BLEU・ROUGE-L・CIDEr-D が移植元 scorer の値と一致する。"""
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.rouge.rouge import Rouge

        result = evaluate_captions(self.refs, self.predictions, metrics=("bleu", "rouge", "cider"))
        refs = backends.tokenize(REFERENCES, backends.DEFAULT_CACHE, 30)
        pred = backends.tokenize({i: [texts[0]] for i, texts in REFERENCES.items()},
                                backends.DEFAULT_CACHE, 30)
        direct_bleu, _ = Bleu(4).compute_score(refs, pred, verbose=0)
        for k, value in enumerate(direct_bleu, 1):
            self.assertAlmostEqual(result["scores"][f"BLEU_{k}"], value, places=12)
        self.assertAlmostEqual(result["scores"]["ROUGE_L"], Rouge().compute_score(refs, pred)[0])
        self.assertAlmostEqual(result["scores"]["CIDEr_D"], Cider().compute_score(refs, pred)[0])
        self.assertGreater(result["scores"]["CIDEr_D"], 0)
        self.write_predictions({1: REFERENCES[2][0], 2: REFERENCES[3][0], 3: REFERENCES[1][0]})
        shifted = evaluate_captions(self.refs, self.predictions, metrics=("cider", "rouge"))
        self.assertLess(shifted["scores"]["CIDEr_D"], result["scores"]["CIDEr_D"])
        self.assertLess(shifted["scores"]["ROUGE_L"], result["scores"]["ROUGE_L"])

    def test_meteor_matches_official_wrapper(self) -> None:
        """METEOR の公式 wrapper と corpus・sentence score が一致する。"""
        from pycocoevalcap.meteor.meteor import Meteor

        refs = backends.tokenize(REFERENCES, backends.DEFAULT_CACHE, 30)
        pred = {1: ["a person riding a bike"], 2: ["a cat sits"], 3: [""]}
        actual, individual = backends.meteor(refs, pred, 60, 1024)
        original_popen = subprocess.Popen

        def bounded_popen(command, *args, **kwargs):
            """公式 wrapper の Java 起動時だけ資源上限を設定する。

            Args:
                command: 公式 wrapper の起動コマンド。
                *args: Popen に渡す追加の位置引数。
                **kwargs: Popen に渡すキーワード引数。

            Returns:
                起動した Java process。
            """
            command = [value for value in command[1:] if not value.startswith("-Xmx")]
            return original_popen(backends.java_command(1024) + command, *args, **kwargs)

        with patch("pycocoevalcap.meteor.meteor.subprocess.Popen", side_effect=bounded_popen):
            official = Meteor()
        try:
            expected, expected_individual = official.compute_score(refs, pred)
            self.assertAlmostEqual(actual, expected, places=12)
            for a, b in zip(individual, expected_individual):
                self.assertAlmostEqual(a, b, places=12)
        finally:
            # Keep cleanup on the wrapper's own path, including exceptional test exits.
            output, errors = official.meteor_p.stdout, official.meteor_p.stderr
            del official
            output.close()
            errors.close()

    def test_subset_is_explicit(self) -> None:
        """部分予測は既定では失敗し、ID 明示時だけ subset として報告する。"""
        self.write_predictions({1: REFERENCES[1][0]})
        with self.assertRaises(ValueError):
            evaluate_captions(self.refs, self.predictions, metrics=("cider",))
        result = evaluate_captions(self.refs, self.predictions, metrics=("cider",), image_ids=[1])
        self.assertTrue(result["coverage"]["subset"])
        self.assertEqual(result["protocol"]["cider_df_images"], 1)
        # IDF is zero on a one-image corpus, not an erroneous perfect CIDEr score.
        self.assertEqual(result["scores"]["CIDEr_D"], 0)

    def test_streaming_categories_after_masks(self) -> None:
        """文字列中のキー名と配列キーを混同せず、末尾の categories を読む。"""
        path = self.root / "instances.json"
        path.write_text(json.dumps({"info": {"note": '"categories": [ is just text'},
                                   "images": [{"id": 1}],
                                   "annotations": [{"image_id": 1, "category_id": 1}],
                                   "categories": [{"id": 1, "name": "person"}]}))
        self.assertEqual(
            list(iter_coco_json_records(path, 'categories')),
            [{'id': 1, 'name': 'person'}],
        )

    def test_chair_rules_and_weighted_denominator(self) -> None:
        """複合語・単数化・文平均と物体平均の区別を検証する。"""
        normalizer = ObjectNormalizer(backends.DEFAULT_CACHE)
        self.assertEqual([x["object"] for x in normalizer.mentions("Two men ride bicycles.")],
                         ["person", "bicycle"])
        self.assertEqual([x["object"] for x in normalizer.mentions("A baby dog eats a hot dog.")],
                         ["dog", "hot dog"])
        self.assertEqual([x["object"] for x in normalizer.mentions("The seat of the toilet.")],
                         ["toilet"])
        scores, details = compute({1: "A dog and a cat and a cat.", 2: "A dog."},
                                  {1: {"dog"}, 2: {"dog"}}, normalizer)
        self.assertEqual(scores["CHAIR_i"], 2 / 4)
        self.assertEqual(scores["CHAIR_s"], 1 / 2)
        self.assertAlmostEqual(details[1]["CHAIR_i"], 2 / 3)
        undefined, _ = compute({1: ""}, {1: set()}, normalizer)
        self.assertIsNone(undefined["CHAIR_i"])
        self.assertEqual(undefined["CHAIR_s"], 0)

    def test_chair_uses_captions_and_instances(self) -> None:
        """caption のみにある物体と、crowd category の両方を正解へ含める。"""
        normalizer = ObjectNormalizer(backends.DEFAULT_CACHE)
        path = self.root / "instances.json"
        path.write_text(json.dumps({"images": [{"id": 1}],
            "annotations": [{"image_id": 1, "category_id": 1, "iscrowd": 1}],
            "categories": [{"id": 1, "name": "person"}]}))
        self.assertEqual(ground_truth({1: ["A dog."]}, [path], normalizer),
                         {1: {"person", "dog"}})


if __name__ == "__main__":
    unittest.main()
