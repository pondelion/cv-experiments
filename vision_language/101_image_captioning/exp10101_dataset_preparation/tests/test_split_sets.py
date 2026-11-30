"""Shared captioning split isolation, immutable IDs and report-layout checks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib_common"))

from captioning.data.dataset import load_coco_caption_split
from captioning.data.splits import DEFAULT_SET, SETS, load_split_set, select_ids
from captioning.data.tokenizer import Vocabulary
from captioning.reporting import render_results, START, END


class SplitSetTests(unittest.TestCase):
    """Check that experiments cannot silently sample different evaluation images."""

    def test_default_counts_and_isolation(self) -> None:
        """Require fixed 20k/1k/5k counts, disjoint IDs and fixed test previews."""
        data = load_split_set(verify_sources=False)
        ids = data["image_ids"]
        self.assertEqual([len(ids[s]) for s in ("train", "val", "test")], [20000, 1000, 5000])
        self.assertFalse(set(ids["train"]) & set(ids["val"]))
        self.assertFalse(set(ids["train"]) & set(ids["test"]))
        self.assertFalse(set(ids["val"]) & set(ids["test"]))
        self.assertEqual(len(set(data["preview_image_ids"])), 6)
        self.assertTrue(set(data["preview_image_ids"]) <= set(ids["test"]))
        self.assertEqual(data["training_protocol"]["max_epochs"], 100)

    def test_selection_is_order_independent_and_nested(self) -> None:
        """Hash selection is reproducible and permits controlled train-size studies."""
        source = list(range(100))
        self.assertEqual(select_ids(source, "train", 20), select_ids(source[::-1], "train", 20))
        self.assertTrue(
            set(select_ids(source, 'train', 10)) <= set(select_ids(source, 'train', 20)),
        )

    def test_modified_id_file_is_rejected(self) -> None:
        """Fail closed if an ID file no longer matches the tracked manifest hash."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / DEFAULT_SET
            destination.mkdir()
            for source in (SETS / DEFAULT_SET).glob("*.json"):
                (destination / source.name).write_bytes(source.read_bytes())
            path = destination / "train_image_ids.json"
            ids = json.loads(path.read_text())
            ids[0] = -1
            path.write_text(json.dumps(ids))
            with patch("captioning.data.splits.SETS", root):
                with self.assertRaises(ValueError):
                    load_split_set(verify_sources=False)

    def test_fixed_ids_keep_references_and_exclude_vocabulary_leak(self) -> None:
        """Load exactly selected IDs and build vocabulary only from selected train text."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.json"
            path.write_text(json.dumps({"images": [{"id": 1, "file_name": "one.jpg"},
                                                    {"id": 2, "file_name": "two.jpg"}],
                "annotations": [{"image_id": 1, "caption": "dog"},
                                {"image_id": 1, "caption": "a dog"},
                                {"image_id": 2, "caption": "forbiddenvalword"}]}))
            images, captions = load_coco_caption_split(path, image_ids=[1])
            self.assertEqual(list(images), [1])
            self.assertEqual(len(captions[1]), 2)
            vocabulary = Vocabulary.from_training_file(path, min_count=1, image_ids=[1])
            self.assertNotIn("forbiddenvalword", vocabulary.indices)
            with self.assertRaises(ValueError):
                load_coco_caption_split(path, image_ids=[99])
            with self.assertRaises(ValueError):
                load_coco_caption_split(path, limit=1, image_ids=[1])

    def test_no_diagnostic_results_in_shared_report(self) -> None:
        """Only completed test records can populate the four-part result section."""
        definition = load_split_set(verify_sources=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results").mkdir()
            (root / "results/a_pilot.json").write_text('{"scores": {"CIDEr_D": 999}}')
            (root / "README.md").write_text("# Test\n\n"+START+"\nold\n"+END+"\n\n## 付録\n")
            render_results(root, definition)
            text = (root / "README.md").read_text()
            self.assertNotIn("999", text)
            self.assertIn("① test", text)
            self.assertIn("② val", text)
            self.assertIn("③ 結果", text)
            self.assertIn("④ test", text)
            self.assertLess(text.index("## 結果"), text.index("## 付録"))

    def test_report_preserves_results_after_training_policy_changes(self) -> None:
        """Accept identical data across policy revisions, but reject changed split IDs."""
        from captioning.data.splits import provenance

        definition = load_split_set(verify_sources=False)
        identity = provenance(definition)
        identity["manifest_sha256"] = "previous training policy"
        record = {"candidate": "A", "run": "completed", "split": "test",
                  "split_set": identity,
                  "reference": {"sha256": definition["splits"]["test"]["reference_sha256"]},
                  "coverage": {"image_ids": definition["image_ids"]["test"]},
                  "scores": {"CIDEr_D": 1.0}, "selected_epoch": 5,
                  "validation_history": [{"epoch": 100, "scores": {"CIDEr_D": 0.9}}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results").mkdir()
            path = root / "results/completed.test.json"
            path.write_text(json.dumps(record))
            (root / "README.md").write_text(START + "\n" + END)
            with patch("captioning.reporting.plot_validation"), \
                    patch("captioning.reporting.preview_predictions", return_value="preview"):
                render_results(root, definition)
            self.assertIn("| A / completed | — | 100 | 5 |", (root / "README.md").read_text())
            self.assertEqual(json.loads(path.read_text())["split_set"], identity)
            identity["image_ids_sha256"]["train"] = "different train data"
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                render_results(root, definition)


if __name__ == "__main__":
    unittest.main()
