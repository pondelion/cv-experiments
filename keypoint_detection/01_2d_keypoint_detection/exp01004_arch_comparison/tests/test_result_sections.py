"""Check measured histories and the required three-part result layout."""

from __future__ import annotations

import json
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

from test_components import TASK  # noqa: F401

history = import_module("keypoints.reporting.history")
publisher = import_module("keypoints.reporting.publisher")
discussion = import_module("keypoints.reporting.discussion")


class ResultSectionTests(unittest.TestCase):
    """Protect metric provenance and the required README sections."""

    def test_sparse_evaluations_are_not_filled(self) -> None:
        """Keep evaluated epochs and ignore incomplete appended lines."""
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            rows = [
                {"epoch": 5, "val": {"scores": {"AP": 0.1}}},
                {"epoch": 6, "val": {}},
                {"epoch": 10, "val": {"scores": {"AP": 0.2}}},
            ]
            (run / "history.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows) + '{"epoch":11'
            )
            values = history.read_metrics(run, False)
            self.assertEqual(values["AP"], [(5, 0.1), (10, 0.2)])
            self.assertEqual(values["AP50"], [])

    def test_official_pose_metrics_are_not_box_metrics(self) -> None:
        """Read pose AP while leaving unrelated box AP/recall unused."""
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "results.csv").write_text(
                "epoch,metrics/mAP50-95(B),metrics/mAP50-95(P),"
                "metrics/mAP50(P),metrics/recall(P)\n"
                "1,0.9,0.12,0.3,0.8\n2,0.8,0.4"
            )
            values = history.read_metrics(run, True)
            self.assertEqual(values, {"AP": [(1, 0.12)], "AP50": [(1, 0.3)]})

    def test_layout_preserves_table_and_is_idempotent(self) -> None:
        """Keep test rows and visible overall discussion on refresh."""
        text = (
            "# Comparison\n\n"
            + publisher.TABLE_START
            + "\n## 精度比較\n\n| P1 | 40.60 |\n"
            + publisher.TABLE_END
            + "\n\n## 予測可視化\n"
        )
        analysis = (
            "### ② val 精度の epoch 推移\n\n![val](curve.png)\n\n"
            "### ③ 結果の考察\n\n全体の考察\n\n"
            "<details>\n<summary>詳細</summary>\n詳細内容\n</details>"
        )
        actual = publisher.replace_sections(text, analysis)
        self.assertIn("| P1 | 40.60 |", actual)
        positions = [
            actual.index(heading)
            for heading in (
                "## 結果",
                "### ① test",
                "### ② val",
                "### ③ 結果の考察",
            )
        ]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(actual.index("全体の考察"), actual.index("<details>"))
        self.assertEqual(actual, publisher.replace_sections(actual, analysis))
        refreshed = actual.replace("### ① test セットの精度", "## 精度比較")
        self.assertEqual(
            actual, publisher.replace_sections(refreshed, analysis)
        )

    def test_unfinished_model_does_not_enter_test_ranking(self) -> None:
        """Keep intermediate val scores out of the final test ranking."""
        scores = {"AP": 0.2, "AP50": 0.4, "AP75": 0.1, "AR": 0.3}
        complete = history.RunHistory(
            "O1",
            "complete",
            {"model": "plain_heatmap"},
            {"test_scores": scores, "selected_epoch": 5},
            {"AP": [(5, 0.21)]},
        )
        active = history.RunHistory(
            "O2",
            "active",
            {"model": "plain_heatmap"},
            None,
            {"AP": [(5, 0.9)]},
        )
        text = discussion.render_discussion([complete, active], 2)
        summary = text.split("<details>", 1)[0]
        self.assertIn("O1 20.00", summary)
        self.assertNotIn("O2", summary)
        self.assertIn("1/2", summary)
        self.assertIn("最終test評価は未確定", text)

    def test_one_graph_and_right_side_legend(self) -> None:
        """Check plot structure without opening image files."""
        from unittest import mock

        figures = import_module("keypoints.reporting.figures")
        run = history.RunHistory(
            "P2a",
            "unet",
            {"model": "unet_heatmap"},
            {"test_scores": {"AP": 0.4}},
            {"AP": [(5, 0.2), (10, 0.4)]},
        )
        with mock.patch("PIL.Image.open", side_effect=AssertionError):
            figure = figures.make_curve_figure([run], "AP")
            self.assertEqual(len(figure.axes), 1)
            axis = figure.axes[0]
            self.assertEqual(
                [text.get_text() for text in axis.get_legend().get_texts()],
                ["P2a U-Net Gaussian"],
            )
            self.assertEqual(set(figures.LEGEND_NAMES), set(discussion.NAMES))
            legend_box = axis.get_legend().get_bbox_to_anchor()
            in_axes = legend_box.transformed(axis.transAxes.inverted())
            self.assertGreater(in_axes.x0, 1)
        import_module("matplotlib.pyplot").close(figure)

    def test_gt_box_display_uses_only_labeled_points(self) -> None:
        """Keep occluded points and ignore confidence when matching GT labels."""
        drawing = import_module("keypoints.visualization.drawing")
        prediction = {"keypoints": [1, 2, 0.001, 3, 4, 0.99, 5, 6, 0]}
        reference = {"keypoints": [1, 2, 2, 0, 0, 0, 5, 6, 1]}
        self.assertEqual(
            drawing.point_display_mask(prediction, reference),
            [True, False, True],
        )
        self.assertEqual(
            drawing.point_display_mask(reference, reference, True),
            [True, False, True],
        )
        self.assertEqual(
            drawing.point_display_mask(prediction, None), [True, True, True]
        )

    def test_representative_uses_highest_completed_test_score(self) -> None:
        """Choose a strong model using metadata without image reads."""
        from unittest import mock

        low = history.RunHistory(
            "O1",
            "low",
            {"model": "plain_heatmap"},
            {"test_scores": {"AP": 0.001}},
            {},
        )
        high = history.RunHistory(
            "P2a",
            "high",
            {"model": "unet_heatmap"},
            {"test_scores": {"AP": 0.4281}},
            {},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("low", "high"):
                sample = root / "results/samples" / name / "test/0001.jpg"
                sample.parent.mkdir(parents=True)
                sample.touch()
            source = "## 予測可視化\n\n![O1](old.jpg)\n\n## 補足\n"
            with mock.patch("PIL.Image.open", side_effect=AssertionError):
                actual = publisher.update_representative(
                    source, root, [low, high]
                )
            self.assertIn("test AP 42.81", actual)
            self.assertIn("results/samples/high/test/0001.jpg", actual)
            self.assertNotIn("old.jpg", actual)
