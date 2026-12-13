"""CPU parity checks against pinned public source."""

from __future__ import annotations

import importlib.util
import json
import unittest
from importlib import import_module
from types import ModuleType

import torch
from test_components import TASK, TinyBackbone, build_loss, build_model
from test_methods import ROOT

require_aligned = import_module(
    "keypoints.config.implementation"
).require_aligned_implementation


def load_dsnt_reference() -> ModuleType:
    """Load the author's pure-torch operations without importing any examples.

    Returns:
        The unmodified dsntnn operations module from the pinned vendor clone.
    """
    source = ROOT / "vendor/dsntnn/dsntnn/__init__.py"
    spec = importlib.util.spec_from_file_location("_dsntnn_reference", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AlignmentTests(unittest.TestCase):
    """Check actual public-code outputs and gradients on small inputs."""

    def test_dsnt_forward_loss_and_gradient_match_author(self) -> None:
        """Match author DSNT coordinates, loss, and gradients."""
        reference = load_dsnt_reference()
        for k in (3, 5):
            model = build_model(
                "dsnt",
                k,
                (64, 64),
                width=16,
                backbone=TinyBackbone(),
                channels=(8, 16, 24, 32),
            ).double()
            images = torch.randn(2, 3, 64, 64, dtype=torch.float64)
            output = model(images)
            logits = output["heatmaps"]
            reference_maps = reference.flat_softmax(logits)
            reference_coordinates = reference.dsnt(reference_maps)
            torch.testing.assert_close(
                output["coordinates"] * 2 - 1,
                reference_coordinates,
                atol=1e-12,
                rtol=1e-12,
            )
            torch.testing.assert_close(output["probabilities"], reference_maps)
            points = torch.rand(2, k, 2, dtype=torch.float64) * 0.6 + 0.2
            known = torch.ones(2, k, dtype=torch.bool)
            known[0, -1] = False
            batch = {"coordinates": points, "known": known, "inside": known}
            criterion = build_loss("dsnt", (64, 64))
            actual = criterion(output, batch)["total"]
            safe_points = torch.where(known[..., None], points, 0) * 2 - 1
            expected = reference.average_loss(
                reference.euclidean_losses(reference_coordinates, safe_points)
                + reference.js_reg_losses(
                    reference_maps, safe_points, sigma_t=1.0
                ),
                known,
            )
            torch.testing.assert_close(
                actual, expected, atol=1e-12, rtol=1e-12
            )
            actual_gradient = torch.autograd.grad(
                actual, logits, retain_graph=True
            )[0]
            expected_gradient = torch.autograd.grad(expected, logits)[0]
            torch.testing.assert_close(
                actual_gradient, expected_gradient, atol=1e-12, rtol=1e-10
            )
            self.assertIsNone(model.head.bias)

    def test_incomplete_ports_are_not_execution_ready(self) -> None:
        """Numerical smoke-test success cannot authorize paper comparisons."""
        root = TASK / "exp01004_arch_comparison"
        rows = json.loads((root / "comparisons.json").read_text())
        for row in rows:
            config = json.loads((root / row["config"]).read_text())
            if row["implementation_status"] == "requires_upstream_alignment":
                with self.subTest(id=row["id"]), self.assertRaises(ValueError):
                    require_aligned(config)
            else:
                require_aligned(config)

    def test_p16_stays_in_the_paper_table(self) -> None:
        """Ensure a blank line cannot detach the last row from its table."""
        text = (TASK / "exp01004_arch_comparison/README.md").read_text()
        lines = text.splitlines()
        index = next(
            i
            for i, line in enumerate(lines)
            if line.startswith("| P16 | [YOLO26")
        )
        self.assertTrue(lines[index - 1].startswith("| P15 |"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main()
