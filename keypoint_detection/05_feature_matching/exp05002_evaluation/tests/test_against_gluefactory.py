"""The exp05002 matching pipeline against exp04002 and glue-factory (CPU, 2 threads).

Run from the repository root:
    .venv/bin/python -m unittest discover keypoint_detection/05_feature_matching/exp05002_evaluation/tests

The scoring functions are 04xxx's (already checked against glue-factory in
exp04002); these tests check what 05xxx adds: the pair loop with its feature
cache, and the wrappers of the public matchers (same inputs -> same matches
as glue-factory's own wrappers). glue-factory is read from ``vendor/glue-factory``.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
REPOSITORY = TASK.parents[1]
GLUEFACTORY = REPOSITORY / "vendor" / "glue-factory"
DATASETS = REPOSITORY / "datasets"
EXP04002 = REPOSITORY / "keypoint_detection" / "04_local_feature_detection" / "exp04002_evaluation"
sys.path.insert(0, str(TASK / "lib_common"))
sys.path.insert(0, str(GLUEFACTORY))
torch.set_num_threads(2)
if not hasattr(np, "trapz"):  # glue-factory still calls the name removed in NumPy 2.x
    np.trapz = np.trapezoid

from feature_matching import public  # noqa: E402
from feature_matching.evaluate import evaluate_homography  # noqa: E402
from feature_matching.shared04 import HPatches  # noqa: E402

CPU = torch.device("cpu")


def hpatches(limit: int) -> HPatches:
    """The first ``limit`` HPatches pairs (04xxx loader)."""
    dataset = HPatches(DATASETS / "hpatches" / "hpatches-sequences-release")
    dataset.items = dataset.items[:limit]
    return dataset


def gluefactory_view(image: torch.Tensor) -> dict:
    """glue-factory's view of a (3, H, W) image: batched image and (W, H) size."""
    return {"image": image[None], "image_size": torch.tensor([[image.shape[-1], image.shape[-2]]],
                                                              dtype=torch.float32)}


@unittest.skipUnless(GLUEFACTORY.exists(), "vendor/glue-factory missing")
class PipelineTests(unittest.TestCase):

    def test_mnn_equals_exp04002(self) -> None:
        """ALIKED + mutual nearest neighbour through the 05xxx loop = exp04002's per-pair values."""
        matchers = public.build_pair_matchers("aliked", ["mnn"], 1024, CPU)
        _, records = evaluate_homography(matchers["mnn"], hpatches(2))
        reference = [json.loads(line) for line in (EXP04002 / "results" / "aliked_hpatches.pairs.jsonl")
                     .read_text().splitlines()[:2]]
        for ours, ref in zip(records, reference):
            self.assertEqual(ours["name"], ref["name"])
            for key in ("num_matches", "H_error_ransac", "H_error_dlt", "prec@1px", "prec@3px"):
                self.assertEqual(ours[key], ref[key], key)

    def test_feature_cache(self) -> None:
        """A second matcher on the same images reuses the features: same keypoints, no new extraction."""
        matchers = public.build_pair_matchers("superpoint", ["mnn", "lightglue"], 256, CPU)
        pair = hpatches(1)[0]
        matchers["mnn"](pair.image0, pair.image1)
        cache = matchers["lightglue"].cache
        self.assertIs(cache, matchers["mnn"].cache)
        self.assertEqual(len(cache), 2)
        matchers["lightglue"](pair.image0, pair.image1)
        self.assertEqual(len(cache), 2)

    def test_lightglue_wrapper(self) -> None:
        """Our LightGlue call = glue-factory's ``lightglue_pretrained`` on the same features (SuperPoint, SIFT)."""
        from gluefactory.models import get_model

        pair = hpatches(1)[0]
        for features in ("superpoint", "sift"):
            extract = public.public_extractor(features, 512, CPU)
            f0, f1 = extract(pair.image0[None]), extract(pair.image1[None])
            size0 = (pair.image0.shape[-1], pair.image0.shape[-2])
            size1 = (pair.image1.shape[-1], pair.image1.shape[-2])
            ours = public.lightglue_matcher(features, CPU)(f0, f1, size0, size1)
            model = get_model("matchers.lightglue_pretrained")(
                {"features": features, "depth_confidence": -1, "width_confidence": -1,
                 "filter_threshold": 0.1}).eval()
            data = {"view0": gluefactory_view(pair.image0), "view1": gluefactory_view(pair.image1)}
            for i, f in enumerate((f0, f1)):
                data.update({f"{k}{i}": v[None] for k, v in f.items()})
            with torch.no_grad():
                ref = model(data)["matches0"][0]
            torch.testing.assert_close(ours, ref, msg=features)
            self.assertGreater(int((ours > -1).sum()), 50)

    def test_superglue_wrapper(self) -> None:
        """Our SuperGlue call = glue-factory's ``gluefactory_nonfree.superglue`` (full forward with the image)."""
        from gluefactory.models import get_model

        pair = hpatches(1)[0]
        extract = public.public_extractor("superpoint", 512, CPU)
        f0, f1 = extract(pair.image0[None]), extract(pair.image1[None])
        size0 = (pair.image0.shape[-1], pair.image0.shape[-2])
        size1 = (pair.image1.shape[-1], pair.image1.shape[-2])
        ours = public.superglue_matcher(CPU)(f0, f1, size0, size1)
        model = get_model("gluefactory_nonfree.superglue")({}).eval()
        data = {"view0": gluefactory_view(pair.image0), "view1": gluefactory_view(pair.image1)}
        for i, f in enumerate((f0, f1)):
            data.update({f"{k}{i}": v[None] for k, v in f.items()})
        with torch.no_grad():
            ref = model(data)["matches0"][0].long()
        torch.testing.assert_close(ours, ref)
        self.assertGreater(int((ours > -1).sum()), 50)

    def test_loftr_wrapper(self) -> None:
        """Our LoFTR pair matcher = glue-factory's ``kornia_loftr`` on the grey image."""
        from gluefactory.models import get_model

        pair = hpatches(1)[0]
        ours = public.LoFTRPair(CPU)(pair.image0, pair.image1)
        model = get_model("matchers.kornia_loftr")({}).eval()
        views = [{"image": public.kornia_grey(im[None])} for im in (pair.image0, pair.image1)]
        with torch.no_grad():
            ref = model({"view0": views[0], "view1": views[1]})
        np.testing.assert_array_equal(ours.points0, ref["keypoints0"][0].double().numpy())
        np.testing.assert_array_equal(ours.points1, ref["keypoints1"][0].double().numpy())
        self.assertGreater(len(ours.points0), 50)


if __name__ == "__main__":
    unittest.main()
