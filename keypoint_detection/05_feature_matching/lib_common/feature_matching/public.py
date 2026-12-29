"""Public matchers with their official weights (exp05002 reference values).

* Extractors (LightGlue package, as exp04002): SuperPoint, ALIKED (n16),
  DISK, SIFT (OpenCV). Budget and detection thresholds as 04xxx.
* Sparse matchers:
  - ``mnn``: mutual nearest neighbour (the fixed 04xxx matcher);
  - ``lightglue``: LightGlue (LightGlue package, official weights for each
    extractor), glue-factory's official evaluation settings (no early stop,
    no point pruning, match threshold 0.1);
  - ``superglue``: SuperGlue outdoor (glue-factory's copy of the official
    model and weights, SuperPoint only), default settings.
* Dense: ``loftr`` (kornia, official outdoor weights), as glue-factory's
  ``kornia_loftr`` wrapper (all matches, no top-k).

Shapes: N = keypoints, D = descriptor size.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .evaluate import PairMatches, SparsePipeline, mutual_nearest_matcher, timed

GLUEFACTORY = Path(__file__).resolve().parents[4] / "vendor" / "glue-factory"


def public_extractor(name: str, max_keypoints: int, device: torch.device):
    """A LightGlue-package extractor (same settings as exp04002).

    Returns:
        Callable image (1, 3, H, W) -> dict of keypoints (N, 2), descriptors
        (N, D) as the extractor outputs them, keypoint_scores (N,) and, for
        SIFT, scales / oris (N,).
    """
    import lightglue

    if name == "aliked":
        model = lightglue.ALIKED(max_num_keypoints=max_keypoints, detection_threshold=0.0)
    elif name == "superpoint":
        model = lightglue.SuperPoint(max_num_keypoints=max_keypoints, detection_threshold=0.0, nms_radius=3)
    elif name == "disk":
        model = lightglue.DISK(max_num_keypoints=max_keypoints, detection_threshold=0.0)
    elif name == "sift":
        model = lightglue.SIFT(max_num_keypoints=max_keypoints, backend="opencv")
    else:
        raise KeyError(name)
    model = model.eval().to(device)

    def run(image: torch.Tensor) -> dict:
        out = model({"image": image})
        return {k: v[0] for k, v in out.items() if k in ("keypoints", "descriptors", "keypoint_scores",
                                                         "scales", "oris")}

    return run


def lightglue_matcher(features: str, device: torch.device):
    """LightGlue with glue-factory's official evaluation settings.

    Returns:
        Callable (features0, features1, size0, size1) -> matches0 (N0,), -1 = unmatched.
    """
    import lightglue

    model = lightglue.LightGlue(features, depth_confidence=-1, width_confidence=-1,
                                filter_threshold=0.1).eval().to(device)

    def run(f0: dict, f1: dict, size0, size1) -> torch.Tensor:
        views = []
        for f, size in ((f0, size0), (f1, size1)):
            view = {k: v[None] for k, v in f.items() if k != "keypoint_scores"}
            view["image_size"] = torch.tensor([size], dtype=torch.float32, device=device)  # (1, 2) = (W, H)
            views.append(view)
        return model({"image0": views[0], "image1": views[1]})["matches0"][0]

    return run


def superglue_matcher(device: torch.device):
    """SuperGlue outdoor (glue-factory's official copy; needs SuperPoint features)."""
    if str(GLUEFACTORY) not in sys.path:
        sys.path.insert(0, str(GLUEFACTORY))
    from gluefactory_nonfree.superglue import SuperGlue

    model = SuperGlue({}).eval().to(device)

    def run(f0: dict, f1: dict, size0, size1) -> torch.Tensor:
        # The model reads the size from image_size; "image" only has to have a shape (no memory, expand).
        data = {f"view{i}": {"image_size": torch.tensor([size], device=device),
                             "image": torch.zeros(1, 1, 1, 1, device=device).expand(1, 1, size[1], size[0])}
                for i, size in enumerate((size0, size1))}
        for i, f in enumerate((f0, f1)):
            data[f"keypoints{i}"] = f["keypoints"][None]
            data[f"descriptors{i}"] = f["descriptors"][None]
            data[f"keypoint_scores{i}"] = f["keypoint_scores"][None]
        return model._forward(data)["matches0"][0].long()

    return run


class LoFTRPair:
    """kornia LoFTR (outdoor) as a pair matcher; grey images, all returned matches.

    Args:
        device: Device.
    """

    def __init__(self, device: torch.device) -> None:
        import kornia

        self.net = kornia.feature.LoFTR(pretrained="outdoor").eval().to(device)
        self.device = device

    def __call__(self, image0: torch.Tensor, image1: torch.Tensor) -> PairMatches:
        def run():
            grey = [kornia_grey(im[None].to(self.device)) for im in (image0, image1)]
            return self.net({"image0": grey[0], "image1": grey[1]})

        out, seconds = timed(run)
        return PairMatches(out["keypoints0"].cpu().double().numpy(), out["keypoints1"].cpu().double().numpy(),
                           0.0, seconds)


def kornia_grey(image: torch.Tensor) -> torch.Tensor:
    """(1, 3, H, W) RGB -> (1, 1, H, W) grey (kornia's rgb_to_grayscale weights, as glue-factory's loader)."""
    import kornia

    return kornia.color.rgb_to_grayscale(image)


def mnn_on_normalised(f0: dict, f1: dict, size0, size1) -> torch.Tensor:
    """The 04xxx matcher, which reads L2-normalised descriptors."""
    return mutual_nearest_matcher({"descriptors": F.normalize(f0["descriptors"], dim=-1)},
                                  {"descriptors": F.normalize(f1["descriptors"], dim=-1)}, size0, size1)


def build_pair_matchers(extractor: str | None, matchers: list[str], max_keypoints: int,
                        device: torch.device) -> dict:
    """Pair matchers for exp05002 configurations; sparse ones share one extractor and its feature cache.

    Args:
        extractor: aliked / superpoint / disk / sift, or None for dense matchers.
        matchers: Any of mnn / lightglue / superglue (sparse) or loftr (dense).
        max_keypoints: Keypoint budget of the benchmark.
        device: Device.

    Returns:
        {matcher name: pair matcher}.
    """
    out, cache = {}, {}
    extract = public_extractor(extractor, max_keypoints, device) if extractor else None
    for name in matchers:
        if name == "loftr":
            out[name] = LoFTRPair(device)
        elif name == "mnn":
            out[name] = SparsePipeline(extract, mnn_on_normalised, device, cache)
        elif name == "lightglue":
            out[name] = SparsePipeline(extract, lightglue_matcher(extractor, device), device, cache)
        elif name == "superglue":
            assert extractor == "superpoint", "SuperGlue's official weights are for SuperPoint"
            out[name] = SparsePipeline(extract, superglue_matcher(device), device, cache)
        else:
            raise KeyError(name)
    return out
