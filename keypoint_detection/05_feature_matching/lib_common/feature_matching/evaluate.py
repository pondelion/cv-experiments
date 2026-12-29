"""Run an image-pair matcher over HPatches / the COCO val pairs / MegaDepth-1500 and score it.

A *pair matcher* is any callable ``(image0, image1) -> PairMatches`` that
gets two (3, H, W) RGB images in [0, 1] (already resized by the benchmark,
as in 04xxx) and returns matched points in those images. Two kinds exist:

* sparse: a fixed feature extractor runs on each image, then a matcher
  pairs the two keypoint sets (``SparsePipeline``);
* dense / detector-free: the method looks at both images and outputs the
  matched points directly.

Scoring, RANSAC settings (0.5 px, seed 0 per pair) and summaries are the
04xxx ones (exp04002, checked against glue-factory): HPatches and the COCO
val pairs by the median per pair, MegaDepth-1500 by the mean; AUCs over all
pairs.

Shapes: N = keypoints of one image, D = descriptor size, K = matches.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .shared04 import error_auc, score_homography_pair, score_pose_pair, summarize_hpatches


@dataclass
class PairMatches:
    """Matched points of one image pair.

    Attributes:
        points0 / points1: (K, 2) float64 pixels (centre of the top-left pixel = 0).
        num_keypoints: Mean keypoints per image (sparse) or 0 (dense).
        seconds: Wall time of the pair (both extractions + matching).
    """

    points0: np.ndarray
    points1: np.ndarray
    num_keypoints: float
    seconds: float


PairMatcher = Callable[[torch.Tensor, torch.Tensor], PairMatches]


def timed(function, *args):
    """Run ``function(*args)`` without gradients and return (output, seconds), CUDA-synchronised."""
    synchronise = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    synchronise()
    started = time.perf_counter()
    with torch.no_grad():
        out = function(*args)
    synchronise()
    return out, time.perf_counter() - started


class SparsePipeline:
    """Fixed extractor + keypoint matcher as a pair matcher.

    The features of an image are computed once and reused when the same
    image appears in another pair (HPatches reuses image 1 of a sequence 5
    times, MegaDepth-1500 has 806 images in 1,500 pairs); extraction on a
    fixed device is deterministic, so this only saves time. The reported
    seconds are those of a fresh extraction.

    Args:
        extractor: image (1, 3, H, W) -> keypoints (N, 2), descriptors (N, D), keypoint_scores (N,).
        matcher: (features0, features1, size0, size1) -> matches0 (N0,) long, index into image 1 or -1.
            size = (width, height) of the image.
        device: Device of the extractor and the matcher.
        cache: Feature cache shared with other pipelines of the same extractor (None = own cache).
    """

    def __init__(self, extractor, matcher, device: torch.device, cache: dict | None = None) -> None:
        self.extractor, self.matcher, self.device = extractor, matcher, device
        self.cache: dict[str, tuple[dict, float]] = {} if cache is None else cache

    def features(self, image: torch.Tensor) -> tuple[dict, float]:
        """Features of one (3, H, W) image and the seconds of its extraction."""
        key = hashlib.sha1(image.numpy().tobytes()).hexdigest()
        if key not in self.cache:
            out, seconds = timed(self.extractor, image[None].to(self.device))
            self.cache[key] = ({k: v.detach() for k, v in out.items()}, seconds)
        return self.cache[key]

    def __call__(self, image0: torch.Tensor, image1: torch.Tensor) -> PairMatches:
        (f0, s0), (f1, s1) = self.features(image0), self.features(image1)
        size0, size1 = (image0.shape[-1], image0.shape[-2]), (image1.shape[-1], image1.shape[-2])
        matches0, s_match = timed(self.matcher, f0, f1, size0, size1)
        matches0 = matches0.cpu()
        valid = matches0 > -1
        points0 = f0["keypoints"].cpu()[valid].double().numpy()
        points1 = f1["keypoints"].cpu()[matches0[valid]].double().numpy()
        return PairMatches(points0, points1, (len(f0["keypoints"]) + len(f1["keypoints"])) / 2, s0 + s1 + s_match)


def mutual_nearest_matcher(f0: dict, f1: dict, size0, size1) -> torch.Tensor:
    """The 04xxx matcher (mutual nearest neighbour of the L2-normalised descriptors), as a baseline."""
    from .shared04 import mutual_nearest_neighbours

    return mutual_nearest_neighbours(f0["descriptors"].float().cpu(), f1["descriptors"].float().cpu())


def evaluate_homography(matcher: PairMatcher, dataset, ransac_threshold: float = 0.5) -> tuple[dict, list[dict]]:
    """Score all pairs of HPatches or the COCO val pairs.

    Returns:
        Summary (AUCs, medians, per illumination / viewpoint subset on HPatches) and per-pair records.
    """
    records = []
    for i in range(len(dataset)):
        pair = dataset[i]
        result = matcher(pair.image0, pair.image1)
        size0 = (pair.image0.shape[-1], pair.image0.shape[-2])
        records.append({"name": pair.name, "illumination": pair.illumination,
                        "num_keypoints": result.num_keypoints, "num_matches": len(result.points0),
                        "seconds_per_pair": result.seconds,
                        **score_homography_pair(result.points0, result.points1, pair.homography, size0,
                                                ransac_threshold)})
    summary = summarize(records)
    for subset, flag in (("illumination", True), ("viewpoint", False)):
        part = [r for r in records if r["illumination"] == flag]
        if part:
            summary.update({f"{subset}/{k}": v for k, v in summarize(part).items() if k.startswith("H_error")})
    return summary, records


def summarize(records: list[dict]) -> dict:
    """04xxx HPatches summary, with seconds per pair instead of per image."""
    for r in records:
        r["seconds_per_image"] = r["seconds_per_pair"]  # the 04xxx summary reads this key
    summary = summarize_hpatches(records)
    summary["seconds_per_pair"] = summary.pop("seconds_per_image")
    for r in records:
        del r["seconds_per_image"]
    return summary


def evaluate_pose(matcher: PairMatcher, dataset, ransac_threshold: float = 0.5) -> tuple[dict, list[dict]]:
    """Score all MegaDepth-1500 pairs.

    Returns:
        Summary (pose AUC at 5 / 10 / 20 deg, means) and per-pair records.
    """
    records = []
    for i in range(len(dataset)):
        pair = dataset[i]
        result = matcher(pair.image0, pair.image1)
        records.append({"name": pair.name, "scene": pair.scene, "num_keypoints": result.num_keypoints,
                        "num_matches": len(result.points0), "seconds_per_pair": result.seconds,
                        **score_pose_pair(result.points0, result.points1, pair, ransac_threshold)})
    aucs = error_auc([r["rel_pose_error"] for r in records], (5, 10, 20))
    summary = {f"rel_pose_error@{t}deg": a for t, a in zip((5, 10, 20), aucs)}
    for key in ("epi_prec@1e-4", "epi_prec@5e-4", "epi_prec@1e-3", "num_matches", "num_keypoints"):
        summary[f"m{key}"] = round(float(np.mean([r[key] for r in records])), 3)
    summary["seconds_per_pair"] = float(np.mean([r["seconds_per_pair"] for r in records]))
    return summary, records
