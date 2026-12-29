"""Run a feature extractor over HPatches / MegaDepth-1500 and score it.

An extractor is any callable ``image (1, 3, H, W) in [0, 1] -> dict`` with
keypoints (N, 2) in resized-image pixels, descriptors (N, D) L2-normalized,
and keypoint_scores (N,). It is called once per image of each pair, as in
glue-factory. Matching is the mutual nearest neighbour (fixed for 04xxx).

Summaries follow glue-factory: HPatches per-pair values are summarized by
the median, MegaDepth-1500 by the mean; AUCs over all pairs. RANSAC is
seeded per pair (``cv2.setRNGSeed(0)``) so that a run is reproducible.
"""

from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np
import torch

from .benchmarks import HPatches, MegaDepth1500
from .metrics import (
    corner_error,
    epipolar_error,
    error_auc,
    essential_ransac,
    homography_dlt,
    homography_ransac,
    mutual_nearest_neighbours,
    pose_error,
    symmetric_transfer_error,
)

Extractor = Callable[[torch.Tensor], dict]


def extract_and_match(extractor: Extractor, image0: torch.Tensor, image1: torch.Tensor,
                      device: torch.device) -> tuple[np.ndarray, np.ndarray, dict]:
    """Features of both images and their mutual nearest neighbours.

    Returns:
        Matched points (K, 2) in image 0 and image 1, and counts / seconds.
    """
    outputs, seconds = [], []
    for image in (image0, image1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            out = extractor(image[None].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        outputs.append({k: v.detach().float().cpu() for k, v in out.items()})
    matches = mutual_nearest_neighbours(outputs[0]["descriptors"], outputs[1]["descriptors"])
    valid = matches > -1
    pts0 = outputs[0]["keypoints"][valid].double().numpy()
    pts1 = outputs[1]["keypoints"][matches[valid]].double().numpy()
    info = {"num_keypoints": (len(outputs[0]["keypoints"]) + len(outputs[1]["keypoints"])) / 2,
            "num_matches": len(pts0), "seconds_per_image": float(np.mean(seconds))}
    return pts0, pts1, info


def score_homography_pair(pts0, pts1, homography, size0, ransac_threshold: float) -> dict:
    """Per-pair HPatches values (glue-factory's eval_matches_homography + estimators)."""
    errors = symmetric_transfer_error(pts0, pts1, homography) if len(pts0) else np.zeros(0)
    record = {
        "prec@1px": float((errors < 1).mean()) if len(errors) else 0.0,
        "prec@3px": float((errors < 3).mean()) if len(errors) else 0.0,
    }
    dlt = homography_dlt(pts0, pts1)
    record["H_error_dlt"] = corner_error(dlt, homography, size0) if dlt is not None else float("inf")
    cv2.setRNGSeed(0)
    ransac = homography_ransac(pts0, pts1, ransac_threshold)
    record["H_error_ransac"] = corner_error(ransac, homography, size0) if ransac is not None else float("inf")
    return record


def evaluate_hpatches(extractor: Extractor, dataset: HPatches, device: torch.device,
                      ransac_threshold: float = 0.5) -> tuple[dict, list[dict]]:
    """Score all HPatches pairs.

    Returns:
        Summary (AUCs, medians, also per illumination / viewpoint subset)
        and per-pair records.
    """
    records = []
    for i in range(len(dataset)):
        pair = dataset[i]
        pts0, pts1, info = extract_and_match(extractor, pair.image0, pair.image1, device)
        size0 = (pair.image0.shape[-1], pair.image0.shape[-2])
        record = {"name": pair.name, "illumination": pair.illumination, **info,
                  **score_homography_pair(pts0, pts1, pair.homography, size0, ransac_threshold)}
        records.append(record)
    summary = summarize_hpatches(records)
    for subset, flag in (("illumination", True), ("viewpoint", False)):
        subset_records = [r for r in records if r["illumination"] == flag]
        if not subset_records:
            continue
        part = summarize_hpatches(subset_records)
        summary.update({f"{subset}/{k}": v for k, v in part.items() if k.startswith("H_error")})
    return summary, records


def summarize_hpatches(records: list[dict]) -> dict:
    """AUC of the corner error at 1 / 3 / 5 px and per-pair medians."""
    summary = {}
    for key in ("H_error_ransac", "H_error_dlt"):
        aucs = error_auc([r[key] for r in records], (1, 3, 5))
        summary.update({f"{key}@{t}px": a for t, a in zip((1, 3, 5), aucs)})
    for key in ("prec@1px", "prec@3px", "num_matches", "num_keypoints"):
        summary[f"m{key}"] = round(float(np.median([r[key] for r in records])), 3)
    summary["seconds_per_image"] = float(np.mean([r["seconds_per_image"] for r in records]))
    return summary


def score_pose_pair(pts0, pts1, pair, ransac_threshold: float) -> dict:
    """Per-pair MegaDepth values (epipolar precision + robust pose error)."""
    errors = epipolar_error(pts0, pts1, pair.intrinsics0, pair.intrinsics1, pair.rotation, pair.translation)
    record = {}
    for t in ("1e-4", "5e-4", "1e-3"):
        record[f"epi_prec@{t}"] = float((errors < float(t)).mean()) if len(errors) else 0.0
    cv2.setRNGSeed(0)
    estimate = essential_ransac(pts0, pts1, pair.intrinsics0, pair.intrinsics1, ransac_threshold)
    record["rel_pose_error"] = (pose_error(*estimate, pair.rotation, pair.translation)
                                if estimate is not None else float("inf"))
    return record


def evaluate_megadepth(extractor: Extractor, dataset: MegaDepth1500, device: torch.device,
                       ransac_threshold: float = 0.5) -> tuple[dict, list[dict]]:
    """Score all MegaDepth-1500 pairs.

    Returns:
        Summary (pose AUC at 5 / 10 / 20 deg, means) and per-pair records.
    """
    records = []
    for i in range(len(dataset)):
        pair = dataset[i]
        pts0, pts1, info = extract_and_match(extractor, pair.image0, pair.image1, device)
        records.append({"name": pair.name, "scene": pair.scene, **info,
                        **score_pose_pair(pts0, pts1, pair, ransac_threshold)})
    aucs = error_auc([r["rel_pose_error"] for r in records], (5, 10, 20))
    summary = {f"rel_pose_error@{t}deg": a for t, a in zip((5, 10, 20), aucs)}
    for key in ("epi_prec@1e-4", "epi_prec@5e-4", "epi_prec@1e-3", "num_matches", "num_keypoints"):
        summary[f"m{key}"] = round(float(np.mean([r[key] for r in records])), 3)
    summary["seconds_per_image"] = float(np.mean([r["seconds_per_image"] for r in records]))
    return summary, records
