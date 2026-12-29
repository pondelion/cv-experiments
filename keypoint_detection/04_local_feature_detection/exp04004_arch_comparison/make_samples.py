"""Prediction samples of one run: the same fixed pairs for every method.

Each pair becomes one JPEG with three rows:
  1. detection: keypoints of both images. Homography pairs: green = re-detected
     in the other image (its true position there is within 3 px of a keypoint),
     red = not re-detected, gray = its true position falls outside the other
     image. MegaDepth has no per-point truth, so keypoints are yellow.
  2. matching: mutual nearest neighbour matches (the evaluation's matcher);
     only a spread-out subset (one per cell of an 8 x 6 grid on image 0) is
     drawn, as thick lines with circles at both ends. Green = correct (homography: symmetric transfer error < 3 px; MegaDepth:
     symmetric epipolar distance < 5e-4 in normalized coordinates), red = wrong.
  3. estimation (homography pairs only): left = image 1 with the border of
     image 0 mapped by the true (green) and the RANSAC (red) homography;
     right = image 0 warped by the RANSAC homography blended over image 1
     (doubled edges = misalignment). MegaDepth shows the pose error in the header.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/04_local_feature_detection/exp04004_arch_comparison/make_samples.py \
        --run o1_harris_descriptor_cnxtt_cocohomo2k_ep100 [--out folder] [--device cpu]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from local_features.benchmarks import CocoHomographyVal, HPatches, MegaDepth1500  # noqa: E402
from local_features.engine import BUDGET  # noqa: E402
from local_features.metrics import (  # noqa: E402
    apply_homography,
    corner_error,
    epipolar_error,
    essential_ransac,
    homography_ransac,
    mutual_nearest_neighbours,
    pose_error,
    symmetric_transfer_error,
)
from local_features.models import build_model  # noqa: E402

REPOSITORY = HERE.parents[2]
# Fixed pairs (same for all methods), 6 per run to keep the repository small.
# COCO val: a small (10-20 deg) and a large (>=30 deg) rotation; HPatches: 1 viewpoint
# + 1 illumination; MegaDepth-1500: the first pair of scene 0015 and of scene 0022.
COCO_PAIRS = {"rot10-20": 0, "rot30plus": 1}
HPATCHES_PAIRS = ("v_graffiti/4", "i_dome/6")
MEGADEPTH_PAIRS = (0, 1)
GREEN, RED, GRAY, YELLOW = (0, 200, 0), (0, 0, 230), (150, 150, 150), (0, 220, 255)
MAX_WIDTH = 800  # JPEG width cap
JPEG_QUALITY = 70


def to_bgr(image: torch.Tensor) -> np.ndarray:
    """(3, H, W) RGB in [0, 1] -> (H, W, 3) BGR uint8."""
    return cv2.cvtColor((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Concatenate horizontally, padding the shorter image at the bottom."""
    h = max(left.shape[0], right.shape[0])
    pad = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in (left, right)]
    return np.concatenate(pad, 1)


def redetected(points: np.ndarray, others: np.ndarray, homography: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Per keypoint: 1 re-detected, 0 not, -1 true position outside the other image (size = (W, H))."""
    if len(points) == 0:
        return np.zeros(0, int)
    projected = apply_homography(points, homography)
    outside = (projected[:, 0] < 0) | (projected[:, 1] < 0) | (projected[:, 0] >= size[0]) | (projected[:, 1] >= size[1])
    if len(others) == 0:
        return np.where(outside, -1, 0)
    # (N, 2) vs (M, 2) -> (N, M) distances; nearest keypoint of the other image
    nearest = np.sqrt(((projected[:, None] - others[None]) ** 2).sum(-1)).min(1)
    return np.where(outside, -1, (nearest < 3).astype(int))


def draw_points(image: np.ndarray, points: np.ndarray, states: np.ndarray | None) -> np.ndarray:
    """Keypoints as small circles colored by state (None = yellow)."""
    canvas = image.copy()
    for i, (x, y) in enumerate(points):
        color = YELLOW if states is None else {1: GREEN, 0: RED, -1: GRAY}[int(states[i])]
        cv2.circle(canvas, (int(round(x)), int(round(y))), 2, color, -1, cv2.LINE_AA)
    return canvas


def spread_subset(points: np.ndarray, size: tuple[int, int], grid: tuple[int, int] = (8, 6)) -> np.ndarray:
    """Indices of at most one point per grid cell (random within the cell, seed 0), spread over image 0.

    Picking inside each cell at random keeps the correct / wrong ratio of the
    shown lines close to that of all matches.
    """
    if len(points) == 0:
        return np.zeros(0, int)
    cols = np.clip((points[:, 0] / size[0] * grid[0]).astype(int), 0, grid[0] - 1)
    rows = np.clip((points[:, 1] / size[1] * grid[1]).astype(int), 0, grid[1] - 1)
    cell = rows * grid[0] + cols
    order = np.random.default_rng(0).permutation(len(points))
    _, first = np.unique(cell[order], return_index=True)  # first shuffled point of each occupied cell
    return np.sort(order[first])


def draw_lines(image0: np.ndarray, image1: np.ndarray, pts0: np.ndarray, pts1: np.ndarray,
               correct: np.ndarray) -> tuple[np.ndarray, int]:
    """A spread-out subset of the matches as thick lines (green correct, red wrong).

    Returns:
        The image and the number of lines drawn.
    """
    canvas = side_by_side(image0, image1)
    offset = image0.shape[1]
    shown = spread_subset(pts0, (image0.shape[1], image0.shape[0]))
    for i in shown:
        (x0, y0), (x1, y1) = pts0[i].astype(int), pts1[i].astype(int)
        color = GREEN if correct[i] else RED
        cv2.line(canvas, (x0, y0), (x1 + offset, y1), color, 2, cv2.LINE_AA)
        for x, y in ((x0, y0), (x1 + offset, y1)):
            cv2.circle(canvas, (x, y), 5, color, 2, cv2.LINE_AA)
    return canvas, len(shown)


def draw_estimate(image0: np.ndarray, image1: np.ndarray, truth: np.ndarray, estimate: np.ndarray | None) -> np.ndarray:
    """Row 3 of a homography pair: borders on image 1 | warp blended over image 1."""
    h0, w0 = image0.shape[:2]
    corners = np.array([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1]], np.float64)
    left = image1.copy()
    for h, color in ((truth, GREEN), (estimate, RED)):
        if h is not None:
            cv2.polylines(left, [apply_homography(corners, h).astype(np.int32)], True, color, 2, cv2.LINE_AA)
    if estimate is None:
        right = (image1 * 0.3).astype(np.uint8)
        cv2.putText(right, "RANSAC failed", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 2, cv2.LINE_AA)
    else:
        warped = cv2.warpPerspective(image0, estimate, (image1.shape[1], image1.shape[0]))
        right = cv2.addWeighted(image1, 0.5, warped, 0.5, 0)
    return side_by_side(left, right)


def header(width: int, lines: list[str]) -> np.ndarray:
    """White bar with text lines."""
    bar = np.full((28 * len(lines) + 8, width, 3), 255, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(bar, text, (8, 26 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return bar


def stack(rows: list[np.ndarray]) -> np.ndarray:
    """Stack rows vertically (padding to the widest) and cap the width."""
    width = max(r.shape[1] for r in rows)
    canvas = np.concatenate([cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT,
                                                value=(255, 255, 255)) for r in rows])
    if width > MAX_WIDTH:
        canvas = cv2.resize(canvas, None, fx=MAX_WIDTH / width, fy=MAX_WIDTH / width, interpolation=cv2.INTER_AREA)
    return canvas


def extract(model, image: torch.Tensor, budget: int, device: torch.device) -> dict:
    """Features of one image as numpy / torch on the CPU."""
    with torch.no_grad():
        out = model.extract(image[None].to(device), budget)
    return {k: v.detach().float().cpu() for k, v in out.items()}


def homography_sample(model, pair, budget: int, device: torch.device, label: str, run: str) -> tuple[np.ndarray, dict]:
    """Three-row image and numbers of a homography pair."""
    f0, f1 = extract(model, pair.image0, budget, device), extract(model, pair.image1, budget, device)
    kp0, kp1 = f0["keypoints"].double().numpy(), f1["keypoints"].double().numpy()
    image0, image1 = to_bgr(pair.image0), to_bgr(pair.image1)
    size0, size1 = (image0.shape[1], image0.shape[0]), (image1.shape[1], image1.shape[0])
    state0 = redetected(kp0, kp1, pair.homography, size1)
    state1 = redetected(kp1, kp0, np.linalg.inv(pair.homography), size0)
    matches = mutual_nearest_neighbours(f0["descriptors"], f1["descriptors"])
    valid = (matches > -1).numpy()
    pts0, pts1 = kp0[valid], kp1[matches[valid].numpy()]
    correct = symmetric_transfer_error(pts0, pts1, pair.homography) < 3 if len(pts0) else np.zeros(0, bool)
    cv2.setRNGSeed(0)
    estimate = homography_ransac(pts0, pts1, 0.5)  # same threshold as the evaluation
    error = corner_error(estimate, pair.homography, size0) if estimate is not None else float("inf")
    visible = state0 >= 0
    info = {"pair": pair.name, "label": label, "num_keypoints": [len(kp0), len(kp1)],
            "redetected_ratio": round(float((state0[visible] == 1).mean()), 3) if visible.any() else None,
            "num_matches": int(len(pts0)), "match_precision": round(float(correct.mean()), 3) if len(pts0) else None,
            "corner_error_px": None if not np.isfinite(error) else round(float(error), 2)}
    lines, shown = draw_lines(image0, image1, pts0, pts1, correct)
    text = [f"{run} | {label} {pair.name}",
            f"keypoints {len(kp0)}/{len(kp1)}  re-detected (3px) {info['redetected_ratio']}  "
            f"matches {len(pts0)}  correct {int(correct.sum())} ({info['match_precision']})  "
            f"RANSAC corner error {info['corner_error_px']} px",
            f"row 2: {shown} of {len(pts0)} matches (one per cell of an 8x6 grid on image 0)"]
    rows = [draw_points(image0, kp0, state0), draw_points(image1, kp1, state1)]
    canvas = stack([header(size0[0] + size1[0], text), side_by_side(*rows), lines,
                    draw_estimate(image0, image1, pair.homography, estimate)])
    return canvas, info


def pose_sample(model, pair, budget: int, device: torch.device, label: str, run: str) -> tuple[np.ndarray, dict]:
    """Two-row image and numbers of a MegaDepth pair."""
    f0, f1 = extract(model, pair.image0, budget, device), extract(model, pair.image1, budget, device)
    kp0, kp1 = f0["keypoints"].double().numpy(), f1["keypoints"].double().numpy()
    image0, image1 = to_bgr(pair.image0), to_bgr(pair.image1)
    matches = mutual_nearest_neighbours(f0["descriptors"], f1["descriptors"])
    valid = (matches > -1).numpy()
    pts0, pts1 = kp0[valid], kp1[matches[valid].numpy()]
    errors = epipolar_error(pts0, pts1, pair.intrinsics0, pair.intrinsics1, pair.rotation, pair.translation)
    correct = errors < 5e-4 if len(pts0) else np.zeros(0, bool)
    cv2.setRNGSeed(0)
    estimate = essential_ransac(pts0, pts1, pair.intrinsics0, pair.intrinsics1, 0.5)
    error = pose_error(*estimate, pair.rotation, pair.translation) if estimate is not None else float("inf")
    info = {"pair": pair.name, "label": label, "num_keypoints": [len(kp0), len(kp1)], "num_matches": int(len(pts0)),
            "match_precision": round(float(correct.mean()), 3) if len(pts0) else None,
            "pose_error_deg": None if not np.isfinite(error) else round(float(error), 2)}
    lines, shown = draw_lines(image0, image1, pts0, pts1, correct)
    text = [f"{run} | {label} {pair.name}",
            f"keypoints {len(kp0)}/{len(kp1)}  matches {len(pts0)}  correct (epipolar < 5e-4) {int(correct.sum())} "
            f"({info['match_precision']})  pose error {info['pose_error_deg']} deg",
            f"row 2: {shown} of {len(pts0)} matches (one per cell of an 8x6 grid on image 0)"]
    canvas = stack([header(image0.shape[1] + image1.shape[1], text),
                    side_by_side(draw_points(image0, kp0, None), draw_points(image1, kp1, None)), lines])
    return canvas, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run folder name under runs/")
    parser.add_argument("--out", default=None, help="default: results/samples/<run>/")
    # Same device as the test: CPU and GPU features differ slightly, which can flip RANSAC on hard pairs.
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run = HERE / "runs" / args.run
    config = json.loads((run / "config.json").read_text())
    device = torch.device(args.device)
    model = build_model(config).to(device).eval()
    if (run / "best.pt").exists():
        model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["model"])
    out = Path(args.out) if args.out else HERE / "results" / "samples" / args.run
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):  # older samples of this run (other pairs, the engine's val_XX images)
        old.unlink()
    root, sets = REPOSITORY / "datasets", config["datasets"]
    jobs = []
    coco = CocoHomographyVal(root / sets["val"], root)
    jobs += [("coco_val", label, homography_sample, coco[i]) for label, i in COCO_PAIRS.items()]
    hpatches = HPatches(root / sets["hpatches"])
    names = [f"{s}/{k}" for s, k in hpatches.items]
    jobs += [("hpatches", "illumination" if n.startswith("i_") else "viewpoint", homography_sample,
              hpatches[names.index(n)]) for n in HPATCHES_PAIRS]
    megadepth = MegaDepth1500(root / sets["megadepth1500"])
    jobs += [("megadepth1500", megadepth[i].scene, pose_sample, megadepth[i]) for i in MEGADEPTH_PAIRS]
    index = []
    for n, (dataset, label, draw, pair) in enumerate(jobs):
        canvas, info = draw(model, pair, BUDGET[dataset], device, label, args.run)
        name = f"{dataset}_{n:02d}_{label}.jpg"
        cv2.imwrite(str(out / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        index.append({"file": name, "dataset": dataset, **info})
        print(name, info, flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")


if __name__ == "__main__":
    main()
