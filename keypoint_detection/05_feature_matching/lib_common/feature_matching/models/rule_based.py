"""Rule-based matchers on the fixed SIFT features (no training).

* R1 ``mnn``: mutual nearest neighbours of the descriptors (the 04xxx matcher).
* R2 ``ratio``: R1 + Lowe's ratio test (nearest / second nearest distance < 0.8,
  in both directions).
* R3 ``gms``: Grid-based Motion Statistics (Bian et al., CVPR 2017), own port of
  OpenCV's ``xfeatures2d::matchGMS`` (no rotation / scale search, threshold
  factor 6) on the nearest-neighbour matches image 0 -> image 1, as the usual
  OpenCV use (brute-force matches -> GMS).
* R4 ``adalam``: AdaLAM (Cavalli et al., ECCV 2020) from kornia, with the SIFT
  scales and orientations as local affine frames.

All distances are exact (``donot_use_mm_for_euclid_dist``).

Shapes: M / N = keypoints of image 0 / 1, D = descriptor size, K = matches.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..shared04 import mutual_nearest_neighbours
from .base import MatchingModel, points_of_matches


def descriptor_distances(descriptors0: torch.Tensor, descriptors1: torch.Tensor) -> torch.Tensor:
    """(M, D), (N, D) -> (M, N) exact L2 distances of the L2-normalised descriptors."""
    return torch.cdist(F.normalize(descriptors0.float(), dim=-1), F.normalize(descriptors1.float(), dim=-1),
                       compute_mode="donot_use_mm_for_euclid_dist")


class RuleBasedMatcher(MatchingModel):
    """R1〜R4 (see the module docstring).

    Args:
        method: mnn / ratio / gms / adalam.
        ratio: Ratio-test threshold (R2).
        gms_threshold: GMS threshold factor (OpenCV default 6).
    """

    trainable = False

    def __init__(self, method: str, ratio: float = 0.8, gms_threshold: float = 6.0) -> None:
        super().__init__()
        assert method in ("mnn", "ratio", "gms", "adalam"), method
        self.method, self.ratio, self.gms_threshold = method, ratio, gms_threshold

    def match(self, features0, features1, image0, image1):
        d0, d1 = features0["descriptors"], features1["descriptors"]
        if self.method == "mnn":
            matches0 = mutual_nearest_neighbours(F.normalize(d0.float().cpu(), dim=-1),
                                                 F.normalize(d1.float().cpu(), dim=-1))
            return points_of_matches(features0, features1, matches0.to(d0.device))
        if self.method == "ratio":
            return points_of_matches(features0, features1, ratio_test_matches(descriptor_distances(d0, d1), self.ratio))
        if self.method == "gms":
            distances = descriptor_distances(d0, d1)
            nearest = distances.argmin(-1).cpu().numpy()  # (M,) brute-force matches 0 -> 1
            size0, size1 = (image0.shape[-1], image0.shape[-2]), (image1.shape[-1], image1.shape[-2])
            keep = gms_inliers(features0["keypoints"].cpu().numpy(), features1["keypoints"].cpu().numpy(),
                               np.stack([np.arange(len(nearest)), nearest], 1), size0, size1, self.gms_threshold)
            index0 = torch.from_numpy(np.flatnonzero(keep)).to(d0.device)
            return features0["keypoints"][index0], features1["keypoints"][torch.from_numpy(nearest[keep]).to(d0.device)]
        return self.adalam(features0, features1, image0, image1)

    @staticmethod
    def adalam(features0, features1, image0, image1):
        """AdaLAM (kornia defaults) with local affine frames from the SIFT keypoints."""
        from kornia.feature import laf_from_center_scale_ori, match_adalam

        lafs = []
        for f in (features0, features1):
            # OpenCV keypoint size as the frame scale and the angle in degrees (AdaLAM's own SIFT input);
            # AdaLAM only reads scale ratios and orientation differences.
            lafs.append(laf_from_center_scale_ori(f["keypoints"][None].float(), f["scales"].float()[None, :, None, None],
                                                  torch.rad2deg(f["oris"].float())[None, :, None]))
        _, pairs = match_adalam(F.normalize(features0["descriptors"].float(), dim=-1),
                                F.normalize(features1["descriptors"].float(), dim=-1), lafs[0], lafs[1],
                                hw1=image0.shape[-2:], hw2=image1.shape[-2:])
        return features0["keypoints"][pairs[:, 0]], features1["keypoints"][pairs[:, 1]]


def ratio_test_matches(distances: torch.Tensor, ratio: float) -> torch.Tensor:
    """Mutual nearest neighbours that pass the ratio test in both directions.

    Args:
        distances: (M, N) descriptor distances.

    Returns:
        matches0 (M,) long, -1 = unmatched.
    """
    best0, second0 = distances.topk(2, dim=1, largest=False).values.unbind(1)  # (M,)
    best1, second1 = distances.topk(2, dim=0, largest=False).values.unbind(0)  # (N,)
    nearest0, nearest1 = distances.argmin(1), distances.argmin(0)
    index0 = torch.arange(len(nearest0), device=distances.device)
    mutual = nearest1[nearest0] == index0
    passes = (best0 < ratio * second0) & (best1[nearest0] < ratio * second1[nearest0])
    return torch.where(mutual & passes, nearest0, torch.full_like(nearest0, -1))


def grid_neighbours(index: int, width: int, height: int) -> list[int]:
    """The 3 x 3 cells around a cell of a width x height grid, row-major (-1 outside), as OpenCV's getNB9."""
    x, y = index % width, index // width
    out = [-1] * 9
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xx, yy = x + dx, y + dy
            if 0 <= xx < width and 0 <= yy < height:
                out[dx + 4 + dy * 3] = xx + yy * width
    return out


def gms_inliers(keypoints0: np.ndarray, keypoints1: np.ndarray, matches: np.ndarray, size0: tuple[int, int],
                size1: tuple[int, int], threshold_factor: float = 6.0, grid: int = 20) -> np.ndarray:
    """GMS inlier mask of putative matches (OpenCV ``matchGMS`` without rotation / scale search).

    Each image is divided into a grid x grid grid of cells. For each cell of image 0
    the cell of image 1 that receives most of its matches is its candidate; the
    pair of cells is accepted when the matches between their 3 x 3 neighbourhoods
    exceed ``threshold_factor * sqrt(mean points per neighbouring cell)``. This is
    repeated for the grid and for three copies shifted by half a cell (x, y, both)
    in image 0; a match is an inlier if any of the four accepts its cell pair.

    Args:
        keypoints0 / keypoints1: (M, 2), (N, 2) pixels.
        matches: (K, 2) indices (image 0, image 1).
        size0 / size1: (W, H) of each image.

    Returns:
        (K,) bool.
    """
    # OpenCV normalises the points by the image size in float32
    p0 = (keypoints0[matches[:, 0]] / np.float32(size0)).astype(np.float32)
    p1 = (keypoints1[matches[:, 1]] / np.float32(size1)).astype(np.float32)
    cells = grid * grid
    neighbours = [grid_neighbours(i, grid, grid) for i in range(cells)]

    def left_cell(point: np.ndarray, kind: int) -> int:
        # float32 product, then + 0.5 in double (C++ float * int + 0.5)
        x = math.floor(float(np.float32(point[0] * np.float32(grid))) + (0.5 if kind in (2, 4) else 0.0))
        y = math.floor(float(np.float32(point[1] * np.float32(grid))) + (0.5 if kind in (3, 4) else 0.0))
        if x >= grid or y >= grid:
            return -1
        return x + y * grid

    right = [math.floor(np.float32(p[0] * np.float32(grid))) + math.floor(np.float32(p[1] * np.float32(grid))) * grid
             for p in p1]
    inlier = np.zeros(len(matches), bool)
    for kind in (1, 2, 3, 4):
        left = [left_cell(p, kind) for p in p0]
        motion = np.zeros((cells, cells), np.int64)  # matches from each cell of image 0 to each cell of image 1
        points_per_cell = np.zeros(cells, np.int64)
        for l, r in zip(left, right):
            if l < 0 or r < 0:
                continue
            motion[l, r] += 1
            points_per_cell[l] += 1
        cell_pair = np.full(cells, -1)
        for i in range(cells):
            if motion[i].sum() == 0:
                continue
            best = int(np.argmax(motion[i]))  # first maximum, as OpenCV's strict ">" scan
            cell_pair[i] = best
            score, total, count = 0, 0.0, 0
            for ll, rr in zip(neighbours[i], neighbours[best]):  # identity rotation pattern
                if ll == -1 or rr == -1:
                    continue
                score += motion[ll, rr]
                total += points_per_cell[ll]
                count += 1
            if score < threshold_factor * math.sqrt(total / count):
                cell_pair[i] = -2
        for k, (l, r) in enumerate(zip(left, right)):
            if l >= 0 and cell_pair[l] == r:
                inlier[k] = True
    return inlier
