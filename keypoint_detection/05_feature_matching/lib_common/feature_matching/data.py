"""Training pairs: two random homography views of a COCO image + fixed SIFT features.

The views come from the 04xxx loader (same homography range and photometric
changes as the 04xxx training). For the sparse matchers the fixed features
(SIFT of the LightGlue package, OpenCV backend, as the exp05002 reference)
are computed here, in the data-loader workers, so that a batch already holds
the keypoints and descriptors of both views.

Every view gets exactly ``num_keypoints`` points so that views can be
batched: when SIFT finds fewer, the rest are random positions with zero
descriptors (glue-factory's ``force_num_keypoints`` padding).

Shapes: V = 2 views, N = keypoints per view, D = 128 (SIFT), H x W = view size.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .shared04 import CocoHomographyTrain


class SiftFeatures:
    """The fixed SIFT features of 05xxx (LightGlue package, OpenCV backend, RootSIFT).

    Args:
        max_keypoints: Keypoint budget.
    """

    def __init__(self, max_keypoints: int) -> None:
        import lightglue

        self.model = lightglue.SIFT(max_num_keypoints=max_keypoints, backend="opencv").eval()
        self.max_keypoints = max_keypoints

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> dict:
        """(3, H, W) in [0, 1] -> keypoints (N, 2) px, descriptors (N, 128), scales (N,), oris (N,), scores (N,)."""
        out = self.model({"image": image[None]})
        return {"keypoints": out["keypoints"][0], "descriptors": out["descriptors"][0],
                "scales": out["scales"][0], "oris": out["oris"][0], "keypoint_scores": out["keypoint_scores"][0]}

    def padded(self, image: torch.Tensor, generator: torch.Generator | None = None) -> dict:
        """Features with exactly ``max_keypoints`` points (random positions, zero descriptors for the rest)."""
        f = self(image)
        missing = self.max_keypoints - len(f["keypoints"])
        if missing > 0:
            height, width = image.shape[-2:]
            extra = torch.rand(missing, 2, generator=generator) * torch.tensor([width - 1, height - 1])
            f["keypoints"] = torch.cat([f["keypoints"], extra])
            f["descriptors"] = torch.cat([f["descriptors"], torch.zeros(missing, f["descriptors"].shape[1])])
            for key in ("scales", "oris", "keypoint_scores"):
                f[key] = torch.cat([f[key], torch.zeros(missing)])
        return f


class CocoHomographyPairs(torch.utils.data.Dataset):
    """Two homography views of each COCO training image, optionally with SIFT features.

    Args:
        set_path / datasets_root / view_size / photometric / limit: as the 04xxx ``CocoHomographyTrain``.
        num_keypoints: SIFT keypoints per view; None = images only (dense matchers).
    """

    def __init__(self, set_path: Path, datasets_root: Path, view_size: tuple[int, int] = (640, 480),
                 photometric: bool = True, limit: int | None = None, num_keypoints: int | None = 1024) -> None:
        self.views = CocoHomographyTrain(set_path, datasets_root, view_size=view_size, n_views=2,
                                         photometric=photometric, limit=limit)
        self.num_keypoints = num_keypoints
        self.sift = None  # built lazily in each worker (OpenCV objects are not picklable)

    def __len__(self) -> int:
        """Number of source images."""
        return len(self.views)

    def __getitem__(self, index: int) -> dict:
        """Views, homographies image -> view, and (sparse) the features of both views.

        Returns:
            images (2, 3, H, W), homographies (2, 3, 3) float64, name; with features also
            keypoints (2, N, 2), descriptors (2, N, 128), scales / oris / keypoint_scores (2, N).
        """
        item = self.views[index]
        if self.num_keypoints is None:
            return item
        if self.sift is None:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)  # one thread per worker (workers run in parallel)
            self.sift = SiftFeatures(self.num_keypoints)
        features = [self.sift.padded(view) for view in item["images"]]
        for key in features[0]:
            item[key] = torch.stack([f[key] for f in features])
        return item
