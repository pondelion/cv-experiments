"""Evaluation pairs of the 04xxx benchmarks (HPatches, MegaDepth-1500).

The images are loaded and resized exactly as glue-factory does
(``ImagePreprocessor``: kornia resize, bilinear, antialias), so that numbers
are comparable with the LightGlue / glue-factory tables:

- HPatches: short side 480; the 8 large scenes ignored by earlier papers
  are left out (108 sequences x 5 pairs = 540 pairs). The ground truth is
  the homography from image 1 to image k, rescaled to the resized images.
- MegaDepth-1500: long side 1600; ground truth = camera intrinsics (scaled
  with the image) and the relative pose between the two views.

Coordinates: keypoints are given in pixels of the resized image, with the
same convention as the official extractors in glue-factory (the center of
the top-left pixel is (0, 0)); the cameras use COLMAP's convention (center
of the top-left pixel at (0.5, 0.5)). This half-pixel difference is the
common practice of these benchmarks and affects every method alike.
Shapes: H, W image size; 3 channels RGB in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

#: Large HPatches scenes left out by D2-Net and later papers (and glue-factory).
HPATCHES_IGNORED = (
    "i_contruction", "i_crownnight", "i_dc", "i_pencils", "i_whitebuilding",
    "v_artisans", "v_astronautis", "v_talent",
)


def load_image(path: Path) -> torch.Tensor:
    """Read an image as RGB float.

    Args:
        path: Image file.

    Returns:
        (3, H, W) tensor in [0, 1].
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0  # (H, W, 3) -> (3, H, W)


def resize_side(image: torch.Tensor, size: int, side: str) -> tuple[torch.Tensor, np.ndarray]:
    """Resize so that the short or long side equals ``size`` (kornia, antialias).

    Args:
        image: (3, H, W) image.
        size: Target length of the chosen side.
        side: "short" or "long".

    Returns:
        Resized (3, H', W') image and the scale (W'/W, H'/H).
    """
    import kornia

    h, w = image.shape[-2:]
    resized = kornia.geometry.transform.resize(image, size, side=side, antialias=True, interpolation="bilinear")
    return resized, np.array([resized.shape[-1] / w, resized.shape[-2] / h])


@dataclass
class HomographyPair:
    """Two images related by a known homography."""

    name: str
    image0: torch.Tensor  # (3, H0, W0)
    image1: torch.Tensor  # (3, H1, W1)
    homography: np.ndarray  # (3, 3) image0 pixels -> image1 pixels
    illumination: bool  # True for the illumination-change sequences


@dataclass
class PosedPair:
    """Two images with intrinsics and their relative pose."""

    name: str
    scene: str
    image0: torch.Tensor
    image1: torch.Tensor
    intrinsics0: np.ndarray  # (3, 3) of the resized image0
    intrinsics1: np.ndarray
    rotation: np.ndarray  # (3, 3) camera0 -> camera1
    translation: np.ndarray  # (3,)


class HPatches:
    """The 540 pairs of HPatches sequences (reference image 1 vs. 2..6)."""

    def __init__(self, root: Path, resize: int = 480) -> None:
        """List the pairs.

        Args:
            root: ``hpatches-sequences-release`` folder.
            resize: Short side after resizing.
        """
        self.root = Path(root)
        self.resize = resize
        sequences = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.items = [(s, k) for s in sequences if s not in HPATCHES_IGNORED for k in range(2, 7)]

    def __len__(self) -> int:
        """Number of pairs."""
        return len(self.items)

    def __getitem__(self, index: int) -> HomographyPair:
        """Load one pair, homography rescaled to the resized images.

        Args:
            index: Pair index.

        Returns:
            The pair.
        """
        sequence, k = self.items[index]
        image0, scale0 = resize_side(load_image(self.root / sequence / "1.ppm"), self.resize, "short")
        image1, scale1 = resize_side(load_image(self.root / sequence / f"{k}.ppm"), self.resize, "short")
        h = np.loadtxt(self.root / sequence / f"H_1_{k}")
        # Resized pixels: x' = S x, so H' = S1 H S0^-1.
        h = np.diag([*scale1, 1.0]) @ h @ np.linalg.inv(np.diag([*scale0, 1.0]))
        return HomographyPair(f"{sequence}/{k}", image0, image1, h, sequence.startswith("i_"))


class CocoHomographyVal:
    """Fixed synthetic val pairs: two warped 640 x 480 views of a COCO image.

    The views are made with ``cv2.warpPerspective`` (bilinear) from the
    homographies stored by exp04001, as glue-factory makes its pairs.
    """

    def __init__(self, set_path: Path, datasets_root: Path, limit: int | None = None) -> None:
        """Read the pair file.

        Args:
            set_path: ``coco_homography_val_500_v1.json``.
            datasets_root: Folder the image file names are relative to.
            limit: Use only the first N pairs.
        """
        import json

        self.pairs = json.loads(Path(set_path).read_text())["pairs"][:limit]
        self.root = Path(datasets_root)

    def __len__(self) -> int:
        """Number of pairs."""
        return len(self.pairs)

    def __getitem__(self, index: int) -> HomographyPair:
        """Warp both views.

        Args:
            index: Pair index.

        Returns:
            The pair with H_0to1.
        """
        pair = self.pairs[index]
        image = load_image(self.root / pair["file_name"]).permute(1, 2, 0).numpy()  # (H, W, 3)
        size = tuple(pair["view_size"])
        views = [torch.from_numpy(cv2.warpPerspective(image, np.array(pair[k]), size)).permute(2, 0, 1)
                 for k in ("H0", "H1")]
        return HomographyPair(pair["file_name"], views[0], views[1], np.array(pair["H_0to1"]), False)


def camera_matrix(fields: list[str], scale: np.ndarray) -> np.ndarray:
    """Intrinsics from a COLMAP camera (model, width, height, params) after resizing.

    Args:
        fields: Model name, width, height and parameters as strings.
        scale: (2,) image scale (x, y).

    Returns:
        (3, 3) matrix.
    """
    model, params = fields[0], np.array(fields[3:], dtype=np.float64)
    if model in ("PINHOLE", "OPENCV", "RADIAL"):
        fx, fy, cx, cy = params[:4]
    elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        fx = fy = params[0]
        cx, cy = params[1:3]
    else:
        raise NotImplementedError(model)
    return np.array([[fx * scale[0], 0, cx * scale[0]], [0, fy * scale[1], cy * scale[1]], [0, 0, 1]])


class MegaDepth1500:
    """The 1500 MegaDepth test pairs of LoFTR (scenes 0015 and 0022)."""

    def __init__(self, root: Path, resize: int = 1600) -> None:
        """Read views (pose + camera) and pairs.

        Args:
            root: ``megadepth1500`` folder with images/, views.txt, pairs.txt.
            resize: Long side after resizing.
        """
        self.root = Path(root)
        self.resize = resize
        self.views = {}
        for line in (self.root / "views.txt").read_text().splitlines():
            name, *fields = line.rstrip().split(" ")
            self.views[name] = fields
        self.pairs = [p.split(" ") for p in (self.root / "pairs.txt").read_text().rstrip("\n").split("\n")]

    def __len__(self) -> int:
        """Number of pairs."""
        return len(self.pairs)

    def _view(self, name: str) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
        """Image, intrinsics and world-to-camera pose of one view."""
        fields = self.views[name]
        rotation = np.array(fields[:9], dtype=np.float64).reshape(3, 3)
        translation = np.array(fields[9:12], dtype=np.float64)
        image, scale = resize_side(load_image(self.root / "images" / name), self.resize, "long")
        return image, camera_matrix(fields[12:], scale), rotation, translation

    def __getitem__(self, index: int) -> PosedPair:
        """Load one pair.

        Args:
            index: Pair index.

        Returns:
            The pair with the relative pose T_1 T_0^-1.
        """
        name0, name1 = self.pairs[index][:2]
        image0, k0, r0, t0 = self._view(name0)
        image1, k1, r1, t1 = self._view(name1)
        rotation = r1 @ r0.T
        translation = t1 - rotation @ t0
        scene = name0.split("/")[0]
        return PosedPair(f"{name0}-{name1}", scene, image0, image1, k0, k1, rotation, translation)
