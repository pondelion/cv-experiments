"""Read point locations from ProbPose probability maps.

Two decoders are used by the probability heads (P6/P7):

- ``expected_oks_coordinates``: choose the location that maximizes the
  expected OKS. The probability map of each point is smoothed with a Gaussian
  whose width follows the point's OKS tolerance (the expected OKS of every
  candidate location), the arg-max is taken, and a 1D quadratic fit along x and
  y gives the sub-pixel position.
- ``calibration_coordinates``: UDP-style DARK decoding (smoothed log map,
  Newton step with a regularized Hessian), used for the calibration head.

Coordinates follow the UDP convention: map pixel i maps to i / (W - 1) of the
input width.
Shapes: B = batch, K = points, H/W = map height/width.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy.ndimage import convolve

from .msra import gaussian_blur, get_heatmap_maximum


@lru_cache(maxsize=32)
def oks_kernels(sigmas: tuple[float, ...], height: int, width: int) -> tuple[np.ndarray, ...]:
    """Build one normalized Gaussian smoothing kernel per point.

    The variance is (2 sigma)^2 * 2 * s, where s = sqrt(H W) / 1.25 is the object
    scale implied by the map size, clipped to [0.55, 3]. The kernel covers
    +-ceil(3 * variance) pixels.

    Args:
        sigmas: OKS tolerance of each point.
        height: Map height H.
        width: Map width W.

    Returns:
        One (1, n, n) kernel per point, summing to one.
    """
    scale = np.sqrt(height / 1.25 * width / 1.25)
    kernels = []
    for sigma in sigmas:
        variance = float(np.clip((2 * sigma) ** 2 * 2 * scale, 0.55, 3.0))
        half = int(np.ceil(3 * variance))
        offsets = np.arange(-half, half + 1)
        squared = offsets[None, :] ** 2 + offsets[:, None] ** 2  # (n, n)
        kernel = np.exp(-squared / (2 * variance))
        kernels.append(kernel[None] / kernel.sum())
    return tuple(kernels)


def refine_peaks(heatmaps: np.ndarray, locations: np.ndarray) -> np.ndarray:
    """Move interior peaks to the vertex of a 1D parabola along x and along y.

    For the three values (left, center, right) the vertex offset is
    -(right - left) / 2 / (right + left - 2 center); a zero curvature is
    replaced by 1e-6. Peaks on the map border are returned unchanged.

    Args:
        heatmaps: (K, H, W) responses.
        locations: (K, 2) integer-valued x/y peaks.

    Returns:
        (K, 2) refined x/y.
    """
    _, height, width = heatmaps.shape
    x, y = locations.astype(np.int32).T
    inner = (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
    point, x, y = np.flatnonzero(inner), x[inner], y[inner]
    refined = locations.copy()
    middle = heatmaps[point, y, x]
    for axis, (step_x, step_y) in enumerate(((1, 0), (0, 1))):
        after = heatmaps[point, y + step_y, x + step_x]
        before = heatmaps[point, y - step_y, x - step_x]
        curvature = after + before - 2 * middle
        curvature = np.where(curvature != 0, curvature, 1e-6)
        refined[point, axis] -= (after - before) / 2 / curvature
    return refined


@torch.no_grad()
def expected_oks_coordinates(
    maps: torch.Tensor, sigmas: tuple[float, ...], input_size: tuple[int, int]
) -> torch.Tensor:
    """Decode the expected-OKS maximum of each probability map.

    Args:
        maps: (B, K, H, W) probability maps.
        sigmas: OKS tolerance of each of the K points.
        input_size: Model input (height, width).

    Returns:
        (B, K, 2) float32 x/y normalized to the input, pixel-center based.
    """
    probabilities = maps.detach().float().cpu().numpy()
    _, _, height, width = probabilities.shape
    kernels = oks_kernels(sigmas, height, width)
    decoded = []
    for image in probabilities:
        # Expected OKS of every candidate location, (K, H, W); boundary handling
        # mirrors the map (scipy "reflect").
        expected = np.stack(
            [convolve(channel[None], kernel, mode="reflect")[0] for channel, kernel in zip(image, kernels)]
        )
        row, column = np.unravel_index(expected.reshape(len(expected), -1).argmax(axis=1), (height, width))
        peaks = np.stack([column, row], axis=1).astype(np.float32)
        decoded.append(refine_peaks(expected, peaks))
    coordinates = torch.from_numpy(np.stack(decoded)).to(maps.device)
    coordinates = coordinates / coordinates.new_tensor([width - 1, height - 1])
    return coordinates + coordinates.new_tensor([0.5 / input_size[1], 0.5 / input_size[0]])


def refine_keypoints_dark_udp(keypoints: np.ndarray, heatmaps: np.ndarray, blur_kernel_size: int) -> np.ndarray:
    """Apply one regularized Newton step on the smoothed log map (UDP DARK).

    The maps are smoothed, clipped to [1e-3, 50] and log-transformed, then
    padded by one pixel (edge values). With central differences at each peak
    the step is -pinv(Hs + eps I) g, where the mixed derivative uses the
    one-sided form of the reference decoder. Modifies both inputs in place.

    Args:
        keypoints: (N, K, 2) integer-valued x/y peaks.
        heatmaps: (K, H, W) responses.
        blur_kernel_size: Gaussian window size before the logarithm.

    Returns:
        The updated ``keypoints``.
    """
    num_points = heatmaps.shape[0]
    gaussian_blur(heatmaps, blur_kernel_size)
    np.log(np.clip(heatmaps, 1e-3, 50.0, out=heatmaps), out=heatmaps)
    padded = np.pad(heatmaps, ((0, 0), (1, 1), (1, 1)), mode="edge")  # (K, H+2, W+2)
    channel = np.arange(num_points)
    for points in keypoints:
        # Peak position in the padded map; same rounding as the reference
        # (offsets are added to the float coordinate before truncation).
        x = (points[:, 0] + 1).astype(int)
        y = (points[:, 1] + 1).astype(int)

        def at(dx: int, dy: int) -> np.ndarray:
            return padded[channel, y + dy, x + dx]

        center = at(0, 0)
        gradient = np.stack([0.5 * (at(1, 0) - at(-1, 0)), 0.5 * (at(0, 1) - at(0, -1))], axis=1)  # (K, 2)
        dxx = at(1, 0) - 2 * center + at(-1, 0)
        dyy = at(0, 1) - 2 * center + at(0, -1)
        dxy = 0.5 * (at(1, 1) - at(1, 0) - at(0, 1) + 2 * center - at(-1, 0) - at(0, -1) + at(-1, -1))
        hessian = np.stack([np.stack([dxx, dxy], -1), np.stack([dxy, dyy], -1)], -2)  # (K, 2, 2)
        step = np.linalg.pinv(hessian + np.finfo(np.float32).eps * np.eye(2)) @ gradient[..., None]
        points -= step[..., 0]
    return keypoints


@torch.no_grad()
def calibration_coordinates(maps: torch.Tensor, input_size: tuple[int, int]) -> torch.Tensor:
    """Decode calibration-head maps with UDP DARK.

    Maps with no positive value are replaced by a constant map so that the
    decoder still returns a location.

    Args:
        maps: (B, K, H, W) responses.
        input_size: Model input (height, width).

    Returns:
        (B, K, 2) float32 x/y in input pixels (UDP convention).
    """
    responses = maps.detach().float().cpu().numpy()
    height, width = maps.shape[-2:]
    decoded = []
    for image in responses:
        image = image.copy()
        image[image.max(axis=(-2, -1)) <= 0] = 1
        peaks, _ = get_heatmap_maximum(image)
        refined = refine_keypoints_dark_udp(peaks[None].copy(), image.copy(), 11)[0]
        decoded.append(refined / [width - 1, height - 1] * [input_size[1], input_size[0]])
    return maps.new_tensor(np.stack(decoded), dtype=torch.float32)
