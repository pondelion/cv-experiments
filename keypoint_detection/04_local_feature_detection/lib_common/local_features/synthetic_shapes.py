"""Synthetic Shapes: rendered grey images with known corner points (MagicPoint pre-training).

Own implementation of the data of SuperPoint (DeTone et al., CVPR-W 2018),
following the TensorFlow re-implementation (rpautrat/SuperPoint, MIT):
    * 9 primitives drawn on a blurred random background at 960 x 1280:
      lines, polygon, multiple polygons, ellipses (no points), star,
      checkerboard, stripes, cube, Gaussian noise (no points);
    * Gaussian blur (21 px) and resize to 120 x 160; points scaled by 1/8;
    * 10,000 training images per primitive, ellipses / stripes / noise
      truncated to 30 / 20 / 10 % (official ``truncate``);
    * training-time augmentation: the 6 official photometric changes in
      random order, then a random homography with a valid-pixel mask.
Images are generated once into ``<cache>/<primitive>.npz``.

Coordinates: points are (x, y) pixels. Shapes: H x W = image size.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch

PRIMITIVES = ("draw_lines", "draw_polygon", "draw_multiple_polygons", "draw_ellipses", "draw_star",
              "draw_checkerboard", "draw_stripes", "draw_cube", "gaussian_noise")
TRUNCATE = {"draw_ellipses": 0.3, "draw_stripes": 0.2, "gaussian_noise": 0.1}
GENERATION_SIZE = (960, 1280)  # (H, W)
IMAGE_SIZE = (120, 160)        # (H, W) after resizing
BLUR_SIZE = 21


# ---------------------------------------------------------------- drawing helpers

def random_color(rng: np.random.RandomState, background: int) -> int:
    """Grey level with at least 30 levels of contrast to the background."""
    color = int(rng.randint(256))
    return (color + 128) % 256 if abs(color - background) < 30 else color


def different_color(rng: np.random.RandomState, previous: np.ndarray, min_distance: int = 50, tries: int = 20) -> int:
    """Grey level at least ``min_distance`` away from the previous ones (gives up after ``tries``)."""
    color = int(rng.randint(256))
    for _ in range(tries):
        if not np.any(np.abs(previous - color) < min_distance):
            break
        color = int(rng.randint(256))
    return color


def background(rng: np.random.RandomState, size=GENERATION_SIZE, blobs: int = 100, min_radius: float = 0.02,
               max_radius: float = 0.031, min_kernel: int = 150, max_kernel: int = 500) -> np.ndarray:
    """Thresholded noise + random discs, box-blurred (official ``generate_background`` with the shapes config)."""
    image = rng.randint(0, 256, size=size).astype(np.uint8)
    image = np.where(image > rng.randint(256), 255, 0).astype(np.uint8)
    mean = int(image.mean())
    dim = max(size)
    centers = np.stack([rng.randint(0, size[1], blobs), rng.randint(0, size[0], blobs)], 1)
    for x, y in centers:
        radius = int(rng.randint(int(dim * min_radius), int(dim * max_radius)))
        cv2.circle(image, (int(x), int(y)), radius, random_color(rng, mean), -1)
    k = int(rng.randint(min_kernel, max_kernel))
    return cv2.blur(image, (k, k))


def textured_fill(rng: np.random.RandomState, size, mean: int, blobs: int = 3000, kernel=(50, 100)) -> np.ndarray:
    """Blurred texture of small discs used to fill polygons (official ``generate_custom_background``)."""
    image = np.full(size, random_color(rng, mean), np.uint8)
    centers = np.stack([rng.randint(0, size[1], blobs), rng.randint(0, size[0], blobs)], 1)
    for x, y in centers:
        cv2.circle(image, (int(x), int(y)), int(rng.randint(20)), random_color(rng, mean), -1)
    k = int(rng.randint(*kernel))
    return cv2.blur(image, (k, k))


def counter_clockwise(a, b, c) -> np.ndarray:
    return (c[..., 1] - a[..., 1]) * (b[..., 0] - a[..., 0]) > (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def segments_intersect(segments: np.ndarray, new: np.ndarray) -> bool:
    """True if any of ``new`` (M, 4) crosses any of ``segments`` (N, 4); rows are x1, y1, x2, y2."""
    if len(segments) == 0 or len(new) == 0:
        return False
    a, b = segments[:, None, :2], segments[:, None, 2:]
    c, d = new[None, :, :2], new[None, :, 2:]
    return bool(np.any((counter_clockwise(a, c, d) != counter_clockwise(b, c, d))
                       & (counter_clockwise(a, b, c) != counter_clockwise(a, b, d))))


def inside(points: np.ndarray, size) -> np.ndarray:
    h, w = size
    keep = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    return points[keep]


def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    cosine = np.dot(v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2))
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def random_polygon(rng: np.random.RandomState, size, max_sides: int = 8):
    """Corners on a random circle; drops repeated and very obtuse (>= 120 deg) corners.

    Returns:
        (center, radius, corners (K, 2) int); corners may have < 3 rows.
    """
    n = rng.randint(3, max_sides)
    min_dim = min(size)
    radius = max(rng.rand() * min_dim / 2, min_dim / 10)
    x, y = rng.randint(radius, size[1] - radius), rng.randint(radius, size[0] - radius)
    slices = np.linspace(0, 2 * math.pi, n + 1)
    angles = [slices[i] + rng.rand() * (slices[i + 1] - slices[i]) for i in range(n)]
    corners = np.array([[int(x + max(rng.rand(), 0.4) * radius * math.cos(a)),
                         int(y + max(rng.rand(), 0.4) * radius * math.sin(a))] for a in angles])
    lengths = np.array([np.linalg.norm(corners[i - 1] - corners[i]) for i in range(len(corners))])
    corners = corners[lengths > 0.01]
    k = len(corners)
    angles = np.array([angle_between(corners[(i - 1) % k] - corners[i], corners[(i + 1) % k] - corners[i])
                       for i in range(k)])
    return np.array([x, y]), radius, corners[angles < 2 * math.pi / 3]


def distorted_board(rng: np.random.RandomState, points: np.ndarray, size, params=(0.05, 0.15)) -> np.ndarray:
    """Random affine then perspective distortion of board points (checkerboard / stripes)."""
    alpha = max(size) * (params[0] + rng.rand() * params[1])
    center = np.float32(size) // 2
    half = min(size) // 3
    square = np.float32([center + half, [center[0] + half, center[1] - half], center - half,
                         [center[0] - half, center[1] + half]])
    affine = cv2.getAffineTransform(square[:3], (square + rng.uniform(-alpha, alpha, square.shape))[:3].astype(np.float32))
    perspective = cv2.getPerspectiveTransform(
        square, (square + rng.uniform(-alpha / 2, alpha / 2, square.shape)).astype(np.float32))
    moved = np.concatenate([points, np.ones((len(points), 1))], 1) @ affine.T        # (N, 2)
    projected = np.concatenate([moved, np.ones((len(moved), 1))], 1) @ perspective.T  # (N, 3)
    return (projected[:, :2] / projected[:, 2:]).astype(int)


# ---------------------------------------------------------------- primitives (draw in place, return points)

def draw_lines(img, rng, nb_lines: int = 10) -> np.ndarray:
    segments, points = np.empty((0, 4)), []
    mean, min_dim = int(img.mean()), min(img.shape)
    for _ in range(rng.randint(1, nb_lines)):
        x1, y1, x2, y2 = rng.randint(img.shape[1]), rng.randint(img.shape[0]), rng.randint(img.shape[1]), rng.randint(img.shape[0])
        if segments_intersect(segments, np.array([[x1, y1, x2, y2]])):
            continue
        segments = np.concatenate([segments, [[x1, y1, x2, y2]]])
        thickness = int(rng.randint(min_dim * 0.01, min_dim * 0.02))
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), random_color(rng, mean), thickness)
        points += [[x1, y1], [x2, y2]]
    return np.array(points).reshape(-1, 2)


def draw_polygon(img, rng, max_sides: int = 8) -> np.ndarray:
    while True:
        _, _, corners = random_polygon(rng, img.shape, max_sides)
        if len(corners) >= 3:
            break
    cv2.fillPoly(img, [corners.reshape(-1, 1, 2)], random_color(rng, int(img.mean())))
    return corners


def draw_multiple_polygons(img, rng, max_sides: int = 8, nb_polygons: int = 30) -> np.ndarray:
    segments, centers, radii, points = np.empty((0, 4)), [], [], []
    mean = int(img.mean())
    for _ in range(nb_polygons):
        center, radius, corners = random_polygon(rng, img.shape, max_sides)
        if len(corners) < 3:
            continue
        new = np.concatenate([corners, np.roll(corners, -1, 0)], 1)  # edges (x1, y1, x2, y2)
        # Reject polygons crossing earlier ones or whose circle contains / is inside an earlier circle.
        nested = any(np.linalg.norm(center - c) + min(radius, r) < max(radius, r) for c, r in zip(centers, radii))
        if segments_intersect(segments, new) or nested:
            continue
        centers.append(center)
        radii.append(radius)
        segments = np.concatenate([segments, new])
        mask = np.zeros(img.shape, np.uint8)
        cv2.fillPoly(mask, [corners.reshape(-1, 1, 2)], 255)
        fill = textured_fill(rng, img.shape, mean)
        img[mask > 0] = fill[mask > 0]
        points.append(corners)
    return np.concatenate(points) if points else np.empty((0, 2), int)


def draw_ellipses(img, rng, nb_ellipses: int = 20) -> np.ndarray:
    centers, radii = np.empty((0, 2)), np.empty((0,))
    min_dim, mean = min(img.shape) / 4, int(img.mean())
    for _ in range(nb_ellipses):
        ax, ay = int(max(rng.rand() * min_dim, min_dim / 5)), int(max(rng.rand() * min_dim, min_dim / 5))
        radius = max(ax, ay)
        x, y = rng.randint(radius, img.shape[1] - radius), rng.randint(radius, img.shape[0] - radius)
        if np.any(radius > np.linalg.norm(centers - [x, y], axis=1) - radii):
            continue
        centers, radii = np.concatenate([centers, [[x, y]]]), np.append(radii, radius)
        cv2.ellipse(img, (int(x), int(y)), (ax, ay), rng.rand() * 90, 0, 360, random_color(rng, mean), -1)
    return np.empty((0, 2), int)


def draw_star(img, rng, nb_branches: int = 6) -> np.ndarray:
    n = rng.randint(3, nb_branches)
    min_dim = min(img.shape)
    thickness = int(rng.randint(min_dim * 0.01, min_dim * 0.02))
    radius = max(rng.rand() * min_dim / 2, min_dim / 5)
    x, y = rng.randint(radius, img.shape[1] - radius), rng.randint(radius, img.shape[0] - radius)
    slices = np.linspace(0, 2 * math.pi, n + 1)
    angles = [slices[i] + rng.rand() * (slices[i + 1] - slices[i]) for i in range(n)]
    tips = [[int(x + max(rng.rand(), 0.3) * radius * math.cos(a)), int(y + max(rng.rand(), 0.3) * radius * math.sin(a))]
            for a in angles]
    points = np.array([[x, y]] + tips)
    mean = int(img.mean())
    for tip in points[1:]:
        cv2.line(img, (int(x), int(y)), (int(tip[0]), int(tip[1])), random_color(rng, mean), thickness)
    return points


def draw_checkerboard(img, rng, max_rows: int = 7, max_cols: int = 7) -> np.ndarray:
    mean = int(img.mean())
    rows, cols = rng.randint(3, max_rows), rng.randint(3, max_cols)
    cell = min((img.shape[1] - 1) // cols, (img.shape[0] - 1) // rows)
    grid = np.stack(np.meshgrid(np.arange(cols + 1), np.arange(rows + 1)), -1).reshape(-1, 2) * cell
    corners = distorted_board(rng, grid, img.shape)  # row-major (rows + 1) x (cols + 1)

    def corner(i: int, j: int):
        return tuple(int(v) for v in corners[i * (cols + 1) + j])

    colors = np.zeros(rows * cols, int)
    for i in range(rows):
        for j in range(cols):
            neighbours = ([colors[(i - 1) * cols + j]] if i else []) + ([colors[i * cols + j - 1]] if j else [])
            colors[i * cols + j] = different_color(rng, np.array(neighbours)) if neighbours else random_color(rng, mean)
            cv2.fillConvexPoly(img, np.array([corner(i, j), corner(i, j + 1), corner(i + 1, j + 1), corner(i + 1, j)]),
                               int(colors[i * cols + j]))
    min_dim = min(img.shape)
    n_rows, n_cols = rng.randint(2, rows + 2), rng.randint(2, cols + 2)
    thickness = int(rng.randint(min_dim * 0.01, min_dim * 0.015))
    for _ in range(n_rows):  # random lines along grid rows
        i, j1, j2 = rng.randint(rows + 1), rng.randint(cols + 1), rng.randint(cols + 1)
        cv2.line(img, corner(i, j1), corner(i, j2), random_color(rng, mean), thickness)
    for _ in range(n_cols):  # and along grid columns
        j, i1, i2 = rng.randint(cols + 1), rng.randint(rows + 1), rng.randint(rows + 1)
        cv2.line(img, corner(i1, j), corner(i2, j), random_color(rng, mean), thickness)
    return inside(corners, img.shape)


def draw_stripes(img, rng, max_nb_cols: int = 13, min_width_ratio: float = 0.04) -> np.ndarray:
    mean = int(img.mean())
    board = (int(img.shape[0] * (1 + rng.rand())), int(img.shape[1] * (1 + rng.rand())))
    n = rng.randint(5, max_nb_cols)
    xs = np.unique(np.concatenate([board[1] * rng.rand(n - 1), [0, board[1] - 1]]).astype(int))
    min_width = min(img.shape) * min_width_ratio
    xs = xs[np.diff(np.append(xs, board[1] + min_width)) >= min_width]
    n = len(xs) - 1
    top = np.stack([xs, np.zeros_like(xs)], 1)
    bottom = np.stack([xs, np.full_like(xs, board[0] - 1)], 1)
    corners = distorted_board(rng, np.concatenate([top, bottom]), img.shape, (0.1, 0.1))  # official stripes params
    color = random_color(rng, mean)
    for i in range(n):
        color = (color + 128 + rng.randint(-30, 30)) % 256
        quad = corners[[i, i + 1, i + n + 2, i + n + 1]]
        cv2.fillConvexPoly(img, quad.astype(np.int32), int(color))
    min_dim = min(img.shape)
    n_rows, n_cols = rng.randint(2, 5), rng.randint(2, n + 2)
    thickness = int(rng.randint(min_dim * 0.01, min_dim * 0.015))
    for _ in range(n_rows):  # lines along the top or bottom edge
        offset = rng.choice([0, n + 1])
        a, b = rng.randint(n + 1), rng.randint(n + 1)
        cv2.line(img, tuple(int(v) for v in corners[offset + a]), tuple(int(v) for v in corners[offset + b]),
                 random_color(rng, mean), thickness)
    for _ in range(n_cols):  # lines along stripe borders
        a = rng.randint(n + 1)
        cv2.line(img, tuple(int(v) for v in corners[a]), tuple(int(v) for v in corners[a + n + 1]),
                 random_color(rng, mean), thickness)
    return inside(corners, img.shape)


def draw_cube(img, rng, min_size_ratio: float = 0.2, scale_interval=(0.4, 0.6), trans_interval=(0.5, 0.2)) -> np.ndarray:
    mean = int(img.mean())
    min_dim = min(img.shape)
    side = min_dim * min_size_ratio
    lx, ly, lz = (side + rng.rand() * 2 * min_dim / 3 for _ in range(3))
    cube = np.array([[0, 0, 0], [lx, 0, 0], [0, ly, 0], [lx, ly, 0], [0, 0, lz], [lx, 0, lz], [0, ly, lz], [lx, ly, lz]])
    a = rng.rand(3) * 3 * math.pi / 10 + math.pi / 10
    rz = np.array([[math.cos(a[0]), -math.sin(a[0]), 0], [math.sin(a[0]), math.cos(a[0]), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(a[1]), -math.sin(a[1])], [0, math.sin(a[1]), math.cos(a[1])]])
    ry = np.array([[math.cos(a[2]), 0, -math.sin(a[2])], [0, 1, 0], [math.sin(a[2]), 0, math.cos(a[2])]])
    scale = np.diag([scale_interval[0] + rng.rand() * scale_interval[1] for _ in range(3)])
    shift = np.array([img.shape[1] * trans_interval[0] + rng.randint(-img.shape[1] * trans_interval[1], img.shape[1] * trans_interval[1]),
                      img.shape[0] * trans_interval[0] + rng.randint(-img.shape[0] * trans_interval[1], img.shape[0] * trans_interval[1]),
                      0])
    cube = (shift + (scale @ rz @ rx @ ry @ cube.T).T)[:, :2].astype(int)  # orthographic projection
    faces = np.array([[7, 3, 1, 5], [7, 5, 4, 6], [7, 6, 2, 3]])           # the three visible faces
    face_color = random_color(rng, mean)
    for face in faces:
        cv2.fillPoly(img, [cube[face].reshape(-1, 1, 2)], face_color)
    thickness = int(rng.randint(min_dim * 0.003, min_dim * 0.015))
    for face in faces:
        for j in range(4):
            edge_color = (face_color + 128 + rng.randint(-64, 64)) % 256
            cv2.line(img, tuple(int(v) for v in cube[face[j]]), tuple(int(v) for v in cube[face[(j + 1) % 4]]),
                     int(edge_color), thickness)
    return inside(cube[1:], img.shape)  # corner 0 is hidden


def gaussian_noise(img, rng) -> np.ndarray:
    img[:] = rng.randint(0, 256, size=img.shape)
    return np.empty((0, 2), int)


def render(primitive: str, rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
    """One training image of a primitive.

    Returns:
        image (120, 160) uint8, points (N, 2) float32 (x, y).
    """
    image = background(rng)
    points = np.asarray(globals()[primitive](image, rng), dtype=np.float64).reshape(-1, 2)
    image = cv2.GaussianBlur(image, (BLUR_SIZE, BLUR_SIZE), 0)
    scale = np.array([IMAGE_SIZE[1] / GENERATION_SIZE[1], IMAGE_SIZE[0] / GENERATION_SIZE[0]])
    image = cv2.resize(image, IMAGE_SIZE[::-1], interpolation=cv2.INTER_LINEAR)
    return image, (points * scale).astype(np.float32)


def generate(primitive: str, out: Path, count: int = 10000, seed: int = 0) -> None:
    """Render the images of a primitive into ``out/<primitive>.npz``.

    ``count`` is multiplied by the official truncation ratio of the primitive
    (only the kept part is generated).
    """
    count = int(count * TRUNCATE.get(primitive, 1.0))
    rng = np.random.RandomState(seed + PRIMITIVES.index(primitive))
    images, points = [], []
    for _ in range(count):
        image, p = render(primitive, rng)
        images.append(image)
        points.append(p)
    lengths = np.array([len(p) for p in points])
    np.savez_compressed(out / f"{primitive}.npz", images=np.stack(images), lengths=lengths,
                        points=np.concatenate(points) if lengths.sum() else np.empty((0, 2), np.float32))


# ---------------------------------------------------------------- training-time augmentation

def photometric(image: np.ndarray, rng: np.random.RandomState, brightness: float = 75, contrast=(0.3, 1.8),
                noise=(0, 15), speckle=(0, 0.0035), shade=((-0.5, 0.8), (50, 100)), blur: int = 7) -> np.ndarray:
    """The 6 official photometric changes in random order (defaults = magic-point_shapes config).

    Args:
        image: (H, W) float32 in [0, 255].
    """
    def add_noise(x):
        return np.clip(x + rng.normal(0, rng.uniform(*noise), x.shape), 0, 255)

    def add_speckle(x):
        p, u = rng.uniform(*speckle), rng.uniform(size=x.shape)
        return np.where(u >= 1 - p, 255.0, np.where(u <= p, 0.0, x))

    def change_brightness(x):
        return np.clip(x + rng.uniform(-brightness, brightness), 0, 255)

    def change_contrast(x):
        return np.clip((x - x.mean()) * rng.uniform(*contrast) + x.mean(), 0, 255)

    def add_shade(x):
        min_dim = min(x.shape) / 4
        mask = np.zeros(x.shape, np.uint8)
        for _ in range(20):
            ax, ay = int(max(rng.rand() * min_dim, min_dim / 5)), int(max(rng.rand() * min_dim, min_dim / 5))
            r = max(ax, ay)
            cx, cy = rng.randint(r, x.shape[1] - r), rng.randint(r, x.shape[0] - r)
            cv2.ellipse(mask, (int(cx), int(cy)), (ax, ay), rng.rand() * 90, 0, 360, 255, -1)
        transparency = rng.uniform(*shade[0])
        k = int(rng.randint(*shade[1])) | 1  # odd kernel
        blurred = cv2.GaussianBlur(mask.astype(np.float32), (k, k), 0)
        return np.clip(x * (1 - transparency * blurred / 255.0), 0, 255)

    def motion_blur(x):
        mode = rng.choice(["h", "v", "diag_down", "diag_up"])
        k = rng.randint(0, (blur + 1) // 2) * 2 + 1
        c = (k - 1) // 2
        kernel = {"h": np.zeros((k, k)), "v": np.zeros((k, k)), "diag_down": np.eye(k), "diag_up": np.flip(np.eye(k), 0)}[mode]
        if mode == "h":
            kernel[c, :] = 1.0
        elif mode == "v":
            kernel[:, c] = 1.0
        grid = np.repeat(np.arange(k)[:, None], k, -1)
        kernel = kernel * np.exp(-((grid - c) ** 2 + (grid.T - c) ** 2) / (2 * k * k / 16))
        return cv2.filter2D(x.astype(np.float32), -1, kernel / kernel.sum())

    steps = [add_noise, add_speckle, change_brightness, change_contrast, add_shade, motion_blur]
    for i in rng.permutation(len(steps)):
        image = steps[i](image).astype(np.float32)
    return image


class SyntheticShapesTrain(torch.utils.data.Dataset):
    """Augmented Synthetic Shapes images with keypoint maps.

    Args:
        cache: Folder with the generated ``<primitive>.npz`` files.
        homography: Keyword arguments of ``superpoint.sample_homography``
            (official magic-point_shapes values by default).
        border_margin: Erosion of the valid mask (px, official 2).
        limit: Use only the first ``limit`` images per primitive (smoke runs).
    """

    def __init__(self, cache: Path, homography: dict | None = None, border_margin: int = 2,
                 limit: int | None = None) -> None:
        self.images, self.points = [], []
        for primitive in PRIMITIVES:
            # Read each array once: every data[key] access decompresses the whole array again, and a slice
            # of it keeps that whole copy alive (per-image access grew RAM without bound).
            with np.load(Path(cache) / f"{primitive}.npz") as data:  # already truncated at generation
                images, points, lengths = data["images"], data["points"], data["lengths"]
            count = min(len(images), limit) if limit else len(images)
            offsets = np.concatenate([[0], np.cumsum(lengths)])
            self.images += list(images[:count])
            self.points += [points[offsets[i]:offsets[i + 1]] for i in range(count)]
        self.homography = homography or dict(scaling_amplitude=0.2, perspective_amplitude_x=0.2,
                                             perspective_amplitude_y=0.2, patch_ratio=0.8, max_angle=1.57,
                                             allow_artifacts=True, translation_overflow=0.05)
        self.border_margin = border_margin

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        """
        Returns:
            images (1, 3, H, W) grey replicated to RGB in [0, 1], keypoint_map (1, H, W),
            valid_mask (1, H, W).
        """
        from .models.superpoint import keypoint_map, sample_homography, warp_with_mask
        rng = np.random.RandomState()
        image = photometric(self.images[index].astype(np.float32), rng)
        h, w = image.shape
        homography = sample_homography((w, h), rng, **self.homography)
        warped, valid = warp_with_mask(image, homography, self.border_margin)
        points = self.points[index]
        if len(points):
            moved = cv2.perspectiveTransform(points[None].astype(np.float64), homography)[0]
        else:
            moved = np.empty((0, 2))
        tensor = torch.from_numpy(warped / 255.0).float()[None].expand(3, -1, -1)
        return {"images": tensor[None], "keypoint_map": torch.from_numpy(keypoint_map(moved, (w, h)))[None],
                "valid_mask": torch.from_numpy(valid)[None]}
