"""Small prediction panels: crop with projected points + side view.

Green = ground truth, red = prediction. The prediction is placed at the
ground-truth origin for drawing (the models predict relative points), so
the panel shows pose errors, not translation errors.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

GT_COLOR, PRED_COLOR = (40, 220, 40), (240, 50, 50)


def _draw(draw: ImageDraw.ImageDraw, points: np.ndarray, edges, color, offset=(0, 0)) -> None:
    """Draw a skeleton given (K, 2) pixel positions."""
    ox, oy = offset
    for a, b in edges:
        draw.line([(points[a, 0] + ox, points[a, 1] + oy), (points[b, 0] + ox, points[b, 1] + oy)], fill=color, width=2)
    for x, y in points:
        draw.ellipse([x + ox - 2, y + oy - 2, x + ox + 2, y + oy + 2], fill=color)


def render_panel(
    image: np.ndarray,
    intrinsics: np.ndarray,
    gt_points: np.ndarray,
    pred_relative: np.ndarray,
    root_indices: tuple[int, ...],
    edges: tuple[tuple[int, int], ...],
) -> Image.Image:
    """One sample: [crop with projections | side view (depth to the right)].

    Args:
        image: (H, W, 3) uint8 crop.
        intrinsics: (3, 3) crop intrinsics.
        gt_points: (K, 3) camera-frame ground truth (m).
        pred_relative: (K, 3) predicted relative points (m).
        root_indices: Origin points of the schema.
        edges: Tree edges.

    Returns:
        RGB panel of size (H, 2W).
    """
    h, w = image.shape[:2]
    root = gt_points[list(root_indices)].mean(0)
    pred = pred_relative + root
    panel = Image.new("RGB", (2 * w, h), (255, 255, 255))
    panel.paste(Image.fromarray(image), (0, 0))
    draw = ImageDraw.Draw(panel)

    def to_pixels(p: np.ndarray) -> np.ndarray:
        uvw = p @ intrinsics.T
        return uvw[:, :2] / np.clip(uvw[:, 2:], 1e-3, None)

    _draw(draw, to_pixels(gt_points), edges, GT_COLOR)
    _draw(draw, to_pixels(pred), edges, PRED_COLOR)
    # Side view: horizontal = depth (z), vertical = height (y), common scale.
    both = np.concatenate((gt_points - root, pred - root))
    scale = 0.8 * min(w, h) / max(np.ptp(both[:, 1]), np.ptp(both[:, 2]), 1e-3)
    side = lambda p: np.stack(((p[:, 2] - root[2]) * scale + w / 2, (p[:, 1] - root[1]) * scale + h / 2), -1)  # noqa: E731
    _draw(draw, side(gt_points), edges, GT_COLOR, offset=(w, 0))
    _draw(draw, side(pred), edges, PRED_COLOR, offset=(w, 0))
    return panel
