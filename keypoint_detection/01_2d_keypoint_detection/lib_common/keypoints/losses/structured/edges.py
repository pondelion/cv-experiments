"""Dataset-schema contour targets for the public RwSa loss component."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def contour_targets(
    coordinates: torch.Tensor,
    valid: torch.Tensor,
    edges: tuple[tuple[int, int], ...],
    input_size: tuple[int, int],
    map_size: tuple[int, int],
) -> torch.Tensor:
    """Draw schema edge pairs using the public supersampled polyline path.

    Args:
        coordinates: BxKx2 common normalized pixel-center coordinates.
        valid: BxK usable-label mask.
        edges: Dataset-specific pairs; no object-type graph is hardcoded.
        input_size: Input height and width.
        map_size: Output height and width.

    Returns:
        BxHxW maximum contour responses at the heatmap resolution.
    """
    height, width = input_size
    xy = coordinates.detach().cpu().numpy() * [width, height] - 0.5
    eligible = valid.detach().cpu().numpy()
    result = []
    for points, known in zip(xy, eligible):
        contours = []
        for left, right in edges:
            if not (known[left] and known[right]):
                continue
            canvas = np.zeros((height * 4, width * 4), np.float32)
            part = np.clip(
                points[[left, right]], [0, 0], [width - 1, height - 1]
            )
            # Two-point schema edges are straight: the public cubic curve
            # fitting falls back to the same points for fewer than four.
            cv2.polylines(
                canvas,
                [(part * 4 + 0.5).astype(np.int32)],
                False,
                255,
                4,
                cv2.LINE_AA,
            )
            contours.append(
                cv2.resize(
                    canvas, (width, height), interpolation=cv2.INTER_AREA
                )
            )
        if contours:
            # Public code downsamples each edge before taking their maximum.
            tensor = torch.from_numpy(np.stack(contours) / 255)[None]
            tensor = F.interpolate(
                tensor, size=map_size, mode="bilinear", align_corners=False
            )
            result.append(tensor.amax(1)[0])
        else:
            # Generic schemas need not define topology. Empty contours are
            # handled explicitly by the smoothing normalization guard.
            result.append(torch.zeros(map_size))
    return torch.stack(result).to(coordinates.device)
