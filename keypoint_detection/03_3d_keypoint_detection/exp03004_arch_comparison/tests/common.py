"""Shared setup of the exp03004 checks (CPU only, few threads).

Run from the repository root:
    .venv/bin/python -m unittest discover keypoint_detection/03_3d_keypoint_detection/exp03004_arch_comparison/tests

Official code is read from ``vendor/<repo>`` (shallow clones, used only by
these tests); a test is skipped when its clone is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TESTS = Path(__file__).resolve().parent
EXPERIMENT = TESTS.parent
TASK = EXPERIMENT.parent
REPOSITORY = TASK.parents[1]
VENDOR = REPOSITORY / "vendor"

sys.path.insert(0, str(TASK / "lib_common"))
# The 2D series' AST loader compiles selected official definitions only.
sys.path.insert(0, str(TASK.parent / "01_2d_keypoint_detection" / "exp01004_arch_comparison" / "tests"))
torch.set_num_threads(2)

from keypoints3d.joints import FLIP_INDEX, SMPL_JOINT_NAMES  # noqa: E402
from keypoints3d.schema import PointSchema  # noqa: E402

SMPL_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)


def smpl_schema() -> PointSchema:
    """The 24-joint SMPL schema used by exp03004 (origin = hip midpoint)."""
    return PointSchema(tuple(SMPL_JOINT_NAMES), SMPL_PARENTS, tuple(FLIP_INDEX), (1, 2))


def schema_from_links(
    num_points: int, links: list[tuple[int, int]], mirror: list[tuple[int, int]]
) -> tuple[PointSchema, list[int]]:
    """Schema from an undirected tree given in an arbitrary point order.

    PointSchema needs parents before children, so the points are renumbered
    in breadth-first order from point 0.

    Args:
        num_points: K.
        links: Undirected tree edges.
        mirror: Left/right partner pairs.

    Returns:
        The schema in the new order and ``order`` with new index i = old
        index order[i].
    """
    neighbours = {i: set() for i in range(num_points)}
    for a, b in links:
        neighbours[a].add(b)
        neighbours[b].add(a)
    order, parent_old = [0], {0: -1}
    for node in order:
        for nxt in sorted(neighbours[node]):
            if nxt not in parent_old:
                parent_old[nxt] = node
                order.append(nxt)
    if len(order) != num_points:
        raise ValueError("links do not form a connected tree")
    new = {old: i for i, old in enumerate(order)}
    parents = tuple(-1 if parent_old[o] < 0 else new[parent_old[o]] for o in order)
    flip = list(range(num_points))
    for a, b in mirror:
        flip[new[a]], flip[new[b]] = new[b], new[a]
    names = tuple(f"p{o}" for o in order)
    return PointSchema(names, parents, tuple(flip), (0,)), order


def vendor(name: str) -> Path:
    """Path of one official clone."""
    return VENDOR / name
