"""Point definition given to the models as data, not as code.

Every model reads the number of points, their left/right partners, the
kinematic tree, and the origin from a schema file, so the same model code
can be trained on another object category (an animal, a tool, ...) by
writing a new schema. The 24 SMPL joints are just the first schema.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PointSchema:
    """Names and relations of the K points of one object category.

    Attributes:
        names: K point names, in the order of the data files.
        parents: Parent index per point in a tree, -1 for the tree root.
        flip_indices: Index of the mirror partner per point (itself if none).
        root_indices: Points whose mean is the origin of relative coordinates.
        canonical: Optional K x 3 point positions on a template shape (m),
            used by methods that query points by position.
    """

    names: tuple[str, ...]
    parents: tuple[int, ...]
    flip_indices: tuple[int, ...]
    root_indices: tuple[int, ...]
    canonical: tuple[tuple[float, float, float], ...] | None = None

    def __post_init__(self) -> None:
        """Check that every relation refers to existing points.

        Raises:
            ValueError: Lengths differ, the tree is not a tree, or the flip
                map is not an involution.
        """
        k = len(self.names)
        if len(self.parents) != k or len(self.flip_indices) != k:
            raise ValueError("parents and flip_indices need one entry per point")
        if [p for p in self.parents if p < 0] != [-1]:
            raise ValueError("Exactly one tree root (parent -1) is required")
        # Parents must come first so that a single forward pass can
        # accumulate positions from the root outwards.
        if any(p >= i for i, p in enumerate(self.parents)):
            raise ValueError("Each parent must precede its child")
        if any(self.flip_indices[f] != i for i, f in enumerate(self.flip_indices)):
            raise ValueError("flip_indices must map partners onto each other")
        if not self.root_indices or max(self.root_indices) >= k:
            raise ValueError("root_indices must name existing points")
        if self.canonical is not None and len(self.canonical) != k:
            raise ValueError("canonical needs one position per point")

    @property
    def num_points(self) -> int:
        """Number of points K."""
        return len(self.names)

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        """Undirected (parent, child) pairs of the tree."""
        return tuple((p, i) for i, p in enumerate(self.parents) if p >= 0)


def load_schema(path: Path) -> PointSchema:
    """Read a schema JSON file.

    Args:
        path: File with names, parents, flip_indices, root_indices and an
            optional canonical list.

    Returns:
        The validated schema.
    """
    data = json.loads(Path(path).read_text())
    canonical = data.get("canonical")
    return PointSchema(
        names=tuple(data["names"]),
        parents=tuple(data["parents"]),
        flip_indices=tuple(data["flip_indices"]),
        root_indices=tuple(data["root_indices"]),
        canonical=None if canonical is None else tuple(map(tuple, canonical)),
    )
