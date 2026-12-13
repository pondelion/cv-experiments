"""Dataset-specific point definitions, independent of model architectures."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KeypointSchema:
    """Describe an ordered set of points without assuming a particular object.

    Attributes:
        names: Ordered, unique point labels.
        edges: Optional zero-based edges between point indices.
        flip_indices: Label permutation after horizontal reflection, if
            defined.
        sigmas: Optional point-specific COCO-compatible error coefficients.
        category_id: Dataset category used by this experiment.
    """

    names: tuple[str, ...]
    edges: tuple[tuple[int, int], ...] = ()
    flip_indices: tuple[int, ...] | None = None
    sigmas: tuple[float, ...] | None = None
    category_id: int = 1

    def __post_init__(self) -> None:
        """Validate labels, graph indices, and reflection permutations.

        Raises:
            ValueError: A field cannot describe a consistent point definition.
        """
        k = len(self.names)
        if (
            not k
            or len(set(self.names)) != k
            or any(not n for n in self.names)
        ):
            raise ValueError("Point labels must be nonempty and unique")
        if any(
            a == b or min(a, b) < 0 or max(a, b) >= k for a, b in self.edges
        ):
            raise ValueError(
                "Edges must reference distinct valid point indices"
            )
        if self.flip_indices is not None:
            if sorted(self.flip_indices) != list(range(k)):
                raise ValueError("flip_indices must be a permutation")
            if any(
                self.flip_indices[self.flip_indices[i]] != i for i in range(k)
            ):
                raise ValueError("Horizontal reflection must be an involution")
        if self.sigmas is not None:
            import math

            if len(self.sigmas) != k or any(
                not math.isfinite(s) or s <= 0 for s in self.sigmas
            ):
                raise ValueError(
                    "sigmas must contain one finite positive "
                    "coefficient per point"
                )

    @property
    def num_keypoints(self) -> int:
        """Return the number of point labels.

        Returns:
            Number of ordered labels.
        """
        return len(self.names)


def schema_from_dict(value: dict) -> KeypointSchema:
    """Restore a schema from serializable configuration.

    Args:
        value: Fields accepted by KeypointSchema.

    Returns:
        Validated immutable point definition.
    """
    return KeypointSchema(
        names=tuple(value["names"]),
        edges=tuple(tuple(e) for e in value.get("edges", [])),
        flip_indices=tuple(value["flip_indices"])
        if value.get("flip_indices") is not None
        else None,
        sigmas=tuple(value["sigmas"])
        if value.get("sigmas") is not None
        else None,
        category_id=int(value.get("category_id", 1)),
    )
