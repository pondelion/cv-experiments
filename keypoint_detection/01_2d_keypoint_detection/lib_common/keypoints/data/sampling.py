"""Two-stream batches for experiments with explicitly hidden labels."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class MixedLabelBatchSampler(Sampler[list[int]]):
    """Visit unlabeled examples once per epoch and cycle labeled examples."""

    def __init__(
        self,
        labeled: list[int],
        unlabeled: list[int],
        batch_size: int,
        labeled_per_batch: int,
        seed: int,
    ) -> None:
        """Require labeled and unlabeled examples in every emitted batch.

        Args:
            labeled: Dataset indices whose coordinate labels are available.
            unlabeled: Dataset indices whose labels were explicitly hidden.
            batch_size: Maximum combined batch size.
            labeled_per_batch: Number of labeled examples in each batch.
            seed: Single experiment seed for deterministic per-epoch shuffling.

        Raises:
            ValueError: A stream is empty or the batch proportions are invalid.
        """
        if (
            not labeled
            or not unlabeled
            or not 0 < labeled_per_batch < batch_size
        ):
            raise ValueError("Mixed batches need both label streams")
        self.labeled = labeled
        self.unlabeled = unlabeled
        self.batch_size = batch_size
        self.labeled_per_batch = labeled_per_batch
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        """Return the number of batches for one complete unlabeled sweep."""
        return math.ceil(
            len(self.unlabeled) / (self.batch_size - self.labeled_per_batch)
        )

    def __iter__(self) -> Iterator[list[int]]:
        """Shuffle both streams and cycle labeled samples only when necessary.

        Returns:
            Batches containing both available and hidden labels.
        """
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        hidden = [
            self.unlabeled[i]
            for i in torch.randperm(
                len(self.unlabeled), generator=generator
            ).tolist()
        ]
        available: list[int] = []
        size = self.batch_size - self.labeled_per_batch
        for start in range(0, len(hidden), size):
            while len(available) < self.labeled_per_batch:
                available.extend(
                    self.labeled[i]
                    for i in torch.randperm(
                        len(self.labeled), generator=generator
                    ).tolist()
                )
            current, available = (
                available[: self.labeled_per_batch],
                available[self.labeled_per_batch :],
            )
            yield current + hidden[start : start + size]
