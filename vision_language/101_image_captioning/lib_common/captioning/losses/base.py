"""Loss interface used by every captioning training objective."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn


class CaptionLoss(nn.Module, ABC):
    """Compute a scalar mean loss and specify its gradient-accumulation denominator.

    The trainer neither interprets model outputs nor assumes token averaging.
    A loss must return a scalar averaged over ``normalizer(batch)`` units.
    For additive objectives, weighting each microbatch by its denominator divided
    by the effective-batch denominator preserves the full-batch objective.
    Objectives requiring interactions across examples must use a full microbatch.
    """

    padding_option = None
    requires_full_batch = False

    @abstractmethod
    def normalizer(self, batch: Mapping[str, Any]) -> int:
        """Count averaging units using CPU batch metadata without CUDA synchronization.

        Args:
            batch: Batch metadata, including image_ids and unpadded token_ids.

        Returns:
            Positive number of units such as target tokens or captions.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, outputs: Mapping[str, Tensor], batch: Mapping[str, Any]) -> Tensor:
        """Compute this microbatch's differentiable scalar mean objective.

        Args:
            outputs: Named tensors produced by model.forward_train(batch).
            batch: Input tensors and corresponding CPU metadata.

        Returns:
            Scalar loss averaged over normalizer(batch) units.
        """
        raise NotImplementedError
