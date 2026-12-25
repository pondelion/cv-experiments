"""Evaluation cadence chosen from epoch intervals and measured computation."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class EvaluationSchedule:
    """Keep validation selection separate from diagnostic test evaluation.

    Attributes:
        val_every: Minimum interval between validation epochs.
        test_every: Minimum interval between diagnostic test epochs; zero off.
        max_val_fraction: Target validation time divided by training time.
        max_test_seconds: Maximum duration of one intermediate full test pass.
        next_val: Next scheduled validation epoch.
        next_test: Next scheduled diagnostic test epoch.
        estimated_test_seconds: Estimate from validation or measured test time.
    """

    val_every: int = 5
    test_every: int = 10
    max_val_fraction: float = 0.1
    max_test_seconds: float = 300.0
    next_val: int = 5
    next_test: int = 10
    estimated_test_seconds: float | None = None

    @classmethod
    def from_config(cls, config: dict) -> EvaluationSchedule:
        """Read explicit intervals without using any accuracy on the test set.

        Args:
            config: Run configuration.

        Returns:
            Validated independent schedule.

        Raises:
            ValueError: Intervals or time budgets are invalid.
        """
        val = config.get("eval_every_epochs", 5)
        test = config.get("test_every_epochs", 10)
        fraction = config.get("max_val_time_fraction", 0.1)
        limit = config.get("max_test_eval_seconds", 300.0)
        if (
            type(val) is not int
            or val < 1
            or type(test) is not int
            or test < 0
            or fraction <= 0
            or limit <= 0
        ):
            raise ValueError("Invalid evaluation cadence or time budget")
        return cls(
            val, test, fraction, limit, next_val=val, next_test=max(test, 1)
        )

    def due_val(self, epoch: int, total: int) -> bool:
        """Evaluate scheduled epochs and always evaluate the final epoch.

        Args:
            epoch: One-based epoch.
            total: Configured final epoch.

        Returns:
            Whether validation is scheduled now.
        """
        return epoch >= self.next_val or epoch == total

    def observe_val(
        self,
        epoch: int,
        train_seconds: float,
        val_seconds: float,
        val_instances: int,
        test_instances: int,
    ) -> None:
        """Increase cadence intervals when validation is expensive.

        Args:
            epoch: Last validation epoch.
            train_seconds: Training-only wall time for the current epoch.
            val_seconds: Measured validation inference and scoring time.
            val_instances: Number of validation crops or full images.
            test_instances: Corresponding number for the diagnostic test set.
        """
        interval = max(
            self.val_every,
            math.ceil(
                val_seconds / max(train_seconds * self.max_val_fraction, 1e-9)
            ),
        )
        self.next_val = (epoch // interval + 1) * interval
        if self.estimated_test_seconds is None and val_instances:
            self.estimated_test_seconds = (
                val_seconds * test_instances / val_instances
            )

    def due_test(self, epoch: int) -> bool:
        """Limit diagnostic test frequency using elapsed cost, never test AP.

        Args:
            epoch: Current one-based epoch.

        Returns:
            Whether a full diagnostic test pass fits the configured budget.
        """
        affordable = (
            self.estimated_test_seconds is None
            or self.estimated_test_seconds <= self.max_test_seconds
        )
        return bool(self.test_every and epoch >= self.next_test and affordable)

    def observe_test(self, epoch: int, seconds: float) -> None:
        """Update the cost estimate and next diagnostic test epoch.

        Args:
            epoch: Evaluated epoch.
            seconds: Actual full test evaluation time.
        """
        self.estimated_test_seconds = seconds
        self.next_test = epoch + self.test_every
