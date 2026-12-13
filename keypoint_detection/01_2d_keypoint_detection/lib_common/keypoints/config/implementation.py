"""Distinguish numerical smoke checks from public-code alignment."""

from __future__ import annotations


def require_aligned_implementation(config: dict) -> None:
    """Reject known noncompliant paper ports before starting an experiment.

    Args:
        config: Experiment config with explicit implementation status.

    Raises:
        ValueError: The implementation still differs from public code.
    """
    status = config.get("implementation_status")
    if status not in (
        "original",
        "upstream_port_verified",
        "upstream_delegation",
    ):
        raise ValueError(
            f"{config.get('comparison_id', config.get('model'))}: "
            "public-code alignment is incomplete; numerical smoke tests "
            "do not establish implementation equivalence"
        )
