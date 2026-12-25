"""Refuse to train a method whose implementation status is not settled."""

from __future__ import annotations

# Allowed values of ``implementation_status`` in an experiment config:
#   original                             this experiment's own method
#   self_made_verified                   written from scratch with the official
#                                        logic, numerically checked against
#                                        the official code cloned in vendor/
#   paper_implementation_no_public_code  only a paper exists; requires
#                                        ``public_code_check`` (search record)
#   upstream_delegation                  runs the official code in vendor/
ALLOWED_STATUSES = (
    "original",
    "self_made_verified",
    "paper_implementation_no_public_code",
    "upstream_delegation",
)


def require_aligned_implementation(config: dict) -> None:
    """Reject methods whose equivalence to the official logic is unchecked.

    Args:
        config: Experiment config with an explicit ``implementation_status``.

    Raises:
        ValueError: The status is unknown, or a paper-only implementation
            lacks a record of the search for official code.
    """
    status = config.get("implementation_status")
    if status == "paper_implementation_no_public_code" and not config.get(
        "public_code_check"
    ):
        raise ValueError(
            "A paper-only implementation needs public-code search evidence"
        )
    if status not in ALLOWED_STATUSES:
        raise ValueError(
            f"{config.get('comparison_id', config.get('model'))}: "
            "equivalence to the official logic is not verified; numerical "
            "smoke tests do not establish implementation equivalence"
        )
