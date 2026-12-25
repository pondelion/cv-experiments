"""Compact training/evaluation log records with explicit local timestamps."""

from __future__ import annotations

import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo


def timestamp(started: float) -> dict[str, str | float]:
    """Record wall time in Japan and monotonic elapsed seconds.

    Args:
        started: Monotonic start time of the current process.

    Returns:
        ISO timestamp with timezone and elapsed wall-clock seconds.
    """
    return {
        "time": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(
            timespec="seconds"
        ),
        "elapsed_s": round(time.monotonic() - started, 1),
    }


def log_record(event: str, record: dict, started: float) -> None:
    """Flush one compact JSON record to the queue-owned model log.

    Args:
        event: train, epoch_end, eval, or eval_policy.
        record: Scalar fields describing this event.
        started: Monotonic process start time.
    """
    print(
        f"[{event}] "
        + json.dumps(
            {**record, **timestamp(started)},
            allow_nan=False,
        ),
        flush=True,
    )
