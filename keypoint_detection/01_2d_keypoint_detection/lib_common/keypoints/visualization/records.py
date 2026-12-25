"""Bounded-memory reading of saved COCO prediction arrays."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path


def iter_records(path: Path) -> Iterator[dict]:
    """Read a JSON array without loading a full prediction file into memory.

    Args:
        path: JSON file containing an array of prediction objects.

    Yields:
        Individual prediction objects in their original order.

    Raises:
        ValueError: The file is truncated or is not a JSON array.
    """
    decoder = json.JSONDecoder()
    with path.open() as stream:
        if stream.read(1) != "[":
            raise ValueError(f"Expected a JSON array: {path}")
        buffer = ""
        ended = False
        while True:
            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            if buffer.startswith("]"):
                return
            try:
                row, offset = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                if ended:
                    raise ValueError(f"Truncated prediction array: {path}")
                chunk = stream.read(65536)
                ended = not chunk
                buffer += chunk
                continue
            yield row
            buffer = buffer[offset:]
