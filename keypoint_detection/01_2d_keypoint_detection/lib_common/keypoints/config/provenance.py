"""Exact split-file identities for checkpoint reproducibility."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_hash(path: Path) -> str:
    """Identify exact source bytes.

    Args:
        path: Existing file to hash.

    Returns:
        SHA-256 hexadecimal digest.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_provenance(root: Path, config: dict) -> dict:
    """Hash configured data and reject mixed or modified split artifacts.

    Args:
        root: Repository root.
        config: Validated experiment configuration.

    Returns:
        Relative source paths, split manifest hash, and verified annotation
            hashes.

    Raises:
        ValueError: A set differs from the versioned manifest.
    """
    manifest_path = root / config["manifest"]
    manifest = json.loads(manifest_path.read_text())
    hashes = {}
    for split in ("train", "val", "test"):
        expected = manifest["splits"][split]
        relative = config["datasets"][split]
        if (
            relative != expected["json"]
            or file_hash(root / relative) != expected["sha256"]
        ):
            raise ValueError(
                f"{split} annotations differ from the common split manifest"
            )
        hashes[split] = expected["sha256"]
    return {
        "set": manifest["name"],
        "manifest_sha256": file_hash(manifest_path),
        "annotations_sha256": hashes,
    }
