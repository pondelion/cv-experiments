"""Unpack and check the 04xxx test benchmarks (HPatches, MegaDepth-1500).

Downloads (same sources as glue-factory):
  - HPatches sequences, 1.28 GB:
    https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip
  - MegaDepth-1500 (LoFTR's test pairs with images, poses, intrinsics), 1.43 GB:
    https://cvg-data.inf.ethz.ch/megadepth/megadepth1500.zip

Each zip goes to ``datasets/<name>/download/`` and is unpacked next to it.
The check writes ``split_sets/<name>/manifest.json`` (zip SHA-256, counts) so that a
later run can confirm it reads the same data.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/04_local_feature_detection/exp04001_dataset_preparation/prepare_benchmarks.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parents[2] / "datasets"
SOURCES = {
    "hpatches": "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip",
    "megadepth1500": "https://cvg-data.inf.ethz.ch/megadepth/megadepth1500.zip",
}


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_and_unpack(name: str) -> Path:
    """Download (resumable, IPv4) and unpack one benchmark.

    Returns:
        The zip path.
    """
    url = SOURCES[name]
    archive = DATASETS / name / "download" / url.rsplit("/", 1)[-1]
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        subprocess.run(["curl", "-4", "-sSL", "--retry", "5", "-C", "-", "-o", str(archive), url], check=True)
    marker = DATASETS / name / ".unpacked"
    if not marker.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATASETS / name)  # zipfile drops absolute and ".." parts
        marker.write_text(archive.name + "\n")
    return archive


def check_hpatches(root: Path) -> dict:
    """116 sequences (57 illumination, 59 viewpoint), each 6 images + 5 homographies."""
    sequences = sorted(p for p in root.iterdir() if p.is_dir())
    bad = [s.name for s in sequences
           if len(list(s.glob("*.ppm"))) != 6 or len(list(s.glob("H_1_*"))) != 5]
    return {
        "sequences": len(sequences),
        "illumination": sum(s.name.startswith("i_") for s in sequences),
        "viewpoint": sum(s.name.startswith("v_") for s in sequences),
        "incomplete_sequences": bad,
    }


def check_megadepth(root: Path) -> dict:
    """1500 pairs whose images and views all exist."""
    views = {line.split(" ")[0] for line in (root / "views.txt").read_text().splitlines()}
    pairs = [p.split(" ")[:2] for p in (root / "pairs.txt").read_text().rstrip("\n").split("\n")]
    missing_views = sorted({n for p in pairs for n in p} - views)
    missing_images = sorted(n for n in views if not (root / "images" / n).exists())
    scenes = sorted({p[0].split("/")[0] for p in pairs})
    return {"pairs": len(pairs), "views": len(views), "scenes": scenes,
            "missing_views": missing_views, "missing_images": missing_images}


def main() -> None:
    """Fetch, unpack, check and write the manifests."""
    for name, root, check in (
        ("hpatches", DATASETS / "hpatches" / "hpatches-sequences-release", check_hpatches),
        ("megadepth1500", DATASETS / "megadepth1500" / "megadepth1500", check_megadepth),
    ):
        archive = fetch_and_unpack(name)
        result = {"source": SOURCES[name], "zip_bytes": archive.stat().st_size, "zip_sha256": sha256(archive),
                  "root": str(root.relative_to(DATASETS.parent)), **check(root)}
        folder = HERE / "split_sets" / name  # same layout as exp01001 / exp03001
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps(result, indent=1) + "\n")
        print(name, json.dumps({k: v for k, v in result.items() if k != "scenes"}))


if __name__ == "__main__":
    main()
