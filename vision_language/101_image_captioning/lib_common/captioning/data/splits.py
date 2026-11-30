"""Versioned image-caption split sets shared by all Image captioning experiments."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from .io import iter_coco_json_records, save_json, sha256

from .. import ROOT
SETS = ROOT / "vision_language/101_image_captioning/exp10101_dataset_preparation/split_sets"
DEFAULT_SET = "coco_caption_karpathy_20k_v1"
COUNTS = {"train": 20000, "val": 1000, "test": 5000}


def select_ids(ids: list[int], split: str, count: int, seed: int = 42) -> list[int]:
    """Select images by deterministic hash ranking, independent of file order.

    Args:
        ids: Parent split image IDs.
        split: Parent Karpathy split name.
        count: Required image count.
        seed: Fixed selection seed included in the hash input.

    Returns:
        Selected unique image IDs sorted numerically.

    Raises:
        ValueError: Counts or parent IDs are invalid.
    """
    if len(set(ids)) != len(ids) or not 0 < count <= len(ids):
        raise ValueError("Invalid source image IDs or split size")
    ranked = sorted(ids, key=lambda i: (hashlib.sha256(
        f"captioning:{seed}:{split}:{i}".encode()).digest(), i))
    return sorted(ranked[:count])


def build_split_set(dataset: Path, destination: Path = SETS / DEFAULT_SET) -> dict:
    """Create an immutable ID manifest from prepared Karpathy annotation files.

    Args:
        dataset: Prepared dataset directory with annotations and splits provenance.
        destination: Versioned manifest directory; existing files are never replaced.

    Returns:
        Manifest describing source hashes, exact IDs, counts and training protocol.

    Raises:
        FileExistsError: The manifest directory already exists.
        ValueError: Image/caption coverage or train/val/test isolation is invalid.
    """
    if destination.exists():
        raise FileExistsError("Split set already exists; validate it or create a new version")
    manifest = {"name": DEFAULT_SET, "version": 1, "task": "image_captioning",
                "seed": 42, "selection": "sha256(captioning:{seed}:{split}:{image_id}), ascending",
                "caption_policy": "all original captions for each selected image",
                "class_filter": None,
                "parent_source": json.loads((dataset / "splits/source.json").read_text()),
                "training_protocol": {"max_epochs": 100, "effective_batch_size": 32,
                                      "validation_every_epochs": 1,
                                      "early_stopping": {"metric": "CIDEr_D", "min_delta_raw": 0.005,
                                                         "patience_epochs": 20},
                                      "lr_scheduler": {"name": "ReduceLROnPlateau", "mode": "max",
                                          "factor": 0.5, "patience_epochs": 5,
                                          "threshold_raw": 0.005, "min_lr": 1e-6},
                                      "selection_metric": "val CIDEr-D",
                                      "final_evaluation": "test only, selected checkpoint"},
                "splits": {}}
    payloads, used = {}, set()
    for split, count in COUNTS.items():
        reference = dataset / "annotations" / f"captions_{split}.json"
        parent = [row["id"] for row in iter_coco_json_records(reference, "images")]
        ids = select_ids(parent, split, count)
        selected = set(ids)
        if used & selected:
            raise ValueError("Split sets overlap by image ID")
        used |= selected
        frequencies = Counter()
        for row in iter_coco_json_records(reference, "annotations"):
            if row["image_id"] in selected:
                frequencies[row["image_id"]] += 1
        if set(frequencies) != selected:
            raise ValueError("Selected image has no captions")
        payloads[f"{split}_image_ids.json"] = ids
        manifest["splits"][split] = {
            "reference": reference.resolve().relative_to(ROOT).as_posix(),
            "reference_sha256": sha256(reference), "source_images": len(parent),
            "image_ids_file": f"{split}_image_ids.json", "images": len(ids),
            "captions": sum(frequencies.values()),
            "captions_per_image": dict(sorted(Counter(frequencies.values()).items())),
            "role": {"train": "training only", "val": "checkpoint/config selection",
                     "test": "final comparison only"}[split]}
    manifest["preview_image_ids"] = sorted(payloads["test_image_ids.json"], key=lambda i:
        hashlib.sha256(f"preview:42:{i}".encode()).digest())[:6]
    manifest["preview_selection"] = "six test image IDs by ascending sha256(preview:42:{image_id}); independent of predictions"
    destination.mkdir(parents=True)
    for filename, ids in payloads.items():
        save_json(destination / filename, ids)
    for spec in manifest["splits"].values():
        spec["image_ids_sha256"] = sha256(destination / spec["image_ids_file"])
    save_json(destination / "manifest.json", manifest)
    return manifest


def load_split_set(name: str = DEFAULT_SET, verify_sources: bool = True) -> dict:
    """Validate the fixed manifest and return its exact image IDs.

    Args:
        name: Registered directory name, not an arbitrary path.
        verify_sources: Verify source annotation hashes as well as ID files.

    Returns:
        Manifest with runtime image_ids and a manifest SHA-256 added.

    Raises:
        ValueError: Files, counts or disjoint image IDs do not match the manifest.
    """
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Expected a split-set name")
    directory = SETS / name
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["name"] != name or manifest["version"] != 1:
        raise ValueError("Split-set name/version mismatch")
    ids, used = {}, set()
    for split in ("train", "val", "test"):
        spec = manifest["splits"][split]
        path = directory / spec["image_ids_file"]
        if path.parent != directory or sha256(path) != spec["image_ids_sha256"]:
            raise ValueError("Split image-ID hash mismatch")
        values = json.loads(path.read_text())
        if (not isinstance(values, list) or any(type(i) is not int for i in values)
                or len(
                    values,
                ) != spec["images"] or values != sorted(
                    set(values),
                ) or used & set(
                    values,
                )):
            raise ValueError("Invalid, duplicate or overlapping image IDs")
        ids[split] = values
        used.update(values)
        reference = ROOT / spec["reference"]
        if not reference.resolve().is_relative_to(ROOT):
            raise ValueError("Reference must be repository-relative")
        if verify_sources and sha256(reference) != spec["reference_sha256"]:
            raise ValueError("Source annotations changed")
    return {**manifest, "image_ids": ids, "manifest_sha256": sha256(manifest_path)}


def provenance(definition: dict) -> dict:
    """Return the compact split identity stored with every model and evaluation.

    Args:
        definition: Validated split manifest.

    Returns:
        Portable name, manifest hash and per-split file hashes.
    """
    return {"name": definition["name"], "manifest_sha256": definition["manifest_sha256"],
            "image_ids_sha256": {s: d["image_ids_sha256"] for s, d in definition["splits"].items()}}


def export_dataset_sets(name: str = DEFAULT_SET, destination: Path | None = None) -> dict:
    """Export fixed caption splits as COCO JSON files in the shared dataset sets.

    Args:
        name: Existing fixed split-set name; image IDs are never resampled.
        destination: Output directory, defaulting to datasets/sets/image_captioning.

    Returns:
        Repository-relative paths, counts, sizes and hashes for exported splits.

    Raises:
        ValueError: Selected annotations or image paths violate the fixed definition.
        FileExistsError: An existing export differs from the current fixed definition.
    """
    definition = load_split_set(name)
    destination = destination or ROOT / "datasets/sets/image_captioning"
    destination.mkdir(parents=True, exist_ok=True)
    report = {}
    for split, selected in definition["image_ids"].items():
        source = ROOT / definition["splits"][split]["reference"]
        selected = set(selected)
        images = []
        for image in iter_coco_json_records(source, "images"):
            if image["id"] not in selected:
                continue
            # Match existing sets: file_name is relative to datasets/, not the JSON.
            path = (source.parent.parent / image["file_name"]).resolve()
            relative = path.relative_to((ROOT / "datasets").resolve()).as_posix()
            images.append({**image, "file_name": relative})
        annotations = [row for row in iter_coco_json_records(
            source,
            'annotations',
        ) if row["image_id"] in selected]
        spec = definition["splits"][split]
        if ({row["id"] for row in images} != selected or len(images) != spec["images"]
                or len(annotations) != spec["captions"]):
            raise ValueError("Export coverage differs from fixed split manifest")
        payload = {"images": images, "annotations": annotations}
        path = destination / f"{name}_{split}.json"
        if path.exists():
            if json.loads(path.read_text()) != payload:
                raise FileExistsError("Existing dataset set differs; refusing to overwrite")
        else:
            # Compact JSON retains all original captions without duplicating images.
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + '\n',
            )
            temporary.replace(path)
        report[split] = {"file": path.relative_to(ROOT).as_posix(), "images": len(images),
                         "captions": len(annotations), "bytes": path.stat().st_size,
                         "sha256": sha256(path)}
    return report
