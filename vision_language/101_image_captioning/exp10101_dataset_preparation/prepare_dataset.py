"""Prepare COCO Captions Karpathy splits using existing COCO 2017 images.

Only Python's standard library is required. Images are neither copied nor decoded.
"""

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
import tempfile
import urllib.request


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib_common"))

from captioning.data.io import iter_coco_json_records


REPO = "peteanderson80/Up-Down-Captioner"
SPLIT_COMMIT = "0b4e8e5e34953bac5f32368503a68be8a84b6866"
SIZES = {"train": 113287, "val": 5000, "test": 5000}


def digest(path):
    """Compute a file's SHA-256 using bounded memory.

    Args:
        path: Input file path.

    Returns:
        Hexadecimal SHA-256 digest."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, limit):
    """Fetch a resource with a strict response size limit.

    Args:
        url: Resource URL.
        limit: Maximum response bytes.

    Returns:
        Downloaded bytes.

    Raises:
        ValueError: The response exceeds the size limit."""
    request = urllib.request.Request(url, headers={"User-Agent": "cv-experiments"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Response exceeds limit: {url}")
    return data


def download(output):
    """Download the pinned Karpathy split lists without overwriting files.

    Args:
        output: Dataset directory containing the splits subdirectory.

    Raises:
        FileExistsError: Split files already exist.
        ValueError: A downloaded split has an unexpected image count."""
    target = output / "splits"
    target.mkdir(parents=True, exist_ok=True)
    paths = [target / f"karpathy_{split}_images.txt" for split in SIZES]
    if any(p.exists() for p in paths) or (target / "source.json").exists():
        raise FileExistsError("Split files already exist; refusing to overwrite")
    commit = SPLIT_COMMIT
    files = []
    # Complete and validate all downloads before writing them.
    payloads = []
    for split, path in zip(SIZES, paths):
        url = f"https://raw.githubusercontent.com/{REPO}/{commit}/data/coco_splits/{path.name}"
        data = fetch(url, 8 * 1024 * 1024)
        if len(data.decode("utf-8").splitlines()) != SIZES[split]:
            raise ValueError(f"Unexpected split size: {split}")
        payloads.append((path, data))
        files.append({"file": path.name, "url": url, "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest()})
    for path, data in payloads:
        path.write_bytes(data)
    (target / "source.json").write_text(json.dumps(
        {"repository": REPO, "commit": commit, "files": files}, indent=2) + "\n")
    print(json.dumps({"downloaded_bytes": sum(x["bytes"] for x in files),
                      "commit": commit}, indent=2))


def prepare(coco, output):
    """Build split annotations referencing existing COCO images.

    Args:
        coco: COCO directory containing images and caption annotations.
        output: Dataset directory containing downloaded split lists.

    Raises:
        FileExistsError: Prepared annotations already exist.
        FileNotFoundError: A required image filename is absent.
        ValueError: Checksums, IDs, split sizes or caption counts differ."""
    final = output / "annotations"
    if final.exists() or (output / "validation.json").exists():
        raise FileExistsError("Prepared annotations already exist; refusing to overwrite")
    provenance = json.loads((output / "splits/source.json").read_text())
    for item in provenance["files"]:
        path = output / "splits" / item["file"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Split checksum mismatch: {path}")
    assignment = {}
    split_ids = {}
    for split, expected in SIZES.items():
        ids = []
        for line in (output / "splits" / f"karpathy_{split}_images.txt").read_text().splitlines():
            original_name, raw_id = line.split()
            image_id = int(raw_id)
            if int(Path(original_name).stem.rsplit("_", 1)[-1]) != image_id:
                raise ValueError(f"Filename/ID mismatch: {line}")
            if image_id in assignment:
                raise ValueError(f"Duplicate/overlapping image ID: {image_id}")
            assignment[image_id] = split
            ids.append(image_id)
        if len(ids) != expected:
            raise ValueError(f"Unexpected size for {split}")
        split_ids[split] = ids
    images = {}
    source_files = []
    for source_split in ("train2017", "val2017"):
        annotation = coco / "annotations" / f"captions_{source_split}.json"
        source_files.append({"file": os.path.relpath(annotation, output),
                             "bytes": annotation.stat().st_size, "sha256": digest(annotation)})
        with os.scandir(coco / source_split) as entries:
            available = {entry.name for entry in entries if entry.name.endswith(".jpg")}
        for image in iter_coco_json_records(annotation, "images"):
            image_id = image["id"]
            if image_id in images:
                raise ValueError(f"Duplicate source image: {image_id}")
            if image["file_name"] not in available:
                raise FileNotFoundError(image["file_name"])
            image["file_name"] = os.path.relpath(coco / source_split / image["file_name"], output)
            images[image_id] = image
    if set(images) != set(assignment):
        raise ValueError("COCO and Karpathy split image IDs differ")
    counts = collections.Counter()
    caption_ids = set()
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as staging:
        stage = Path(staging)
        streams = {}
        first = {split: True for split in SIZES}
        try:
            for split in SIZES:
                stream = (stage / f"captions_{split}.json").open("w")
                streams[split] = stream
                stream.write('{"info":')
                json.dump({"description": "COCO Captions, Karpathy split", "split": split,
                           "image_root": "..", "split_source_commit": provenance["commit"]}, stream)
                stream.write(',"images": ')
                json.dump([images[i] for i in split_ids[split]], stream, ensure_ascii=False)
                stream.write(',"annotations": [')
            for source_split in ("train2017", "val2017"):
                annotation = coco / "annotations" / f"captions_{source_split}.json"
                for item in iter_coco_json_records(annotation, "annotations"):
                    if item["id"] in caption_ids:
                        raise ValueError(f"Duplicate caption ID: {item['id']}")
                    caption_ids.add(item["id"])
                    image_id = item["image_id"]
                    split = assignment[image_id]
                    stream = streams[split]
                    if not first[split]:
                        stream.write(",")
                    first[split] = False
                    json.dump(item, stream, ensure_ascii=False)
                    counts[image_id] += 1
            for stream in streams.values():
                stream.write("]}\n")
        finally:
            for stream in streams.values():
                stream.close()
        if set(counts) != set(images):
            raise ValueError("Some images have no captions")
        report = {"splits": {}, "source_annotations": source_files,
                  "split_source": provenance, "image_root_relative_to_annotation": "..",
                  "missing_image_filenames": 0, "overlapping_image_ids": 0,
                  "duplicate_caption_ids": 0, "image_content_integrity": "not_checked"}
        for split in SIZES:
            path = stage / f"captions_{split}.json"
            # A bounded sequential readback validates the actual output JSON and exact ID sets.
            expected_ids = set(split_ids[split])
            output_ids = {x["id"] for x in iter_coco_json_records(path, "images")}
            if output_ids != expected_ids:
                raise ValueError("Output image IDs differ")
            expected_captions = sum(counts[i] for i in expected_ids)
            actual_captions = 0
            for item in iter_coco_json_records(path, "annotations"):
                if item["image_id"] not in expected_ids:
                    raise ValueError("Output caption belongs to another split")
                actual_captions += 1
            if actual_captions != expected_captions:
                raise ValueError("Output caption count differs")
            report["splits"][split] = {"images": len(expected_ids), "captions": expected_captions,
                "captions_per_image": dict(collections.Counter(counts[i] for i in expected_ids)),
                "annotation_bytes": path.stat().st_size, "annotation_sha256": digest(path)}
        stage.rename(final)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = Path(__file__).resolve().parents[3] / "datasets"
    parser.add_argument("--coco-root", type=Path, default=datasets / "coco")
    parser.add_argument("--output", type=Path, default=datasets / "coco_caption_karpathy")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument(
        '--build-split-set',
        action='store_true',
        help='Build the fixed comparison split set',
    )
    parser.add_argument("--analyze-split-sizes", action="store_true")
    parser.add_argument(
        '--export-dataset-sets',
        action='store_true',
        help='Export fixed split COCO JSON files to datasets/sets/image_captioning',
    )
    args = parser.parse_args()
    if args.export_dataset_sets:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from captioning.data.splits import export_dataset_sets
        print(json.dumps(export_dataset_sets(), indent=2))
    elif args.analyze_split_sizes:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from captioning.data.planning import analyze_split_sizes
        analyze_split_sizes()
    elif args.build_split_set:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from captioning.data.splits import build_split_set
        print(json.dumps(build_split_set(args.output), indent=2))
    elif args.download_only:
        download(args.output)
    else:
        prepare(args.coco_root.resolve(), args.output.resolve())
