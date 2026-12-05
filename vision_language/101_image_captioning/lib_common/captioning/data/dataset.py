"""COCO caption datasets with explicit image selection and right-padded sequences."""

import json
from pathlib import Path
import random

from PIL import Image
import torch
from torch.utils.data import Dataset

from .io import iter_coco_json_records, sha256
from .splits import provenance
from .tokenizer import Vocabulary, PretrainedTokenizer


def load_coco_caption_split(annotation: Path, limit: int = 0, seed: int = 42,
               image_ids: list[int] | None = None) -> tuple[dict, dict]:
    """Read a deterministic image subset and every reference caption for its IDs.

    Args:
        annotation: Prepared COCO caption JSON with dataset-relative image paths.
        limit: Selected image count; zero selects all images.
        seed: Seed for diagnostic subset selection.
        image_ids: Exact IDs from a shared split manifest; no resampling is allowed.

    Returns:
        Image ID to relative filename, and image ID to all reference captions.

    Raises:
        ValueError: The requested subset or annotation coverage is invalid.
    """
    images = {r["id"]: r["file_name"] for r in iter_coco_json_records(annotation, "images")}
    if limit < 0 or limit > len(images):
        raise ValueError("Image limit exceeds split size")
    ids = sorted(images)
    if image_ids is not None:
        if (limit or not image_ids or any(type(i) is not int for i in image_ids)
                or len(set(image_ids)) != len(image_ids) or not set(image_ids) <= images.keys()):
            raise ValueError("Fixed split IDs are invalid or mixed with random sampling")
        ids = sorted(image_ids)
    elif limit:
        ids = sorted(random.Random(seed).sample(ids, limit))
    images = {i: images[i] for i in ids}
    captions = {i: [] for i in ids}
    for row in iter_coco_json_records(annotation, "annotations"):
        if row["image_id"] in captions:
            captions[row["image_id"]].append(row["caption"])
    if not captions or any(not values for values in captions.values()):
        raise ValueError("Some selected images have no reference captions")
    return images, captions


def build_refinement_pairs(annotation: Path, predictions: list[dict],
                           definition: dict, source: dict) -> dict:
    """Associate image-only drafts with every training annotation, without copying targets.

    Args:
        annotation: COCO training annotations used only for image/annotation IDs.
        predictions: One independently generated caption per fixed training image.
        definition: Common train/val/test split manifest.
        source: Generation method and checkpoint provenance.

    Returns:
        Annotation-aligned refinement document containing training images only.

    Raises:
        ValueError: Drafts are missing, duplicated, empty or outside the training split.
    """
    drafts = {row["image_id"]: row["caption"] for row in predictions}
    selected = set(definition["image_ids"]["train"])
    if (len(drafts) != len(predictions) or set(drafts) != selected
            or any(not isinstance(text, str) or not text.strip() for text in drafts.values())):
        raise ValueError("Drafts must cover every training image exactly once with nonempty text")
    pairs = [{"annotation_id": row["id"], "image_id": row["image_id"],
              "initial_caption": drafts[row["image_id"]]}
             for row in iter_coco_json_records(annotation, "annotations")
             if row["image_id"] in selected]
    return {"schema_version": 1, "split_set": provenance(definition),
            "source": source, "pairs": pairs}


def load_refinement_pairs(path: Path, definition: dict) -> tuple[dict, dict]:
    """Validate external pseudo-initial captions against the fixed training split.

    Args:
        path: JSON containing split_set, source and annotation-indexed pairs.
        definition: Validated common split-set manifest.

    Returns:
        Annotation-ID-indexed pairs and portable source provenance.

    Raises:
        ValueError: The split, source, IDs or pseudo-initial text is invalid.
    """
    document = json.loads(path.read_text())
    if document.get("schema_version") != 1 or document.get("split_set") != provenance(definition):
        raise ValueError("Refinement pairs must use the exact common split set")
    source = document.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("method"), str) or not source["method"].strip():
        raise ValueError("Refinement pairs must record their generation source/method")
    allowed = set(definition["image_ids"]["train"])
    pairs = {}
    rows = document.get("pairs")
    if not isinstance(rows, list):
        raise ValueError("Refinement pairs must be a list")
    for pair in rows:
        if not isinstance(pair, dict) or not {"annotation_id", "image_id"} <= pair.keys():
            raise ValueError("Refinement pair must contain annotation_id and image_id")
        annotation_id, image_id = pair["annotation_id"], pair["image_id"]
        if (type(annotation_id) is not int or annotation_id in pairs
                or type(image_id) is not int or image_id not in allowed
                or not isinstance(pair.get("initial_caption"), str) or not pair["initial_caption"].strip()):
            raise ValueError("Invalid/duplicate annotation ID, non-train image or empty initial caption")
        pairs[annotation_id] = pair
    if not pairs:
        raise ValueError("Refinement pairs cannot be empty")
    expected = definition["splits"]["train"].get("captions")
    if expected is not None and len(pairs) != expected:
        raise ValueError("Refinement pairs must cover all fixed train captions")
    return pairs, {"file": path.name, "sha256": sha256(path), "source": source, "pairs": len(pairs)}


class CaptionDataset(Dataset):
    """Decode only selected images and expose all or the first training caption."""

    def __init__(self, annotation: Path, images: dict, captions: dict, transform,
                 vocabulary: Vocabulary | PretrainedTokenizer, max_length: int = 40,
                 first_only: bool = False, initial_captions: dict | None = None):
        """Store portable image references and pre-encode the selected captions.

        Args:
            annotation: Prepared caption annotation file.
            images: Selected image IDs and dataset-relative filenames.
            captions: All reference captions for the selected IDs.
            transform: Deterministic backbone input transform.
            vocabulary: Word or BPE tokenizer selected for this run.
            max_length: Encoded caption limit including BOS/EOS.
            first_only: Use one row per image for inference or explicit memorization checks.
            initial_captions: Optional annotation-ID-indexed pseudo-initial captions for training.

        Raises:
            ValueError: Drafts are incomplete, misaligned or used for evaluation.
        """
        self.root = annotation.parent.parent
        self.images = images
        self.transform = transform
        self.initial_tokens = None
        if initial_captions is None:
            self.rows = [(i, vocabulary.encode(text, max_length)) for i, refs in captions.items()
                         for text in (refs[:1] if first_only else refs)]
        else:
            if first_only:
                raise ValueError("Pseudo-initial captions are training inputs, not evaluation references")
            self.rows, self.initial_tokens = [], []
            seen = set()
            for row in iter_coco_json_records(annotation, "annotations"):
                if row["image_id"] not in images:
                    continue
                annotation_id = row["id"]
                if annotation_id in seen or annotation_id not in initial_captions:
                    raise ValueError("Pseudo-initial captions must cover every training annotation exactly once")
                pair = initial_captions[annotation_id]
                if pair["image_id"] != row["image_id"]:
                    raise ValueError("Pseudo-initial caption belongs to a different image")
                seen.add(annotation_id)
                self.rows.append((row["image_id"], vocabulary.encode(row["caption"], max_length)))
                self.initial_tokens.append(vocabulary.encode(pair["initial_caption"], max_length))
            if seen != set(initial_captions):
                raise ValueError("Pseudo-initial captions contain extra/non-training annotation IDs")

    def __len__(self) -> int:
        """Return the number of image-caption pairs.

        Returns:
            Selected training pairs.
        """
        return len(self.rows)

    def image(self, image_id: int) -> torch.Tensor:
        """Read one image and apply the backbone's normalization and resize.

        Args:
            image_id: An ID selected for this dataset.

        Returns:
            Float tensor with shape C,H,W.
        """
        with Image.open(self.root / self.images[image_id]) as image:
            return self.transform(image.convert("RGB"))

    def __getitem__(self, index: int) -> tuple:
        """Return a decoded image, caption IDs and image ID.

        Args:
            index: Index of an image-caption pair.

        Returns:
            Image tensor, target IDs and image ID, plus optional initial-caption IDs.
        """
        image_id, tokens = self.rows[index]
        row = (self.image(image_id), torch.tensor(tokens, dtype=torch.long), image_id)
        if self.initial_tokens is not None:
            row += (torch.tensor(self.initial_tokens[index], dtype=torch.long),)
        return row


def collate_captions(rows: list[tuple], pad_token_id: int = 0) -> dict:
    """Build a caption batch with CPU metadata and decoded images.

    Args:
        rows: Dataset items containing images, token sequences and IDs.
        pad_token_id: Padding ID selected by the caption tokenizer.

    Returns:
        Padded targets, unpadded token_ids, image_ids and image tensors, with
        separately padded initial_tokens for refinement batches.

    Raises:
        ValueError: Rows mix incompatible caption formats.
    """
    if not rows or len({len(row) for row in rows}) != 1 or len(rows[0]) not in (3, 4):
        raise ValueError("Caption batches must consistently contain images, targets and optional drafts")
    images, captions, ids = zip(*(row[:3] for row in rows))
    batch = {"tokens": torch.nn.utils.rnn.pad_sequence(
                 captions, batch_first=True, padding_value=pad_token_id),
             "token_ids": [tokens.tolist() for tokens in captions], "image_ids": list(ids)}
    batch["images"] = torch.stack(images)
    if len(rows[0]) == 4:
        batch["initial_tokens"] = torch.nn.utils.rnn.pad_sequence(
            [row[3] for row in rows], batch_first=True, padding_value=pad_token_id,
        )
    return batch
