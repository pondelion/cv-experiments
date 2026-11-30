"""COCO caption datasets with explicit image selection and right-padded sequences."""

from pathlib import Path
import random

from PIL import Image
import torch
from torch.utils.data import Dataset

from .io import iter_coco_json_records
from .tokenizer import Vocabulary, ClipTokenizer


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


class CaptionDataset(Dataset):
    """Decode only selected images and expose all or the first training caption."""

    def __init__(self, annotation: Path, images: dict, captions: dict, transform,
                 vocabulary: Vocabulary | ClipTokenizer, max_length: int = 40,
                 first_only: bool = False):
        """Store portable image references and pre-encode the selected captions.

        Args:
            annotation: Prepared caption annotation file.
            images: Selected image IDs and dataset-relative filenames.
            captions: All reference captions for the selected IDs.
            transform: Deterministic backbone input transform.
            vocabulary: Word or BPE tokenizer selected for this run.
            max_length: Encoded caption limit including BOS/EOS.
            first_only: Use one row per image for inference or explicit memorization checks.
        """
        self.root = annotation.parent.parent
        self.images = images
        self.transform = transform
        self.rows = [(i, vocabulary.encode(text, max_length)) for i, refs in captions.items()
                     for text in (refs[:1] if first_only else refs)]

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
            Image tensor, encoded caption and integer image ID.
        """
        image_id, tokens = self.rows[index]
        return (self.image(image_id),
                torch.tensor(tokens, dtype=torch.long), image_id)


def collate_captions(rows: list[tuple], pad_token_id: int = 0) -> dict:
    """Build a caption batch with CPU metadata and decoded images.

    Args:
        rows: Dataset items containing images, token sequences and IDs.
        pad_token_id: Padding ID selected by the caption tokenizer.

    Returns:
        Padded tokens, unpadded token_ids, image_ids and image tensors.
    """
    images, captions, ids = zip(*rows)
    batch = {"tokens": torch.nn.utils.rnn.pad_sequence(
                 captions, batch_first=True, padding_value=pad_token_id),
             "token_ids": [tokens.tolist() for tokens in captions], "image_ids": list(ids)}
    batch["images"] = torch.stack(images)
    return batch
