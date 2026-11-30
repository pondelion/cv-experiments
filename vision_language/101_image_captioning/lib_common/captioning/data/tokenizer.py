"""Deterministic train-only word vocabulary for custom caption decoders."""

from collections import Counter
from pathlib import Path
import re
from typing import Iterable

from .io import iter_coco_json_records, save_json


SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]


def words(text: str) -> list[str]:
    """Split lowercase English words, numbers and punctuation.

    Args:
        text: Original caption.

    Returns:
        Token strings. This training tokenizer is distinct from evaluation PTBTokenizer.
    """
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]", text.lower())


class Vocabulary:
    """A caption vocabulary with fixed PAD/BOS/EOS/UNK IDs 0/1/2/3."""

    def __init__(self, tokens: list[str]):
        """Validate and index a serialized vocabulary.

        Args:
            tokens: Unique tokens beginning with the four reserved tokens.

        Raises:
            ValueError: The reserved prefix or token uniqueness is invalid.
        """
        if tokens[:4] != SPECIAL or len(set(tokens)) != len(tokens):
            raise ValueError("Invalid vocabulary")
        self.tokens = tokens
        self.indices = {token: i for i, token in enumerate(tokens)}

    @classmethod
    def build(cls, captions: Iterable[str], max_size: int = 10000,
              min_count: int = 5) -> "Vocabulary":
        """Build deterministic frequency-sorted tokens from training captions only.

        Args:
            captions: Training captions; callers must exclude val/test.
            max_size: Vocabulary cap including reserved tokens.
            min_count: Minimum frequency for a regular token.

        Returns:
            Fitted vocabulary, using lexical ordering to break frequency ties.

        Raises:
            ValueError: Vocabulary limits are invalid.
        """
        if max_size < 5 or min_count < 1:
            raise ValueError("Invalid vocabulary limits")
        counts = Counter(token for caption in captions for token in words(caption))
        ordered = sorted((w for w, n in counts.items() if n >= min_count and w not in SPECIAL),
                         key=lambda w: (-counts[w], w))
        return cls(SPECIAL + ordered[:max_size - 4])

    @classmethod
    def from_training_file(cls, path: Path, max_size: int = 10000,
                           min_count: int = 5, image_ids: list[int] | None = None) -> "Vocabulary":
        """Stream the training annotation file to fit the vocabulary.

        Args:
            path: Karpathy training caption annotations.
            max_size: Vocabulary cap including reserved tokens.
            min_count: Minimum token frequency.

            image_ids: Restrict fitting to the fixed training split IDs.

        Returns:
            Training-only vocabulary.
        """
        selected = set(image_ids) if image_ids is not None else None
        return cls.build((row["caption"] for row in iter_coco_json_records(path, "annotations")
                          if selected is None or row["image_id"] in selected), max_size, min_count)

    def encode(self, caption: str, max_length: int) -> list[int]:
        """Encode a caption, always retaining BOS and a final EOS.

        Args:
            caption: Original text.
            max_length: Maximum token length including BOS/EOS.

        Returns:
            Token IDs with unknown words mapped to UNK.

        Raises:
            ValueError: The length cannot accommodate BOS and EOS.
        """
        if max_length < 2:
            raise ValueError("max_length must include BOS and EOS")
        return [1] + [self.indices.get(w, 3) for w in words(caption)[:max_length - 2]] + [2]

    def decode(self, ids: list[int]) -> str:
        """Decode tokens up to EOS, omitting PAD/BOS and restoring punctuation.

        Args:
            ids: Generated token IDs, optionally including BOS and PAD.

        Returns:
            Caption text; UNK is retained explicitly rather than silently removed.
        """
        result = []
        for i in ids:
            if i == 2:
                break
            if i not in (0, 1):
                result.append(self.tokens[i])
        return re.sub(r"\s+([.,!?;:])", r"\1", " ".join(result))

    def save(self, path: Path) -> None:
        """Save a portable vocabulary without machine-specific file paths.

        Args:
            path: Destination JSON.
        """
        save_json(path, {"tokens": self.tokens, "special_ids": dict(zip(SPECIAL, range(4))),
                         "tokenizer": "lowercase English regex words/numbers/punctuation v1"})
