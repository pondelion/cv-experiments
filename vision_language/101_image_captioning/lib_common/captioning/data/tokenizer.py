"""Train-only word vocabulary and the standard pretrained CLIP BPE tokenizer."""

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

    pad_token_id = 0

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


class PretrainedTokenizer:
    """Adapt a standard pretrained tokenizer without fitting a COCO vocabulary."""

    tokenizer_type = "hf"

    def __init__(self, name: str):
        """Load assets through the default cache and separate padding from EOS.

        Args:
            name: Pretrained tokenizer repository.

        Raises:
            ValueError: The tokenizer has no BOS/EOS tokens.
        """
        from transformers import AutoTokenizer, CLIPTokenizer

        constructor = CLIPTokenizer if self.tokenizer_type == "clip" else AutoTokenizer
        self.backend = constructor.from_pretrained(name)
        base_size = len(self.backend)
        if self.backend.bos_token_id is None or self.backend.eos_token_id is None:
            raise ValueError("The caption tokenizer must define BOS and EOS")
        # EOS must remain a loss target even for tokenizers that alias EOS/PAD.
        if self.backend.pad_token_id in (None, self.backend.bos_token_id, self.backend.eos_token_id):
            self.backend.add_special_tokens({"pad_token": "<|pad|>"})
        self.pad_token_id = self.backend.pad_token_id
        self.special_token_ids = {"pad_token_id": self.pad_token_id,
                                  "bos_token_id": self.backend.bos_token_id,
                                  "eos_token_id": self.backend.eos_token_id}
        self.tokens = self.backend.convert_ids_to_tokens(list(range(len(self.backend))))
        self.configuration = {"type": self.tokenizer_type, "name": name,
                              "base_vocabulary_size": base_size,
                              "special_token_ids": self.special_token_ids}

    def encode(self, caption: str, max_length: int) -> list[int]:
        """Encode caption text with explicit BOS and a final EOS.

        Args:
            caption: Original caption.
            max_length: Maximum token count including BOS/EOS.

        Returns:
            Caption IDs without frequency-based vocabulary filtering.

        Raises:
            ValueError: The length cannot accommodate BOS/EOS.
        """
        if max_length < 2:
            raise ValueError("max_length must include BOS and EOS")
        pieces = (self.backend.encode(caption, add_special_tokens=False,
                                      truncation=True, max_length=max_length - 2)
                  if max_length > 2 else [])
        return [self.special_token_ids["bos_token_id"], *pieces,
                self.special_token_ids["eos_token_id"]]

    def decode(self, ids: list[int]) -> str:
        """Decode through EOS, allowing LM tokenizers to share BOS and EOS.

        Args:
            ids: Generated token IDs, optionally including BOS/padding.

        Returns:
            Caption text without special tokens.
        """
        if ids and ids[0] == self.special_token_ids["bos_token_id"]:
            ids = ids[1:]
        eos = self.special_token_ids["eos_token_id"]
        if eos in ids:
            ids = ids[:ids.index(eos)]
        return self.backend.decode(ids, skip_special_tokens=True).strip()

    def save(self, path: Path) -> None:
        """Save portable vocabulary/settings without duplicating tokenizer assets.

        Args:
            path: Destination JSON.
        """
        save_json(path, {"tokens": self.tokens, "tokenizer": self.configuration})


class ClipTokenizer(PretrainedTokenizer):
    """Preserve the standard CLIP BPE encoding and append only dedicated PAD."""

    tokenizer_type = "clip"

    def __init__(self, name: str = "openai/clip-vit-base-patch16"):
        """Load the standard CLIP tokenizer.

        Args:
            name: Pretrained CLIP tokenizer repository.
        """
        super().__init__(name)

    def encode(self, caption: str, max_length: int) -> list[int]:
        """Keep the standard CLIP normalization and special-token insertion.

        Args:
            caption: Original caption.
            max_length: Maximum token count including BOS/EOS.

        Returns:
            Standard CLIP BPE token IDs.

        Raises:
            ValueError: The length cannot accommodate BOS/EOS.
        """
        if max_length < 2:
            raise ValueError("max_length must include BOS and EOS")
        return self.backend.encode(caption, truncation=True, max_length=max_length)


def tokenizer_from_metadata(metadata: dict) -> Vocabulary | ClipTokenizer | PretrainedTokenizer:
    """Restore the tokenizer selected by a current or legacy checkpoint.

    Args:
        metadata: Checkpoint metadata with vocabulary and optional tokenizer settings.

    Returns:
        The original word vocabulary or the standard CLIP BPE tokenizer.

    Raises:
        ValueError: The pretrained tokenizer no longer matches its saved configuration.
    """
    specification = metadata.get("tokenizer")
    if specification is None:
        return Vocabulary(metadata["vocabulary"])
    if specification["type"] not in ("clip", "hf"):
        raise ValueError("Unsupported checkpoint tokenizer")
    constructor = ClipTokenizer if specification["type"] == "clip" else PretrainedTokenizer
    tokenizer = constructor(specification["name"])
    if tokenizer.configuration != specification or tokenizer.tokens != metadata["vocabulary"]:
        raise ValueError("Pretrained tokenizer differs from the saved checkpoint")
    return tokenizer
