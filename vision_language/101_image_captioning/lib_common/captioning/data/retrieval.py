"""Train-only CLIP caption retrieval with explicit split and tokenizer identity."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .. import ROOT
from .io import iter_coco_json_records, sha256
from .splits import load_split_set, provenance
from .tokenizer import PretrainedTokenizer


class CaptionIndex(nn.Module):
    """Keep normalized retrieval vectors outside model checkpoints."""

    def __init__(self, payload: dict):
        """Validate index rows and register nonpersistent search tensors.

        Args:
            payload: Caption records, float embeddings and provenance metadata.

        Raises:
            ValueError: Records, vectors or identifiers are invalid.
        """
        super().__init__()
        self.metadata = payload["metadata"]
        self.records = payload["records"]
        vectors = payload["embeddings"].float()
        ids = [row["annotation_id"] for row in self.records]
        vector_ids = payload.get("embedding_image_ids")
        expected_vectors = len(vector_ids) if vector_ids is not None else len(ids)
        if (vectors.ndim != 2 or len(vectors) != expected_vectors or not ids
                or len(set(ids)) != len(ids) or not torch.isfinite(vectors).all()
                or (vectors.norm(dim=1) == 0).any()
                or any(not row["token_ids"] or any(type(i) is not int or i < 0
                                                  for i in row["token_ids"])
                       for row in self.records)):
            raise ValueError("Invalid caption index rows or embeddings")
        self.image_records = None
        if vector_ids is not None:
            first_caption = {}
            for row in self.records:
                first_caption.setdefault(row["image_id"], row)
            if len(set(vector_ids)) != len(vector_ids) or set(vector_ids) != set(first_caption):
                raise ValueError("Image index must encode every training image exactly once")
            self.image_records = [first_caption[image_id] for image_id in vector_ids]
        self.register_buffer("embeddings", F.normalize(vectors, dim=-1), persistent=False)
        self.register_buffer("image_ids", torch.tensor(vector_ids if vector_ids is not None else
                                                       [r["image_id"] for r in self.records]),
                             persistent=False)

    @classmethod
    def load(cls, path: Path, clip_name: str, tokenizer: dict,
             expected_sha256: str | None = None) -> "CaptionIndex":
        """Require exact current train annotations and matching embedding/token spaces.

        Args:
            path: Repository-relative index file.
            clip_name: Query encoder checkpoint identifier.
            tokenizer: Full LM tokenizer identity.
            expected_sha256: Saved index content hash when restoring a model.

        Returns:
            Validated train-only index.

        Raises:
            ValueError: Index provenance, rows or content hash differs.
        """
        path = ROOT / path
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Caption index must be repository-relative")
        if expected_sha256 is not None and sha256(path) != expected_sha256:
            raise ValueError("Caption index hash differs from the checkpoint")
        index = cls(torch.load(path, map_location="cpu", weights_only=True))
        metadata = index.metadata
        definition = load_split_set(metadata["split_set"]["name"])
        if (metadata.get("version") != 1 or metadata["split_set"] != provenance(definition)
                or metadata["clip_name"] != clip_name or metadata["tokenizer"] != tokenizer):
            raise ValueError("Caption index split, CLIP or tokenizer mismatch")
        rows = training_records(definition)
        expected = {r["id"]: r for r in rows}
        if len(expected) != len(index.records):
            raise ValueError("Caption index must contain all and only train annotations")
        for row in index.records:
            source = expected.get(row["annotation_id"])
            if source is None or source["image_id"] != row["image_id"] or source["caption"] != row["caption"]:
                raise ValueError("Caption index contains a non-training or changed annotation")
        return index

    @torch.no_grad()
    def search_records(self, queries: torch.Tensor, count: int,
                       image_ids: list[int] | torch.Tensor | None = None) -> list[list[dict]]:
        """Return the same ranked captions to both text and visual prompt builders.

        Args:
            queries: CLIP image embeddings B,D.
            count: Number of caption neighbors.
            image_ids: Query identities excluded from all candidate captions.

        Returns:
            Ranked caption records, including their original text and native LM IDs.

        Raises:
            ValueError: Search dimensions or eligible candidate counts are invalid.
        """
        if count < 1 or queries.shape[-1] != self.embeddings.shape[-1]:
            raise ValueError("Invalid retrieval count or CLIP embedding width")
        scores = F.normalize(queries.float(), dim=-1) @ self.embeddings.T
        if image_ids is not None:
            ids = torch.as_tensor(image_ids, device=scores.device)
            if ids.shape != (len(queries),):
                raise ValueError("Provide one image ID per retrieval query")
            scores.masked_fill_(ids[:, None] == self.image_ids[None, :], -torch.inf)
        if count > scores.shape[1] or (torch.isfinite(scores).sum(dim=1) < count).any():
            raise ValueError("Not enough retrieval candidates after same-image exclusion")
        neighbors = scores.topk(count, dim=-1).indices.cpu().tolist()
        records = self.image_records if self.image_records is not None else self.records
        return [[records[i] for i in group] for group in neighbors]

    def search(self, queries: torch.Tensor, count: int,
               image_ids: list[int] | torch.Tensor | None = None) -> list[list[list[int]]]:
        """Return native LM tokens through the existing D0 retrieval interface.

        Args:
            queries: CLIP image embeddings B,D.
            count: Number of caption neighbors.
            image_ids: Optional query image IDs for self-caption exclusion.

        Returns:
            Ranked native LM caption token sequences for each query.
        """
        return [[row["token_ids"] for row in group]
                for group in self.search_records(queries, count, image_ids)]


def training_records(definition: dict) -> list[dict]:
    """Select annotations using the shared training image IDs.

    Args:
        definition: Validated fixed split definition.

    Returns:
        All train captions ordered by annotation ID.
    """
    selected = set(definition["image_ids"]["train"])
    return sorted((r for r in iter_coco_json_records(
        ROOT / definition["splits"]["train"]["reference"], "annotations")
        if r["image_id"] in selected), key=lambda r: r["id"])


@torch.no_grad()
def build_caption_index(args) -> None:
    """Encode train text once with standard CLIP and save one reusable index.

    Args:
        args: CLI output, split, CLIP, LM, batch size and bounded device settings.

    Raises:
        FileExistsError: Destination already exists.
        ValueError: Destination is outside this task or batch size is invalid.
    """
    if getattr(args, "embedding_modality", "text") == "image":
        build_image_caption_index(args)
        return
    from transformers import AutoTokenizer, CLIPTextModelWithProjection
    from vision_language.lib_common.runtime import configure_device, log_event

    destination = (ROOT / args.output).resolve()
    task = ROOT / "vision_language/101_image_captioning"
    if not destination.is_relative_to(task) or args.batch_size < 1:
        raise ValueError("Save the index under image captioning with a positive batch size")
    if destination.exists():
        raise FileExistsError("Caption index already exists; reuse it or choose another output")
    definition = load_split_set(args.split_set)
    records = training_records(definition)
    lm_tokenizer = PretrainedTokenizer(args.lm_name)
    clip_tokenizer = AutoTokenizer.from_pretrained(args.clip_name)
    device, _ = configure_device(args.device, args.max_vram_gib, args.reserve_free_gib,
                                 args.cpu_threads)
    encoder = CLIPTextModelWithProjection.from_pretrained(args.clip_name).to(device).eval()
    vectors, rows = [], []
    for start in range(0, len(records), args.batch_size):
        batch = records[start:start + args.batch_size]
        text = [r["caption"] for r in batch]
        inputs = clip_tokenizer(text, padding=True, truncation=True,
                                max_length=encoder.config.max_position_embeddings,
                                return_tensors="pt").to(device)
        vectors.append(F.normalize(encoder(**inputs).text_embeds.float(), dim=-1).cpu())
        rows.extend({"annotation_id": r["id"], "image_id": r["image_id"], "caption": r["caption"],
                     "token_ids": lm_tokenizer.backend.encode(r["caption"], add_special_tokens=False)}
                    for r in batch)
        if start // args.batch_size % 100 == 0:
            log_event({"event": "caption_index_progress", "captions": min(start + len(batch), len(records)),
                       "total": len(records)})
    payload = {"metadata": {"version": 1, "split_set": provenance(definition),
                            "clip_name": args.clip_name, "tokenizer": lm_tokenizer.configuration},
               "records": rows, "embeddings": torch.cat(vectors).half()}
    CaptionIndex(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    log_event({"event": "caption_index_saved", "captions": len(rows),
               "output": destination.relative_to(ROOT).as_posix(), "bytes": destination.stat().st_size})


@torch.no_grad()
def build_image_caption_index(args) -> None:
    """Build an image-only CLIP index linked to training captions, without a text encoder.

    Args:
        args: Output, fixed split, image encoder, tokenizer and bounded device settings.

    Raises:
        ValueError: The destination or image set is invalid.
        FileExistsError: The index already exists.
    """
    from functools import partial
    from torch.utils.data import DataLoader
    from .dataset import CaptionDataset, collate_captions, load_coco_caption_split
    from ..models.blocks.backbone.clip_backbone import CLIPBackbone
    from vision_language.lib_common.runtime import configure_device, precision_context, log_event

    destination = (ROOT / args.output).resolve()
    if not destination.is_relative_to(ROOT / "vision_language/101_image_captioning") or args.batch_size < 1:
        raise ValueError("Save the index under image captioning with a positive batch size")
    if destination.exists():
        raise FileExistsError("Caption index already exists; reuse it")
    definition = load_split_set(args.split_set)
    tokenizer = PretrainedTokenizer(args.lm_name)
    device, _ = configure_device(args.device, args.max_vram_gib, args.reserve_free_gib,
                                 args.cpu_threads)
    encoder = CLIPBackbone(args.clip_name, args.image_size).to(device).eval()
    reference = ROOT / definition["splits"]["train"]["reference"]
    images, captions = load_coco_caption_split(reference, image_ids=definition["image_ids"]["train"])
    dataset = CaptionDataset(reference, images, captions, encoder.transform, tokenizer, 40, first_only=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.image_workers,
                        collate_fn=partial(collate_captions, pad_token_id=tokenizer.pad_token_id),
                        pin_memory=device.type == "cuda",
                        multiprocessing_context="spawn" if args.image_workers else None)
    vectors, image_ids = [], []
    log_event({"event": "image_caption_index_preparation_started", "images": len(dataset),
               "output": destination.relative_to(ROOT).as_posix()})
    for batch in loader:
        with precision_context(device):
            _, embeddings = encoder.encode_images(batch["images"].to(device, non_blocking=True))
        vectors.append(F.normalize(embeddings.float(), dim=-1).cpu().half())
        image_ids.extend(batch["image_ids"])
    records = [{"annotation_id": row["id"], "image_id": row["image_id"], "caption": row["caption"],
                "token_ids": tokenizer.backend.encode(row["caption"], add_special_tokens=False)}
               for row in training_records(definition)]
    payload = {"metadata": {"version": 1, "split_set": provenance(definition),
                             "clip_name": args.clip_name, "tokenizer": tokenizer.configuration,
                             "embedding_modality": "image", "image_size": args.image_size,
                             "caption_selection": "first annotation per retrieved image"},
               "records": records, "embedding_image_ids": image_ids, "embeddings": torch.cat(vectors)}
    CaptionIndex(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    log_event({"event": "image_caption_index_saved", "images": len(image_ids), "captions": len(records),
               "output": destination.relative_to(ROOT).as_posix(), "bytes": destination.stat().st_size})
