"""COCO caption 参照・予測の読み込みと、評価対象 ID の厳密な検証。"""

import hashlib
import json
import math
from pathlib import Path
from typing import Iterator


def sha256(path: Path) -> str:
    """ファイルを逐次読みして SHA-256 を計算する。

    Args:
        path: 対象ファイル。

    Returns:
        SHA-256 の十六進文字列。
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_coco_json_records(path: Path, key: str) -> Iterator[dict]:
    """大きい COCO JSON のトップレベル配列をオブジェクト単位で読む。

    Args:
        path: UTF-8 の COCO JSON。
        key: 配列のキー（annotations / categories など）。

    Yields:
        配列に含まれる辞書。

    Raises:
        ValueError: 指定配列がない、または JSON の形式が不正な場合。
    """
    # raw_decode で値ごとに読み進める。caption 内に同名キーがあっても検索しない。
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buffer = ""
        position = 0
        while True:
            buffer = buffer[position:].lstrip(" \r\n\t,{")
            try:
                name, end = decoder.raw_decode(buffer)
                colon = end
                while colon < len(buffer) and buffer[colon].isspace():
                    colon += 1
                if colon >= len(buffer):
                    raise json.JSONDecodeError("Incomplete key", buffer, colon)
                if buffer[colon] != ":":
                    raise ValueError(f"Invalid top-level key in {path}")
                value_start = colon + 1
                while value_start < len(buffer) and buffer[value_start].isspace():
                    value_start += 1
                if value_start >= len(buffer):
                    raise json.JSONDecodeError("Incomplete value", buffer, value_start)
                if name == key:
                    if buffer[value_start] != "[":
                        raise ValueError(f"{key} is not an array")
                    buffer = buffer[value_start + 1:]
                    break
                if buffer[value_start] == "[":
                    # Skip preceding arrays one object at a time (COCO categories follow masks).
                    buffer = buffer[value_start + 1:]
                    while True:
                        buffer = buffer.lstrip(" \r\n\t,")
                        if buffer.startswith("]"):
                            position = 1
                            break
                        try:
                            _, skipped = decoder.raw_decode(buffer)
                        except json.JSONDecodeError:
                            chunk = stream.read(65536)
                            if not chunk:
                                raise ValueError(f"Truncated JSON: {path}") from None
                            buffer += chunk
                            continue
                        buffer = buffer[skipped:]
                    continue
                _, position = decoder.raw_decode(buffer, value_start)
                continue
            except json.JSONDecodeError:
                chunk = stream.read(65536)
                if not chunk:
                    raise ValueError(f"Missing or invalid array {key}: {path}") from None
                buffer += chunk
                position = 0
        while True:
            buffer = buffer.lstrip(" \r\n\t,")
            if buffer.startswith("]"):
                return
            try:
                item, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = stream.read(65536)
                if not chunk:
                    raise ValueError(f"Truncated array {key}: {path}") from None
                buffer += chunk
                continue
            if not isinstance(item, dict):
                raise ValueError(f"Non-object entry in {key}: {path}")
            yield item
            buffer = buffer[end:]


def load_coco_caption_references(path: Path) -> dict[int, list[str]]:
    """COCO の画像ごとの全参照文を読み込む。

    Args:
        path: images と annotations を持つ COCO caption JSON。

    Returns:
        image ID から全参照文への対応。

    Raises:
        ValueError: ID 重複、参照先不正、参照文欠落などがある場合。
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("References must be a COCO JSON object")
    references = {}
    for image in document["images"]:
        image_id = image["id"]
        if type(image_id) is not int or image_id in references:
            raise ValueError(f"Invalid/duplicate reference image ID: {image_id}")
        references[image_id] = []
    annotation_ids = set()
    for annotation in document["annotations"]:
        image_id = annotation["image_id"]
        caption = annotation["caption"]
        annotation_id = annotation["id"]
        if type(image_id) is not int or image_id not in references:
            raise ValueError(f"Unknown reference image ID: {image_id}")
        if annotation_id in annotation_ids:
            raise ValueError(f"Duplicate reference caption ID: {annotation_id}")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Empty/invalid reference caption: {annotation_id}")
        annotation_ids.add(annotation_id)
        references[image_id].append(caption)
    if not references or any(not captions for captions in references.values()):
        raise ValueError("Reference images must each have at least one caption")
    return references


def load_coco_caption_predictions(path: Path) -> dict[int, str]:
    """COCO result 形式の予測を読み、1 画像 1 文を検証する。

    Args:
        path: [{"image_id": int, "caption": str}, ...] の JSON。

    Returns:
        image ID から予測文への対応。空文も欠落扱いにせず保持する。

    Raises:
        ValueError: スキーマ不正・重複 ID・制御文字がある場合。
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, list) or not document:
        raise ValueError("Predictions must be a nonempty COCO result JSON list")
    predictions = {}
    for row in document:
        if not isinstance(row, dict):
            raise ValueError("Each prediction must be an object")
        image_id, caption = row.get("image_id"), row.get("caption")
        if type(image_id) is not int or image_id in predictions:
            raise ValueError(f"Invalid/duplicate prediction image ID: {image_id}")
        if not isinstance(caption, str) or any(ord(c) < 32 and c not in "\n\r\t" for c in caption):
            raise ValueError(f"Invalid prediction caption: {image_id}")
        if "|||" in caption:
            raise ValueError("The METEOR protocol delimiter ||| is not permitted in captions")
        predictions[image_id] = caption
    return predictions


def validate_coco_caption_image_ids(references: dict[int, list[str]], predictions: dict[int, str],
                  image_ids: list[int] | None = None) -> list[int]:
    """欠落・余剰・重複を許さず、明示された評価対象を決める。

    Args:
        references: split 全体の参照文。
        predictions: 予測文。
        image_ids: subset の ID 一覧。None なら split 全体。

    Returns:
        昇順の評価対象 image ID。

    Raises:
        ValueError: 指定 subset または予測の coverage が不正な場合。
    """
    ids = list(references) if image_ids is None else image_ids
    if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Evaluation IDs must be nonempty, unique integers")
    selected = set(ids)
    if not selected <= references.keys():
        raise ValueError("Subset contains unknown reference image IDs")
    missing, extra = selected - predictions.keys(), predictions.keys() - selected
    if missing or extra:
        raise ValueError(
            f'Prediction coverage mismatch: missing={len(missing)}, extra={len(extra)}',
        )
    return sorted(selected)


def save_json(path: Path, data: dict | list) -> None:
    """非有限値を null に変換し、JSON を一時ファイル経由で保存する。

    Args:
        path: 保存先。
        data: JSON 化するデータ。
    """
    def clean(value):
        """入れ子の値を JSON 標準で表現できる値へ変換する。

        Args:
            value: 変換する値。

        Returns:
            NaN / infinity を None に置換した値。
        """
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        clean(data),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def portable(path: Path, root: Path) -> str:
    """Represent artifact locations without recording machine-specific absolute paths.

    Args:
        path: An input or output location.
        root: Repository root for portable relative references.

    Returns:
        Repository-relative path, or basename for explicitly external locations.
    """
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.name
