"""Captioning の共通評価 API。入力検証後に公式 scorer と CHAIR を実行する。"""

import hashlib
import json
import math
from pathlib import Path
import time

from . import backends
from .chair import ObjectNormalizer, compute as compute_chair, ground_truth
from ..data.io import (
    load_coco_caption_predictions,
    load_coco_caption_references,
    save_json,
    validate_coco_caption_image_ids,
    sha256,
)


METRICS = ("bleu", "meteor", "rouge", "cider", "spice", "chair")


def evaluate_captions(reference_path: Path, prediction_path: Path, *,
                      metrics: tuple[str, ...] = METRICS, image_ids: list[int] | None = None,
                      instance_paths: list[Path] | None = None,
                      cache_dir: Path = backends.DEFAULT_CACHE, timeout: float = 600,
                      java_heap_mb: int = 2048) -> dict:
    """保存された caption 予測を、指定 split の全参照文で評価する。

    Args:
        reference_path: COCO caption 正解 JSON。
        prediction_path: COCO result 形式の予測 JSON。
        metrics: 指標の列挙。省略時は全標準指標と CHAIR。
        image_ids: 明示された subset。None なら全画像の予測を要求する。
        instance_paths: CHAIR 用の公式 COCO instance JSON。
        cache_dir: 辞書・一時ファイル・正解物体集合のキャッシュ配置。
        timeout: 各 Java scorer の上限秒数。
        java_heap_mb: METEOR / SPICE の JVM heap 上限（MiB）。

    Returns:
        raw・100 倍表示の corpus score、coverage、実装情報、画像別スコア。

    Raises:
        ValueError: 指標名・coverage・予測形式・実行設定が不正な場合。
        RuntimeError: scorer の失敗・無効な出力がある場合。
    """
    if not metrics or len(set(metrics)) != len(metrics) or set(metrics) - set(METRICS):
        raise ValueError(f"Metrics must be unique names from {METRICS}")
    if timeout <= 0 or java_heap_mb < 128:
        raise ValueError("Timeout must be positive and Java heap at least 128 MiB")
    started = time.monotonic()
    references_all = load_coco_caption_references(reference_path)
    predictions_all = load_coco_caption_predictions(prediction_path)
    ids = validate_coco_caption_image_ids(references_all, predictions_all, image_ids)
    references = {i: references_all[i] for i in ids}
    predictions = {i: predictions_all[i] for i in ids}
    details = {i: {"image_id": i, "caption": predictions[i], "scores": {}} for i in ids}
    scores, timings, implementation = {}, {}, {}
    reference_digest = sha256(reference_path)
    if set(metrics) - {"chair"}:
        token_start = time.monotonic()
        token_refs = backends.tokenize(references, cache_dir, timeout)
        token_predictions = backends.tokenize(
            {i: [predictions[i]] for i in ids},
            cache_dir,
            timeout,
        )
        timings["tokenizer_seconds"] = time.monotonic() - token_start
        implementation.update(backends.provenance(list(metrics), cache_dir))
        for metric in metrics:
            if metric == "chair":
                continue
            metric_start = time.monotonic()
            if metric == "bleu":
                from pycocoevalcap.bleu.bleu import Bleu
                corpus, per_image = Bleu(4).compute_score(token_refs, token_predictions, verbose=0)
                for k in range(4):
                    name = f"BLEU_{k + 1}"
                    scores[name] = float(corpus[k])
                    for i, value in zip(ids, per_image[k]):
                        details[i]["scores"][name] = float(value)
            else:
                if metric == "cider":
                    from pycocoevalcap.cider.cider import Cider
                    corpus, per_image = Cider(n=4, sigma=6.0).compute_score(
                        token_refs,
                        token_predictions,
                    )
                    name = "CIDEr_D"
                elif metric == "rouge":
                    from pycocoevalcap.rouge.rouge import Rouge
                    corpus, per_image = Rouge().compute_score(token_refs, token_predictions)
                    name = "ROUGE_L"
                elif metric == "meteor":
                    corpus, per_image = backends.meteor(
                        token_refs,
                        token_predictions,
                        timeout,
                        java_heap_mb,
                    )
                    name = "METEOR"
                else:
                    corpus, per_image = backends.spice(token_refs, token_predictions, cache_dir,
                                                        timeout, java_heap_mb)
                    name = "SPICE"
                scores[name] = float(corpus)
                for i, value in zip(ids, per_image):
                    if metric == "spice":
                        details[i]["spice_categories"] = value
                        value = value["All"]["f"]
                    details[i]["scores"][name] = float(value) if value is not None else None
            timings[f"{metric}_seconds"] = time.monotonic() - metric_start
    if "chair" in metrics:
        metric_start = time.monotonic()
        normalizer = ObjectNormalizer(cache_dir)
        if not instance_paths:
            raise ValueError("CHAIR requires --instances with both COCO source splits")
        sources = [{"name": p.name, "sha256": sha256(p)} for p in instance_paths]
        key_data = {"references": reference_digest, "image_ids": ids,
                    "instance_sources": sources, "normalizer": normalizer.metadata}
        key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
        cache = cache_dir / "chair" / f"ground_truth_{key}.json"
        if cache.exists():
            objects = {int(i): set(values) for i, values in json.loads(cache.read_text()).items()}
            if set(objects) != set(ids):
                raise ValueError("CHAIR ground-truth cache image IDs do not match")
        else:
            objects = ground_truth(references, instance_paths, normalizer)
            save_json(cache, {i: sorted(values) for i, values in objects.items()})
        chair_scores, per_image = compute_chair(predictions, objects, normalizer)
        scores.update({k: chair_scores[k] for k in ("CHAIR_i", "CHAIR_s")})
        for i in ids:
            details[i]["chair"] = per_image[i]
            details[i]["scores"].update({k: per_image[i][k] for k in ("CHAIR_i", "CHAIR_s")})
        implementation["chair"] = {**normalizer.metadata, "instance_sources": sources,
                                    "ground_truth_cache_key": key,
                                    "counts": {k: v for k, v in chair_scores.items() if not k.startswith(
                                        'CHAIR',
                                    )}}
        timings["chair_seconds"] = time.monotonic() - metric_start
    if any(v is not None and not math.isfinite(v) for v in scores.values()):
        raise RuntimeError("A corpus metric is non-finite")
    return {"schema_version": 1,
            "reference": {"file": reference_path.name, "sha256": reference_digest},
            "prediction": {"file": prediction_path.name, "sha256": sha256(prediction_path)},
            "coverage": {"reference_images": len(references_all), "evaluated_images": len(ids),
                         "reference_captions": sum(len(v) for v in references.values()),
                         "empty_predictions": sum(not v.strip() for v in predictions.values()),
                         "subset": image_ids is not None, "image_ids": ids},
            "scores": scores,
            "scores_x100": {k: v * 100 if v is not None else None for k, v in scores.items()},
            "higher_is_better": {k: not k.startswith("CHAIR") for k in scores},
            "protocol": {"language": "en", "metrics": list(metrics),
                         "cider_document_frequency": "evaluated image IDs only (official scorer behavior)",
                         "cider_df_images": len(ids), "cider_df_reference_sha256": reference_digest,
                         "scale": "scores are backend raw values; scores_x100 multiplies each by 100",
                         "java_heap_mb": java_heap_mb, "java_threads": 1, "timeout_seconds": timeout},
            "implementation": implementation,
            "timings": {**timings, "total_seconds": time.monotonic() - started},
            "per_image": [details[i] for i in ids]}
