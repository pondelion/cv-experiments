"""原著者の語彙・Pattern 単数化・複合語規則による COCO CHAIR 評価。"""

import importlib.metadata
import importlib.util
import json
from pathlib import Path

from ..data.io import iter_coco_json_records, sha256


class ObjectNormalizer:
    """caption 中の物体言及を、原著者の COCO 物体語彙へ対応付ける。"""

    def __init__(self, cache_dir: Path):
        """固定した同義語表と、変更していない Pattern 関数を読み込む。

        Args:
            cache_dir: setup_resources.py の出力先。

        Raises:
            FileNotFoundError: 同義語表・tokenizer が準備されていない場合。
        """
        import nltk

        self.nltk = nltk
        nltk.data.path.insert(0, str(cache_dir / "nltk_data"))
        nltk.data.find("tokenizers/punkt_tab/english/")
        synonyms = cache_dir / "chair/synonyms.txt"
        source = json.loads((cache_dir / "chair/source.json").read_text())
        if sha256(synonyms) != source["sha256"]:
            raise ValueError("CHAIR synonym checksum mismatch")
        self.synonyms = {}
        for line in synonyms.read_text().splitlines():
            words = line.strip().split(", ")
            for word in words:
                self.synonyms[word] = words[0]
        # Importing pattern.en itself triggers unrelated WordNet downloads. Load its
        # unchanged inflection module directly; singularize() is the same function.
        inflect = Path(importlib.metadata.distribution("patternfork-nosql").locate_file(
            "pattern/text/en/inflect.py"))
        spec = importlib.util.spec_from_file_location("caption_pattern_inflect", inflect)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.singularize = module.singularize
        self.metadata = {"synonyms_sha256": source["sha256"], "source_commit": source["commit"],
                         "patternfork-nosql": importlib.metadata.version("patternfork-nosql"),
                         "pattern_inflect_sha256": sha256(inflect),
                         "nltk": importlib.metadata.version("nltk"),
                         "word_tokenizer": "nltk.word_tokenize, English punkt_tab",
                         "rules": "LisaAnne/Hallucination utils/chair.py"}
        phrases = ("motor bike,motor cycle,air plane,traffic light,street light,traffic signal,"
                   "stop light,fire hydrant,stop sign,parking meter,suit case,sports ball,"
                   "baseball bat,baseball glove,tennis racket,wine glass,hot dog,cell phone,"
                   "mobile phone,teddy bear,hair drier,potted plant,bow tie,laptop computer,"
                   "stove top oven,home plate,train track").split(",")
        self.phrases = {phrase: phrase for phrase in phrases}
        for animal in ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
                       "zebra", "giraffe", "animal", "cub"):
            for qualifier in ("baby", "adult"):
                self.phrases[f"{qualifier} {animal}"] = animal
        for vehicle in ("jet", "train"):
            self.phrases[f"passenger {vehicle}"] = vehicle
        self.phrases.update({"bow tie": "tie", "toilet seat": "toilet", "wine glas": "wine glass"})

    def mentions(self, caption: str) -> list[dict]:
        """物体語の各出現を返す。同じ物体の繰り返しも言及数に数える。

        Args:
            caption: 正規化前の英語 caption。

        Returns:
            surface・object・token_index を含む言及のリスト。
        """
        words = [self.singularize(w) for w in self.nltk.word_tokenize(caption.lower())]
        combined = []
        i = 0
        while i < len(words):
            pair = " ".join(words[i:i + 2])
            if pair in self.phrases:
                combined.append((self.phrases[pair], i))
                i += 2
            else:
                combined.append((words[i], i))
                i += 1
        # Match the author's exception: toilet + seat must not imply a chair.
        has_toilet = any(word == "toilet" for word, _ in combined)
        return [{"surface": word, "object": self.synonyms[word], "token_index": index}
                for word, index in combined
                if word in self.synonyms and not (has_toilet and word == "seat")]


def ground_truth(references: dict[int, list[str]], instance_paths: list[Path],
                 normalizer: ObjectNormalizer) -> dict[int, set[str]]:
    """全参照 caption と COCO instance category の和集合を作る。

    Args:
        references: 評価対象 image ID と全参照文。
        instance_paths: 公式 instances_train2017.json と instances_val2017.json。
        normalizer: 原著者規則の物体語正規化器。

    Returns:
        image ID ごとの正解物体集合。

    Raises:
        ValueError: 画像や category が欠落・不整合の場合。
    """
    if not instance_paths:
        raise ValueError(
            'CHAIR requires COCO instance annotations; captions alone are insufficient',
        )
    objects = {i: {mention["object"] for text in captions for mention in normalizer.mentions(text)}
               for i, captions in references.items()}
    covered = set()
    # COCO uses the same category table in both splits; read it once, streaming masks.
    categories = {row["id"]: normalizer.synonyms[row["name"]]
                  for row in iter_coco_json_records(instance_paths[0], "categories")}
    for path in instance_paths:
        for image in iter_coco_json_records(path, "images"):
            if image["id"] in objects:
                covered.add(image["id"])
        for annotation in iter_coco_json_records(path, "annotations"):
            image_id = annotation["image_id"]
            if image_id in objects:
                # Crowd categories also establish object presence for CHAIR.
                objects[image_id].add(categories[annotation["category_id"]])
    if covered != objects.keys():
        raise ValueError(f"CHAIR instance files omit {len(objects.keys() - covered)} images")
    return objects


def compute(predictions: dict[int, str], objects: dict[int, set[str]],
            normalizer: ObjectNormalizer) -> tuple[dict, dict[int, dict]]:
    """物体言及単位 CHAIR_i と文単位 CHAIR_s を計算する。

    Args:
        predictions: 画像ごとに 1 件の生成文。
        objects: 評価画像ごとの正解物体集合。
        normalizer: 物体語正規化器。

    Returns:
        corpus 集計と画像ごとの検証可能な内訳。物体言及が全くない場合の
        CHAIR_i は None（未定義）で、黙って 0 にしない。
    """
    details = {}
    mentions_total = hallucinated_total = sentences_total = 0
    for image_id, caption in predictions.items():
        mentions = normalizer.mentions(caption)
        hallucinated = [m for m in mentions if m["object"] not in objects[image_id]]
        mentions_total += len(mentions)
        hallucinated_total += len(hallucinated)
        sentences_total += bool(hallucinated)
        details[image_id] = {"CHAIR_i": len(hallucinated) / len(mentions) if mentions else None,
                             "CHAIR_s": int(bool(hallucinated)),
                             "ground_truth_objects": sorted(objects[image_id]),
                             "object_mentions": mentions, "hallucinated_mentions": hallucinated}
    scores = {"CHAIR_i": hallucinated_total / mentions_total if mentions_total else None,
              "CHAIR_s": sentences_total / len(predictions),
              "object_mentions": mentions_total, "hallucinated_mentions": hallucinated_total,
              "sentences_with_hallucination": sentences_total}
    return scores, details
