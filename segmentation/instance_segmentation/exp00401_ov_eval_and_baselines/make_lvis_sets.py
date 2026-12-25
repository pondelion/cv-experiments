"""LVIS v1 の split のセット(README の「オープンボキャブラリー(LVIS)」)を作って datasets/sets/ に保存する。

セット(画像は手元の COCO 2017。file_name は datasets/ からの相対パス):
    lvis_val:       LVIS train から seed 0 で無作為に取り分けた 2,500 枚(学習に使わない。最良の重みを選ぶ)
    lvis_train_10k: 残りの 97,670 枚から、学習に含まれるクラス(866)がそれぞれ 5 枚以上になるように先に選び、残りを無作為に足した 1 万枚
    lvis_train_full: 残りの 97,670 枚の全部
    lvis_test:      LVIS val の全部(19,809 枚。最終の精度)
学習のセット(lvis_train_*)からは、学習に含まれないクラス(LVIS の frequency が "r" の 337 クラス)の正解を消す。
評価のセット(lvis_val・lvis_test)は全部のクラスの正解を残す。

LVIS の評価に要る情報はそのまま残す: 画像の neg_category_ids(写っていないと確かめたクラス)・not_exhaustive_category_ids
(全部には付けていないクラス)、クラスの frequency・synonyms・def(定義の文)。クラスの ID は LVIS のまま(1〜1203 の通し番号)。

使い方(このフォルダで): ../../../.venv/bin/python -u make_lvis_sets.py
(LVIS train のアノテーション 1.1 GB を読むので、メモリを約 10 GB 使う)
"""
import json
import random
from collections import defaultdict

import common  # noqa: F401  リポジトリ直下を import の探索パスに足す
from lib_common import DATASETS_DIR
from lib_common.datasets import set_path

SEED = 0
N_VAL = 2500
N_TRAIN = 10000
MIN_PER_CLASS = 5
LVIS_DIR = DATASETS_DIR / "lvis"


def convert_images(images: list[dict]) -> list[dict]:
    """LVIS の画像の情報を、この repo の形(file_name は datasets/ からの相対パス)にする。

    Args:
        images: LVIS の images。coco_url から COCO 2017 のどちらの split の画像かを決める。

    Returns:
        images のリスト(id・file_name・height・width・neg_category_ids・not_exhaustive_category_ids)。
    """
    out = []
    for im in images:
        split, fname = im["coco_url"].split("/")[-2:]  # 例: .../val2017/000000397133.jpg
        out.append({"id": im["id"], "file_name": f"coco/{split}/{fname}", "height": im["height"], "width": im["width"],
                    "neg_category_ids": im["neg_category_ids"],
                    "not_exhaustive_category_ids": im["not_exhaustive_category_ids"]})
    return out


def save(name: str, images: list[dict], anns: list[dict], categories: list[dict]) -> None:
    """COCO 形式で保存し、数を表示する。

    Args:
        name: セット名(datasets/sets/{name}.json)。
        images: images。
        anns: annotations(iscrowd=0 を足す)。
        categories: categories。
    """
    ids = {im["id"] for im in images}
    anns = [dict(a, iscrowd=0) for a in anns if a["image_id"] in ids]
    freq = {c["id"]: c["frequency"] for c in categories}
    with open(set_path(name), "w") as f:
        json.dump({"images": images, "annotations": anns, "categories": categories}, f)
    n_rare = sum(freq[a["category_id"]] == "r" for a in anns)
    cls = {a["category_id"] for a in anns}
    n_cls_rare = sum(freq[c] == "r" for c in cls)
    print(f"{name}: 画像 {len(images)}、クラス 学習に含まれる {len(cls) - n_cls_rare} / 含まれない {n_cls_rare}、"
          f"物体 学習に含まれる {len(anns) - n_rare} / 含まれない {n_rare}", flush=True)


def select_train(pool: list[int], img_classes: dict[int, set[int]], base: set[int], rng: random.Random) -> list[int]:
    """学習に含まれるクラスがそれぞれ MIN_PER_CLASS 枚以上入るように先に選び、残りを無作為に足して N_TRAIN 枚にする。

    Args:
        pool: 選ぶ元の画像の ID(並べ替え済み)。
        img_classes: 画像の ID → 写っているクラスの ID の集合。
        base: 学習に含まれるクラスの ID。
        rng: 乱数。

    Returns:
        選んだ画像の ID のリスト。
    """
    cls_imgs = defaultdict(list)
    for i in pool:
        for c in img_classes[i] & base:
            cls_imgs[c].append(i)
    chosen, count = set(), defaultdict(int)
    for c in sorted(base, key=lambda c: len(cls_imgs[c])):  # 画像の少ないクラスから埋める
        for i in cls_imgs[c]:
            if count[c] >= MIN_PER_CLASS:
                break
            if i not in chosen:
                chosen.add(i)
                for k in img_classes[i]:
                    count[k] += 1
    rest = [i for i in pool if i not in chosen]
    rng.shuffle(rest)
    return sorted(chosen) + rest[:N_TRAIN - len(chosen)]


def main() -> None:
    """4 つのセットを作って保存する。"""
    with open(LVIS_DIR / "lvis_v1_val.json") as f:
        lv = json.load(f)
    categories = [{k: c[k] for k in ("id", "name", "synonyms", "def", "synset", "frequency")} for c in lv["categories"]]
    assert [c["id"] for c in categories] == list(range(1, 1204))
    base = {c["id"] for c in categories if c["frequency"] != "r"}
    print(f"クラス: 学習に含まれる {len(base)}、含まれない {1203 - len(base)}", flush=True)
    save("lvis_test", convert_images(lv["images"]), lv["annotations"], categories)
    del lv

    with open(LVIS_DIR / "lvis_v1_train.json") as f:
        tr = json.load(f)
    images = {im["id"]: im for im in convert_images(tr["images"])}
    anns = tr["annotations"]
    del tr
    img_classes = defaultdict(set)
    for a in anns:
        img_classes[a["image_id"]].add(a["category_id"])

    rng = random.Random(SEED)
    ids = sorted(images)
    rng.shuffle(ids)
    val_ids, pool = ids[:N_VAL], ids[N_VAL:]
    save("lvis_val", [images[i] for i in sorted(val_ids)], anns, categories)

    base_anns = [a for a in anns if a["category_id"] in base]  # 学習のセットは、学習に含まれないクラスの正解を消す
    save("lvis_train_full", [images[i] for i in sorted(pool)], base_anns, categories)
    train_ids = select_train(pool, img_classes, base, rng)
    save("lvis_train_10k", [images[i] for i in sorted(train_ids)], base_anns, categories)
    per_cls = defaultdict(int)
    for i in train_ids:
        for c in img_classes[i] & base:
            per_cls[c] += 1
    print(f"lvis_train_10k: 1 枚も入っていない学習に含まれるクラス {len(base - set(per_cls))}、"
          f"5 枚未満のクラス {sum(v < MIN_PER_CLASS for v in per_cls.values())}", flush=True)


if __name__ == "__main__":
    main()
