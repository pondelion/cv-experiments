"""exp00402: 学習に含まれる / 含まれないクラスの間で、クラスごとの画像の数の分布がそろった split の学習のセットを作る。

今の split(exp00401)は、学習に含まれないクラスを LVIS の frequency が "r"(まれ)の 337 クラスにしている。そのため含まれない
クラスは val・test でも正解のある画像が少なく(val でクラスあたり平均 1.0 枚、含まれるクラスは約 13 枚)、2 つの群の条件が違う。
この split では、1,203 クラスを LVIS の学習データでの画像の数(image_count)の順に並べ、隣り合う 4 クラスごとに 1 クラスを
無作為(seed 0)に選んで「学習に含まれない」にする。2 つの群で、まれ / ときどき / よく出るクラスの割合と、学習・val・test での
画像の数の分布がそろう。

作るセット: lvis_bal_train_10k(学習)。画像の選び方は exp00401 の lvis_train_10k と同じ(lvis_val と同じ画像を除いた残りから、
学習に含まれるクラスがそれぞれ 5 枚以上になるように先に選び、残りを無作為に足して 1 万枚)。学習に含まれないクラスの正解は消す。
val・test は今の lvis_val・lvis_test をそのまま使う(全部のクラスの正解がある)。学習に含まれないクラスは、学習のセットに
正解のないクラスとして学習・評価の側で決まる(train.py)。

使い方(このフォルダで): ../../../.venv/bin/python -u make_balanced_split.py
(LVIS train のアノテーション 1.1 GB を読むので、メモリを約 10 GB 使う)
"""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import common  # noqa: F401  リポジトリ直下を import の探索パスに足す
from lib_common.datasets import set_path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp00401_ov_eval_and_baselines"))
from make_lvis_sets import LVIS_DIR, N_VAL, SEED, convert_images, select_train  # noqa: E402

GROUP = 4  # 隣り合う GROUP クラスごとに 1 クラスを学習から外す


def main() -> None:
    """学習のセットを作り、2 つの群の画像の数の分布を表示する。"""
    with open(LVIS_DIR / "lvis_v1_train.json") as f:
        tr = json.load(f)
    categories = [{k: c[k] for k in ("id", "name", "synonyms", "def", "synset", "frequency")} for c in tr["categories"]]
    count = {c["id"]: c["image_count"] for c in tr["categories"]}
    images = {im["id"]: im for im in convert_images(tr["images"])}
    anns = tr["annotations"]
    del tr

    # 学習に含まれないクラス: 画像の数の順に GROUP 個ずつ区切り、各区切りから 1 つを無作為に選ぶ
    rng_cls = random.Random(SEED)
    order = sorted(count, key=lambda c: (count[c], c))
    novel = {rng_cls.choice(order[i:i + GROUP]) for i in range(0, len(order), GROUP)}
    base = set(count) - novel

    # 画像の選び方は exp00401 と同じ(同じ seed で並べ替えて、先頭の N_VAL 枚 = lvis_val を除く)
    img_classes = defaultdict(set)
    for a in anns:
        img_classes[a["image_id"]].add(a["category_id"])
    rng = random.Random(SEED)
    ids = sorted(images)
    rng.shuffle(ids)
    val_ids, pool = ids[:N_VAL], ids[N_VAL:]
    assert sorted(val_ids) == sorted(im["id"] for im in json.load(open(set_path("lvis_val")))["images"])
    train_ids = select_train(pool, img_classes, base, rng)
    keep = set(train_ids)
    train_anns = [dict(a, iscrowd=0) for a in anns if a["image_id"] in keep and a["category_id"] in base]
    with open(set_path("lvis_bal_train_10k"), "w") as f:
        json.dump({"images": [images[i] for i in sorted(train_ids)], "annotations": train_anns, "categories": categories}, f)

    # 2 つの群の、クラスごとの正解のある画像の数(学習・val・test)を並べて、そろっているかを示す
    def per_class_images(anns_: list[dict], img_ids: set[int] | None = None) -> dict[int, int]:
        s = defaultdict(set)
        for a in anns_:
            if img_ids is None or a["image_id"] in img_ids:
                s[a["category_id"]].add(a["image_id"])
        return {c: len(v) for c, v in s.items()}

    stats = {"学習(lvis_bal_train_10k。含まれないクラスは消す前の数)": per_class_images(anns, keep),
             "val": per_class_images(json.load(open(set_path("lvis_val")))["annotations"]),
             "test": per_class_images(json.load(open(set_path("lvis_test")))["annotations"])}
    print(f"クラス: 学習に含まれる {len(base)}、含まれない {len(novel)}")
    for name, n in stats.items():
        for g, cs in (("含まれる", base), ("含まれない", novel)):
            v = [n.get(c, 0) for c in cs]
            print(f"  {name} {g}: クラスあたりの画像 平均 {statistics.mean(v):.1f} 中央値 {statistics.median(v):.0f}、"
                  f"正解のあるクラス {sum(x > 0 for x in v)}")
    freq = {c["id"]: c["frequency"] for c in categories}
    for g, cs in (("含まれる", base), ("含まれない", novel)):
        print(f"  frequency の内訳 {g}: " + " ".join(f"{k} {sum(freq[c] == k for c in cs)}" for k in "rcf"))
    print(f"学習の物体 {len(train_anns)}、画像 {len(train_ids)}")


if __name__ == "__main__":
    main()
