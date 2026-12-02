"""条件 9(生成画像でのセグメンテーションの事前学習)の学習のセットを作る: exp00202 の生成画像 voc20_v1 の正解のマスクを、COCO 形式の
セット(datasets/sets/instance_segmentation/synthetic_voc20_v1_train.json)にする。

画像は自己教師ありの条件 3〜5 と同じ 23,000 枚: 10,000 場面の貼り付けの版・インペイントの版(scenes/scenes.jsonl の物体ごとの
RLE のマスク)と、物体の切り抜き 3,000 枚(objects/{番号}_mask.png)。クラスは VOC の 20 クラスで、番号と名前は voc_val と同じ
(学習の途中の評価と最良の重みの選択に voc_val を使うため)。フィルターの確率は使わない(exp00202 の ① の条件と同じく全部の場面)。
"""
import json

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

import common
from lib_common.masks import mask_to_rle

SRC = common.REPO_ROOT / "datasets/synthetic/voc20_v1"
OUT = common.REPO_ROOT / "datasets/sets/instance_segmentation/synthetic_voc20_v1_train.json"


def main() -> None:
    """セットを作って保存する。"""
    cats = json.loads((common.REPO_ROOT / "datasets/sets/voc_val.json").read_text())["categories"]
    cid = {c["name"]: c["id"] for c in cats}
    images, anns = [], []

    def add(file_name: str, size: tuple[int, int], objs: list[tuple[str, dict]]) -> None:
        """画像を 1 枚と、その物体の正解を足す。

        Args:
            file_name: datasets/ からの画像のパス。
            size: (縦, 横)。
            objs: (クラスの名前, RLE) の並び。
        """
        iid = len(images) + 1
        images.append({"id": iid, "file_name": file_name, "height": size[0], "width": size[1]})
        for name, rle in objs:
            enc = {"size": rle["size"], "counts": rle["counts"].encode()}
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": cid[name], "segmentation": rle,
                         "area": float(mask_util.area(enc)), "bbox": mask_util.toBbox(enc).tolist(), "iscrowd": 0})

    for line in (SRC / "scenes/scenes.jsonl").read_text().splitlines():
        r = json.loads(line)
        objs = [(o["class"], o["segmentation"]) for o in r["objects"]]
        for kind in ("paste", "inpaint"):
            add(f"synthetic/voc20_v1/scenes/{kind}/{r['id']:05d}.jpg", tuple(objs[0][1]["size"]), objs)
    for line in (SRC / "objects/objects.jsonl").read_text().splitlines():
        r = json.loads(line)
        m = np.array(Image.open(SRC / "objects" / f"{r['id']:05d}_mask.png")) > 127
        add(f"synthetic/voc20_v1/objects/{r['id']:05d}.jpg", m.shape, [(r["class"], mask_to_rle(m))])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    print(f"{OUT.name}: 画像 {len(images)} 枚、物体 {len(anns)} 個", flush=True)


if __name__ == "__main__":
    main()
