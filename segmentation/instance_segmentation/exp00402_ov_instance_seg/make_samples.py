"""学習の終わった方式の予測の見本(「元の画像 | 正解 | 予測」を並べた JPEG)を、学習に含まれるクラス・含まれないクラスに分けて作る。

見本の画像は test(lvis_test = LVIS val)から、決まった乱数(seed 0)で 2 つのグループに 6 枚ずつ選ぶ:
    lvis_test_in_train:     学習に含まれるクラスの物体が 1〜10 個ある画像
    lvis_test_not_in_train: 学習に含まれないクラスの物体が 1〜10 個ある画像(こちらを先に選び、上のグループとは重ねない)
各グループの画像では、正解も予測もそのグループのクラスだけを描く(含まれないクラスのグループなら、学習で見せていないクラスの
物体を見つけられたかだけが見える)。予測は、方式でスコアの付き方が違い(sigmoid・softmax・presence との積)、閾値を揃えられない
ので、そのグループのクラスの予測のうちスコアの高い順に、正解の数と同じ数だけ描く。推論はどの方式も 1,203 クラスの全部の名前を
与える(test の評価と同じ)。

保存先: results/samples/{学習の名前}/{グループ}/{画像の ID}.jpg と results/samples/index.json(GitHub Pages の見本の一覧)。

使い方: `python make_samples.py`(このディレクトリで。GPU を使う)。
"""
import json
import random

import common
import numpy as np
import torch
from PIL import Image

from lib_common import DATASETS_DIR, REPO_ROOT
from lib_common.datasets import load_set, set_path
from lib_common.visualize import draw_instances, save_jpeg, side_by_side
from segmentation.instance_segmentation.lib_common.samples import _masks_and_labels, _update_index
from segmentation.instance_segmentation.lib_common.train import TrainConfig, build_model, predict

TEST, N_IMAGES, MAX_OBJECTS, SEED = "lvis_test", 6, 10, 0
GROUPS = ("lvis_test_not_in_train", "lvis_test_in_train")  # 選ぶ順(含まれないクラスの画像は少ないので先に選ぶ)
# 自作の学習(runs/{名前}/best.pt。README の test の表の行と同じ)。S3 は S1 の重みに凍結した CLIP の掛け合わせを足して推論する。
# P2 の偏りのない split の学習は「学習に含まれないクラス」の分け方が違い、見本のグループと合わないので描かない
SELF_MADE = ["ov_s1_gtr_light_cnxtt_lvis10k_ep40", "ov_s2_gtr_light_cnxtt_lvis10k_ep40", "ov_s3_gtr_light_cnxtt_lvis10k_ep40",
             "ov_s4_gtr_light_cnxtt_lvis10k_ep40", "ov_p1_yoloe_bbfix_officialrecipe_cnxtt_lvis10k_ep40",
             "ov_p2_fcclip_cnxtl_lvis10k_ep40", "ov_p4_sam3_hardtarget_cnxtt_lvis10k_ep40",
             "ov_p5_yolo_world_bbfix_cnxtt_lvis10k_ep40", "ov_p6_grounding_dino_cnxtt_lvis10k_ep40"]
# 公式のコードの学習(runs/{名前}/weights/ep{最良}.pt)。world は枠だけなので、枠の輪郭をマスクの代わりに描く
OFFICIAL = {"ov_p1_yoloe_official_cnxtt_lvis10k_ep40": "yoloe",
            "ov_p5_yolo_world_official_det_adamw_bblr_cnxtt_lvis10k_ep40": "world"}


def in_train_ids() -> set[int]:
    """学習に含まれるクラスの category_id(学習のセットに正解があるクラス。866)。"""
    return {a["category_id"] for a in load_set("lvis_train_10k")["annotations"]}


def make_sample_sets(train_ids: set[int]) -> dict[str, set[int]]:
    """2 つのグループの見本の画像のセット(datasets/sets/{グループ}.json)を作り(なければ)、グループごとの描くクラスを返す。"""
    data = load_set(TEST)
    groups = {"lvis_test_in_train": train_ids, "lvis_test_not_in_train": {c["id"] for c in data["categories"]} - train_ids}
    if all(set_path(g).exists() for g in GROUPS):
        return groups
    count = {g: {} for g in GROUPS}  # グループのクラスの物体の数(画像ごと)
    for a in data["annotations"]:
        for g in GROUPS:
            if a["category_id"] in groups[g] and not a.get("iscrowd"):
                count[g][a["image_id"]] = count[g].get(a["image_id"], 0) + 1
    images, used = {im["id"]: im for im in data["images"]}, set()
    for g in GROUPS:
        cand = sorted(i for i, n in count[g].items() if 1 <= n <= MAX_OBJECTS and i not in used)
        ids = set(random.Random(SEED).sample(cand, N_IMAGES))
        used |= ids
        set_path(g).write_text(json.dumps({"images": [images[i] for i in sorted(ids)], "categories": data["categories"],
                                           "annotations": [a for a in data["annotations"] if a["image_id"] in ids]}))
    return groups


def box_outline(bbox: list[float], h: int, w: int, thick: int = 3) -> np.ndarray:
    """枠 [x, y, 幅, 高さ] の輪郭だけのマスク (h, w)(枠だけの方式を、マスクの描き方で描くため)。"""
    m = np.zeros((h, w), bool)
    x0, y0 = int(max(bbox[0], 0)), int(max(bbox[1], 0))
    x1, y1 = int(min(bbox[0] + bbox[2], w - 1)), int(min(bbox[1] + bbox[3], h - 1))
    m[y0:y1 + 1, x0:x0 + thick] = m[y0:y1 + 1, max(x1 - thick, 0):x1 + 1] = True
    m[y0:y0 + thick, x0:x1 + 1] = m[max(y1 - thick, 0):y1 + 1, x0:x1 + 1] = True
    return m


def render_group(name: str, group: str, classes: set[int], preds: list[dict]) -> list[dict]:
    """1 つの学習・1 つのグループの見本を描いて保存し、index.json の項目を返す。"""
    data = load_set(group)
    names = {c["id"]: c["name"] for c in data["categories"]}
    entries = []
    for im in data["images"]:
        image = np.array(Image.open(DATASETS_DIR / im["file_name"]).convert("RGB"))
        gts = [dict(a, score=None) for a in data["annotations"]
               if a["image_id"] == im["id"] and a["category_id"] in classes and not a.get("iscrowd")]
        mine = sorted((p for p in preds if p["image_id"] == im["id"] and p["category_id"] in classes),
                      key=lambda p: -p["score"])[:len(gts)]
        gt_masks, gt_labels = _masks_and_labels(gts, im, names)
        if mine and "segmentation" not in mine[0]:  # 枠だけの方式
            mine = sorted(mine, key=lambda p: p["score"])
            pr_masks = [box_outline(p["bbox"], im["height"], im["width"]) for p in mine]
            pr_labels = [f"{names[p['category_id']]} {p['score']:.2f}" for p in mine]
        else:
            pr_masks, pr_labels = _masks_and_labels(mine, im, names)
        panel = side_by_side([(f"Image {im['id']}", image),
                              (f"GT: {len(gt_masks)} inst", draw_instances(image, gt_masks, gt_labels)),
                              (f"Pred: top {len(pr_masks)} by score", draw_instances(image, pr_masks, pr_labels))])
        file = f"{name}/{group}/{im['id']}.jpg"
        save_jpeg(panel, common.RESULTS_DIR / "samples" / file, max_side=None)
        entries.append({"group": group, "condition": name, "id": str(im["id"]), "file": file,
                        "n_gt": len(gt_masks), "n_pred": len(pr_masks), "score_threshold": None})
    return entries


def self_made_predictions(name: str, group: str) -> list[dict]:
    """自作の学習の最良の重みで、見本の画像を予測する(test の評価と同じ推論)。"""
    cfg_dict = json.loads((common.RESULTS_DIR / f"{name}.json").read_text())["config"]
    cfg_dict = {k: str(REPO_ROOT / v) if k in ("train_json", "out_dir", "results_dir") else v for k, v in cfg_dict.items()}
    if name.startswith("ov_s3_"):  # S3: S1 の重み + 凍結した CLIP の掛け合わせ(train.py の METHODS["s3"])
        cfg_dict["open_vocab"] = {"method": "s3", "clip_ensemble": True}
    cfg = TrainConfig(**cfg_dict)
    model = build_model(cfg, len(load_set(TEST)["categories"]))
    model.load_state_dict(torch.load(common.RUNS_DIR / name / "best.pt", map_location="cuda"))
    model.eval()
    preds, _ = predict(model, group, cfg, workers=0)
    del model
    torch.cuda.empty_cache()
    return preds


def official_predictions(name: str, method: str, group: str) -> list[dict]:
    """公式のコードの学習の最良の重みで、見本の画像を予測する(official_yolo.py の test の評価と同じ推論)。"""
    import official_yolo
    official_yolo.use_local_weights()
    best = json.loads((common.RESULTS_DIR / f"{name}.json").read_text())["best_epoch"]
    model = official_yolo.load_for_eval(method, common.RUNS_DIR / name / "weights" / f"ep{best}.pt")
    return official_yolo.predict_set(model, method, group, 512, None)


def main() -> None:
    """見本の画像のセットを作り、方式ごと・グループごとに予測して描く。"""
    groups = make_sample_sets(in_train_ids())
    index_path = common.RESULTS_DIR / "samples" / "index.json"
    if index_path.exists():  # 表にない学習(直す前の学習など)の項目を一覧から外す
        index = [e for e in json.loads(index_path.read_text()) if e["condition"] in SELF_MADE + list(OFFICIAL)]
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1))
    for name in SELF_MADE + list(OFFICIAL):
        for g in GROUPS:
            preds = official_predictions(name, OFFICIAL[name], g) if name in OFFICIAL else self_made_predictions(name, g)
            _update_index(common.RESULTS_DIR / "samples", g, name, render_group(name, g, groups[g], preds))
            print(name, g, len(preds), flush=True)


if __name__ == "__main__":
    main()
