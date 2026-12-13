"""exp004xx(言葉と画像)の評価。今あるのは LVIS の評価(オープンボキャブラリーの mask AP・AP_r / AP_c / AP_f。exp00401 の
README の「評価の指標」)。visual grounding(RIS など)の評価もここに足す。

LVIS の公式の数え方(lvis-api の LVISEval)と同じ計算を、faster_coco_eval の lvis_style で行う。COCO の AP との違いは次の 2 つ。
    - 1 枚の画像に出す予測は、スコアの上位 300 個まで(クラスを問わず。lvis-api の LVISResults の max_dets=300)
    - その画像に正解が付いているクラスか、写っていないと確かめたクラス(画像の neg_category_ids)の予測だけを数える。
      それ以外のクラス(確かめていない)の予測は、正しいとも誤りとも数えない。全部には付けていないクラス
      (not_exhaustive_category_ids)では、正解と重ならない予測を誤りとして数えない
主な分け方(オープンボキャブラリーの論点): 学習に含まれるクラスだけの AP(AP_base)と、学習に含まれないクラスだけの AP
(AP_novel)。どのクラスが学習に含まれないかは呼び出す側が渡す(exp00401 の split では、公開の手法の標準(OV-LVIS)に合わせて
LVIS の frequency が "r" の 337 クラスを学習から外したので、novel_ids の既定はその 337 クラス)。
補足: AP_r / AP_c / AP_f は、LVIS の train での画像の数(1〜10 枚 / 11〜100 枚 / 101 枚以上)で分けたクラスだけの AP(LVIS の公式の区分)。

予測の形は evaluate.py と同じ(COCO の結果の形式。category_id は LVIS のクラスの ID 1〜1203)。
"""
import copy
from collections import defaultdict

from faster_coco_eval import COCO, COCOeval_faster

from lib_common.datasets import set_path

MAX_DETS = 300  # 1 枚あたりの予測の上限(LVIS の公式)
_KEYS = {"AP_all": "AP", "AP_50": "AP50", "AP_75": "AP75", "AP_small": "APs", "AP_medium": "APm", "AP_large": "APl",
         "APr": "APr", "APc": "APc", "APf": "APf"}


def top_per_image(predictions: list[dict], k: int = MAX_DETS) -> list[dict]:
    """画像ごとに、スコアの上位 k 個の予測だけを残す(lvis-api の LVISResults と同じ)。

    Args:
        predictions: COCO の結果の形式の予測のリスト。
        k: 1 枚あたりの上限。

    Returns:
        上限で切った予測のリスト。
    """
    by_img = defaultdict(list)
    for p in predictions:
        by_img[p["image_id"]].append(p)
    out = []
    for ps in by_img.values():
        out += sorted(ps, key=lambda p: p["score"], reverse=True)[:k]
    return out


def _evaluate_one(gt: COCO, predictions: list[dict], iou_type: str, novel_ids: set[int]) -> tuple[dict, dict]:
    """1 種類の IoU(segm / bbox)で LVIS の数え方の評価をし、全体の指標とクラスごとの AP を返す。

    Args:
        gt: 正解の COCO(LVIS の画像の neg_category_ids・not_exhaustive_category_ids と、クラスの frequency を持つもの)。
        predictions: 上限で切った予測のリスト。
        iou_type: "segm" か "bbox"。
        novel_ids: 学習に含まれないクラスの ID。

    Returns:
        (全体の指標 {"AP", "AP_base", "AP_novel", "APr", ...}, クラスごとの AP {クラス名: AP})。
    """
    dt = gt.loadRes(copy.deepcopy(predictions))  # loadRes は予測の辞書を書き換えるので複製を渡す
    ev = COCOeval_faster(gt, dt, iouType=iou_type, lvis_style=True, print_function=lambda *a, **k: None)
    ev.params.maxDets = [MAX_DETS]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    stats = {_KEYS[k]: float(v) for k, v in ev.stats_as_dict.items() if k in _KEYS}
    precision = ev.eval["precision"][:, :, :, 0, -1]  # (IoU の閾値 T, recall の点 R, クラス K)。-1 は該当なし
    per_class = {}
    for k, cat_id in enumerate(ev.params.catIds):
        p = precision[:, :, k]
        per_class[gt.cats[cat_id]["name"]] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    # 学習に含まれる / 含まれないクラスの AP: APr などと同じ計算(そのクラスの集まりの、-1 でない precision の平均)
    for key, novel in (("AP_base", False), ("AP_novel", True)):
        idx = [k for k, c in enumerate(ev.params.catIds) if (c in novel_ids) == novel]
        p = precision[:, :, idx]
        stats[key] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    return stats, per_class


def evaluate_lvis(set_name: str, predictions: list[dict], bbox: bool = True, novel_ids: set[int] | None = None) -> dict:
    """LVIS の形のセット(exp00401 の lvis_val・lvis_test)に対して予測を評価する。

    Args:
        set_name: lib_common/datasets.py のセット名。
        predictions: COCO の結果の形式の予測のリスト。
        bbox: box AP も計算するか。
        novel_ids: 学習に含まれないクラスの ID。None なら exp00401 の split の 337 クラス(frequency が "r")。

    Returns:
        {"set", "n_predictions", "segm": {...}, "per_class_segm_AP": {...}, "bbox": {...}}。指標は 0〜1。
    """
    if not predictions:
        raise ValueError("予測が 1 つもない(評価できない)")
    gt = COCO(str(set_path(set_name)))
    if novel_ids is None:
        novel_ids = {c["id"] for c in gt.dataset["categories"] if c["frequency"] == "r"}
    preds = top_per_image(predictions)
    result = {"set": set_name, "n_predictions": len(preds)}
    result["segm"], result["per_class_segm_AP"] = _evaluate_one(gt, preds, "segm", novel_ids)
    if bbox:
        result["bbox"], _ = _evaluate_one(gt, preds, "bbox", novel_ids)
    return result
