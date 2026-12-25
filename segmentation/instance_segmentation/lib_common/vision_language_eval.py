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
from collections import defaultdict

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster

from lib_common.datasets import set_path

MAX_DETS = 300  # 1 枚あたりの予測の上限(LVIS の公式)
CAT_CHUNK = 100  # 一度に評価するクラスの数(メモリを抑えるため。値は変わらない)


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
    # loadRes は予測の辞書にキーを足す・置き換えるので、辞書だけ複製して渡す(中の RLE は書き換えないので共有でよい)
    dt = gt.loadRes([dict(p) for p in predictions])
    # クラスを CAT_CHUNK 個ずつに分けて評価し、クラスごとの precision をつなぐ。LVIS の AP はクラスごとに独立に計算する
    # (照合も、画像の neg_category_ids などの扱いもクラスの中だけで決まる)ので、一度に全部を評価するのと値は同じ。
    # 一度に評価すると faster_coco_eval が (画像 × クラス) の組を全部持ち、LVIS val の全部(19,809 枚 × 1,203 クラス)で
    # 約 30 GB のメモリを使う(P2 の最後の test の評価が、メモリ不足で落ちた)
    cat_ids = sorted(gt.getCatIds())
    chunks = []
    for i in range(0, len(cat_ids), CAT_CHUNK):
        ev = COCOeval_faster(gt, dt, iouType=iou_type, lvis_style=True, print_function=lambda *a, **k: None)
        ev.params.catIds = cat_ids[i:i + CAT_CHUNK]
        ev.params.maxDets = [MAX_DETS]
        ev.evaluate()
        ev.accumulate()
        chunks.append(ev.eval["precision"][..., -1])  # (IoU の閾値 T, recall の点 R, クラス k, 物体の大きさ A)
        p = ev.params
    precision = np.concatenate(chunks, axis=2)  # (T, R, K, A)。-1 は該当なし

    def mean(s: np.ndarray, empty: float) -> float:
        """-1(該当なし)を除いた平均(faster_coco_eval の _summarize と同じ。何もなければ empty)。"""
        return float(s[s > -1].mean()) if (s > -1).any() else empty

    area = {label: precision[..., p.areaRngLbl.index(label)] for label in ("all", "small", "medium", "large")}  # (T, R, K)
    at = lambda thr: area["all"][np.where(np.isclose(p.iouThrs, thr))[0]]
    freq = [gt.cats[c]["frequency"] for c in cat_ids]
    stats = {"AP": mean(area["all"], -1), "AP50": mean(at(0.5), -1), "AP75": mean(at(0.75), -1),
             "APs": mean(area["small"], -1), "APm": mean(area["medium"], -1), "APl": mean(area["large"], -1)}
    for f in ("r", "c", "f"):
        stats[f"AP{f}"] = mean(area["all"][:, :, [k for k, x in enumerate(freq) if x == f]], -1)
    per_class = {gt.cats[c]["name"]: mean(area["all"][:, :, k], float("nan")) for k, c in enumerate(cat_ids)}
    # 学習に含まれる / 含まれないクラスの AP: APr などと同じ計算(そのクラスの集まりの、-1 でない precision の平均)
    for key, novel in (("AP_base", False), ("AP_novel", True)):
        stats[key] = mean(area["all"][:, :, [k for k, c in enumerate(cat_ids) if (c in novel_ids) == novel]], float("nan"))
    return stats, per_class


def evaluate_lvis(set_name: str, predictions: list[dict], bbox: bool = True, novel_ids: set[int] | None = None,
                  segm: bool = True) -> dict:
    """LVIS の形のセット(exp00401 の lvis_val・lvis_test)に対して予測を評価する。

    Args:
        set_name: lib_common/datasets.py のセット名。
        predictions: COCO の結果の形式の予測のリスト。
        bbox: box AP も計算するか。
        novel_ids: 学習に含まれないクラスの ID。None なら exp00401 の split の 337 クラス(frequency が "r")。
        segm: mask AP を計算するか(False は枠だけを出す検出器。予測に segmentation がなくてよい)。

    Returns:
        {"set", "n_predictions", "segm": {...}, "per_class_segm_AP": {...}, "bbox": {...}, "per_class_bbox_AP"(segm が
        False のとき)}。指標は 0〜1。
    """
    if not predictions:
        raise ValueError("予測が 1 つもない(評価できない)")
    gt = COCO(str(set_path(set_name)))
    if novel_ids is None:
        novel_ids = {c["id"] for c in gt.dataset["categories"] if c["frequency"] == "r"}
    preds = top_per_image(predictions)
    # 数えないクラス(その画像に正解も「写っていない」の確認もないクラス)の予測を先に外す。LVIS の数え方では数えないので
    # AP は変わらない。外さないと、正解が 1 つもない画像(lvis_val に 21 枚)にそういう予測があるとき faster_coco_eval が
    # IndexError(unordered_map::at)で落ちる
    counted = defaultdict(set)  # 画像の ID → 数えるクラスの ID
    for im in gt.dataset["images"]:
        counted[im["id"]].update(im.get("neg_category_ids", []))
    for a in gt.dataset["annotations"]:
        counted[a["image_id"]].add(a["category_id"])
    preds = [p for p in preds if p["category_id"] in counted[p["image_id"]]]
    result = {"set": set_name, "n_predictions": len(preds)}
    if segm:
        result["segm"], result["per_class_segm_AP"] = _evaluate_one(gt, preds, "segm", novel_ids)
        if bbox:
            result["bbox"], _ = _evaluate_one(gt, preds, "bbox", novel_ids)
    else:
        result["bbox"], result["per_class_bbox_AP"] = _evaluate_one(gt, preds, "bbox", novel_ids)
    return result
