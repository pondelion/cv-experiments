"""ReID の評価の決まり(mot/exp00201 の README の「評価の決まり」)。

    - 役のセット: train(MOT17・DanceTrack・KITTI MOTS の train を合わせて 1 つのモデル)、val・test(データセットごとに別々に測る)
    - 評価の切り出し: 5 フレームおき。gap 15(主に見る)と 60
    - 最良の重みを選ぶ値: val の mAP(gap 15)を、MOT17 の歩行者・DanceTrack の歩行者・KITTI MOTS の車の 3 つで同じ重みで平均
      (切り出しが 24 個しかない KITTI MOTS の val の歩行者は使わない)
形の記号: N = 切り出しの数、D = 特徴の次元。
"""
import numpy as np

from mot.lib_common.reid.metrics import retrieval_metrics

TRAIN_SETS = ["mot17_train", "dancetrack_train", "kitti_mots_train"]
VAL_SETS = ["mot17_val", "dancetrack_val", "kitti_mots_val"]
TEST_SETS = ["mot17_test", "dancetrack_test", "kitti_mots_test"]
EVAL_STRIDE = 5
GAPS = (15, 60)
SELECT = [("mot17", "pedestrian"), ("dancetrack", "pedestrian"), ("kitti_mots", "car")]


def evaluate(data: dict[str, dict]) -> dict:
    """各セットの ReID の評価(Rank-1・mAP・mINP、クラスごと、gap 15・60)を測る。

    Args:
        data: {セットの名前: {"feat": (N, D), "seq", "frame", "id", "cls": (N,)}}。

    Returns:
        {セット: {クラス: {"gap15": 指標, "gap60": 指標, "n_crops": 数}}}。
    """
    out = {}
    for s, d in data.items():
        out[s] = {}
        for cls in sorted(set(d["cls"].tolist())):
            sel = d["cls"] == cls
            out[s][cls] = {f"gap{g}": retrieval_metrics(d["feat"][sel], d["seq"][sel].tolist(), d["frame"][sel], d["id"][sel], g)
                           for g in GAPS}
            out[s][cls]["n_crops"] = int(sel.sum())
    return out


def select_value(res: dict, role: str = "val") -> float:
    """最良の重みを選ぶ値: mAP(gap 15)の、MOT17 の歩行者・DanceTrack の歩行者・KITTI MOTS の車の平均。

    Args:
        res: evaluate の返り値。
        role: "val" か "test"。

    Returns:
        平均の mAP(%)。
    """
    return float(np.mean([res[f"{d}_{role}"][c]["gap15"]["mAP"] for d, c in SELECT]))


def summary(res: dict, role: str = "val") -> dict:
    """記録用: 選択に使う 3 つの組の [Rank-1, mAP, mINP](gap 15)。

    Args:
        res: evaluate の返り値。
        role: "val" か "test"。

    Returns:
        {"{データセット}_{クラス}": [Rank-1, mAP, mINP]}。
    """
    return {f"{d}_{c}": [round(res[f"{d}_{role}"][c]["gap15"][k], 1) for k in ("rank1", "mAP", "mINP")] for d, c in SELECT}
