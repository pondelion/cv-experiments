"""README の表を Markdown で出す: ① ReID の評価、段階 3 の追跡の評価(正解の物体の枠 results/gt/、予測の枠 results/{検出}/)。

追跡の表の列は BoT-SORT の見た目の特徴なし(基準)と、BoT-SORT + 各方式の特徴。結果のファイルがまだない方式の列は出さない。
予測の枠の版の閾値は、手法・データセットごとに val の役のセットで選んだもの(表の下に書く)。
太字は、行の中で(小数 1 桁に丸めた値が)最も高いもの。最後の行は 3 データ(MOT17・DanceTrack の歩行者と KITTI MOTS の車。
ReID の最良の重みを選ぶ値と同じ組)の HOTA の平均。

使い方(このフォルダで):
    ../../.venv/bin/python make_tables.py
"""
import json

import common

# (追跡の手法, 特徴の名前, 表の列の名前)
COLUMNS = [
    ("botsort_noreid", "nofeat", "BoT-SORT(ReID なし)"),
    ("botsort", "dinov3_vitb", "F2(学習なし)"),
    ("botsort", "l0a_dinov3_vitb_mlp_triplet", "L0a"),
    ("botsort", "l0b_sbs_r50_samevideo_infonce", "L0b"),
    ("botsort", "l1_fastreid_sbs_r50", "L1 FastReID SBS"),
    ("botsort", "l2_qdtrack_r50", "L2 QDTrack(予測の枠)"),
    ("botsort", "l2_qdtrack_r50_gtbox", "L2 QDTrack(正解の枠)"),
    ("botsort", "l3_walker_r50", "L3 Walker"),
    ("botsort", "l5_clip_reid_vitb16", "L5 CLIP-ReID"),
    ("botsort", "l6_cluster_contrast_r50", "L6 Cluster Contrast"),
    ("path_consistency", "l8_path_consistency", "L8 Path Consistency(予測の枠)"),
    ("path_consistency", "l8_path_consistency_gtbox", "L8 Path Consistency(正解の枠)"),
    ("botsort", "l10_echo_bid_dinov3_vitb", "L10 ECHO-BID"),
    ("botsort", "l11_vla_reid_agw_r50", "L11 VLA-ReID"),
]
# ① の ReID の評価の表の列(結果の名前, 列の名前)
REID_COLUMNS = [
    ("dinov3_vitb", "F2(学習なし)"), ("l0a_dinov3_vitb_mlp_triplet", "L0a"), ("l0b_sbs_r50_samevideo_infonce", "L0b"),
    ("l1_fastreid_sbs_r50", "L1 FastReID SBS"), ("l2_qdtrack_r50", "L2 QDTrack(予測の枠)"),
    ("l2_qdtrack_r50_gtbox", "L2 QDTrack(正解の枠)"), ("l3_walker_r50", "L3 Walker"), ("l5_clip_reid_vitb16", "L5 CLIP-ReID"),
    ("l6_cluster_contrast_r50", "L6 Cluster Contrast"), ("l8_path_consistency", "L8 Path Consistency(予測の枠)"),
    ("l8_path_consistency_gtbox", "L8 Path Consistency(正解の枠)"), ("l10_echo_bid_dinov3_vitb", "L10 ECHO-BID"),
    ("l11_vla_reid_agw_r50", "L11 VLA-ReID"),
]
# (セット, クラス, 表の行の名前)
ROWS = [("mot17_test", "pedestrian", "MOT17 歩行者"), ("dancetrack_test", "pedestrian", "DanceTrack 歩行者"),
        ("kitti_mots_test", "car", "KITTI MOTS 車"), ("kitti_mots_test", "pedestrian", "KITTI MOTS 歩行者")]
SELECT = [("mot17_test", "pedestrian"), ("dancetrack_test", "pedestrian"), ("kitti_mots_test", "car")]
TH = 0.6  # 段階 3 は正解の枠(確信度は全部 1)なので閾値は固定


PRED = "gtr_cnxtb_dinov3_bighead640s4_frames_cls8_ep100_const"  # 予測の枠の版の検出(exp00003 の保存した検出)


def mean_hota(metrics: dict) -> float:
    """クラスの HOTA の平均(val で閾値を選ぶ値。KITTI MOTS は車と歩行者の平均)。"""
    return sum(m["HOTA"] for m in metrics.values()) / len(metrics)


def val_threshold(detector: str, tracker: str, feature: str, set_name: str) -> str | None:
    """予測の枠の版で、test のセットに使う閾値(同じデータセットの val のセットで、クラスの HOTA の平均が最も高い閾値)。"""
    path = common.RESULTS_DIR / detector / f"{tracker}_{feature}_{set_name.replace('_test', '_val')}.json"
    if not path.exists():
        return None
    v = json.loads(path.read_text())
    return max(v, key=lambda k: mean_hota(v[k]["metrics"])).split("_th")[1]


def load(detector: str, tracker: str, feature: str, set_name: str) -> tuple[dict, str] | None:
    """1 つの結果の (指標({クラス: {指標: 値}}), 閾値)。正解の枠は閾値 TH、予測の枠は val で選んだ閾値。ファイルがなければ None。"""
    path = common.RESULTS_DIR / detector / f"{tracker}_{feature}_{set_name}.json"
    th = f"{TH:g}" if detector == "gt" else val_threshold(detector, tracker, feature, set_name)
    if not path.exists() or th is None:
        return None
    r = json.loads(path.read_text()).get(f"{tracker}_{feature}_th{th}")
    return None if r is None else (r["metrics"], th)


def bold_max(vals: list[float], fmt: str) -> list[str]:
    """丸めた値が行の中で最も高いものを太字にする。"""
    s = [format(v, fmt) for v in vals]
    best = max(float(x) for x in s)
    return [f"**{x}**" if float(x) == best else x for x in s]


def reid_table() -> list[str]:
    """① の ReID の評価(段階 2)の表: results/reid_{名前}.json の test の Rank-1 / mAP / mINP。"""
    D = {n: json.loads((common.RESULTS_DIR / f"reid_{f}.json").read_text()) for f, n in REID_COLUMNS}
    out = ["| データ | 切り出し | gap | " + " | ".join(n for _, n in REID_COLUMNS) + " |", "|---|---|---|" + "---|" * len(REID_COLUMNS)]
    for s, c, name in ROWS:
        for g in (15, 60):
            vals = [[D[n]["sets"][s][c][f"gap{g}"][k] for k in ("rank1", "mAP", "mINP")] for _, n in REID_COLUMNS]
            cols = list(zip(*[bold_max([v[i] for v in vals], ".1f") for i in range(3)]))
            n_crops = D[REID_COLUMNS[0][1]]["sets"][s][c]["n_crops"]
            out.append(f"| {name} | {n_crops:,} | {g} | " + " | ".join(" / ".join(x) for x in cols) + " |")
    out.append("| 3 データの mAP の平均(gap 15。MOT17・DanceTrack の歩行者と KITTI MOTS の車) | — | — | "
               + " | ".join(bold_max([sum(D[n]["sets"][s][c]["gap15"]["mAP"] for s, c in SELECT) / len(SELECT)
                                      for _, n in REID_COLUMNS], ".2f")) + " |")
    return out


def track_table(detector: str) -> list[str]:
    """段階 3 の追跡の評価の表(detector = "gt" は正解の枠、PRED は予測の枠)。予測の枠は表の下に選んだ閾値を書く。"""
    sets = ["mot17_test", "dancetrack_test", "kitti_mots_test"]
    cols = [(n, {s: load(detector, t, f, s) for s in sets}) for t, f, n in COLUMNS]
    cols = [(n, {s: v[0] for s, v in r.items()}, [r[s][1] for s in sets]) for n, r in cols if all(v is not None for v in r.values())]
    out = ["| データ | 指標 | " + " | ".join(n for n, *_ in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for s, c, name in ROWS:
        for k in ("HOTA", "AssA", "IDF1"):
            out.append(f"| {name} | {k} | " + " | ".join(bold_max([m[s][c][k] for _, m, _ in cols], ".1f")) + " |")
    means = [sum(m[s][c]["HOTA"] for s, c in SELECT) / len(SELECT) for _, m, _ in cols]
    out.append("| 3 データの HOTA の平均(MOT17・DanceTrack の歩行者と KITTI MOTS の車) | — | " + " | ".join(bold_max(means, ".2f")) + " |")
    if detector != "gt":
        out += ["", "val で選んだ閾値(MOT17 / DanceTrack / KITTI MOTS): " + "、".join(f"{n} {' / '.join(th)}" for n, _, th in cols)]
    return out


def main() -> None:
    print("\n".join(reid_table()) + "\n")
    print("\n".join(track_table("gt")) + "\n")
    print("\n".join(track_table(PRED)))


if __name__ == "__main__":
    main()
