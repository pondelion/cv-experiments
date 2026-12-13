"""ReID の特徴の学習の推移の図(README の結果): 学習の記録(runs/train/{名前}/train_log.jsonl)のエポックごとの val(と記録が
あれば test)の選択の値(mAP(gap 15)の、MOT17 の歩行者・DanceTrack の歩行者・KITTI MOTS の車の平均)を、方式ごとに重ねる。
学習なしの F2 は、学習の前(0 エポック)の値を横の線で描く(L0a の学習の前 = F2)。
出力: results/curves/reid_{val,test}_select.png。図の中の文字は英語(字体に日本語がないため)。
"""
import json

import common
from lib_common.plots import plot_eval_curves

RUNS = {"L0a frozen_feature_triplet": "l0a_dinov3_vitb_mlp_triplet", "L0b samevideo_infonce": "l0b_sbs_r50_samevideo_infonce",
        "L1 FastReID SBS": "l1_fastreid_sbs_r50", "L2 QDTrack (pred boxes)": "l2_qdtrack_r50",
        "L2 QDTrack (GT boxes)": "l2_qdtrack_r50_gtbox", "L3 Walker": "l3_walker_r50",
        "L5 CLIP-ReID (stage 2 epochs)": "l5_clip_reid_vitb16", "L6 Cluster Contrast": "l6_cluster_contrast_r50",
        "L8 Path Consistency (pred boxes)": "l8_path_consistency", "L8 Path Consistency (GT boxes)": "l8_path_consistency_gtbox",
        "L10 ECHO-BID": "l10_echo_bid_dinov3_vitb", "L11 VLA-ReID (stage 2 rounds)": "l11_vla_reid_agw_r50"}


def reid_value(r: dict, role: str) -> float | None:
    """記録の ReID の mAP の値。方式の公式の選び方で選ぶ方式(L8)は、val_select がその選ぶ値で、ReID の mAP は val_reid_select。"""
    return r.get(f"{role}_reid_select", r.get(f"{role}_select"))


def main() -> None:
    """記録を読み、val・test の推移の図を保存する。"""
    logs = {k: [json.loads(l) for l in (common.RUNS_DIR / "train" / v / "train_log.jsonl").read_text().splitlines()]
            for k, v in RUNS.items()}
    f2 = next(r for r in logs["L0a frozen_feature_triplet"] if r.get("epoch") == 0)
    chosen = {k: next(r["best_epoch"] for r in L if r.get("done")) for k, L in logs.items()}  # 選んだ重みのエポック
    logs = {k: [r for r in L if "epoch" in r and "val_select" in r] for k, L in logs.items()}  # エポックの終わりの評価の記録
    last = max(r["epoch"] for L in logs.values() for r in L)
    for role in ("val", "test"):
        key = f"{role}_select"
        series = {k: [(r["epoch"], reid_value(r, role)) for r in L if reid_value(r, role) is not None] for k, L in logs.items()}
        series = {k: v for k, v in series.items() if len(v) > 1}  # 途中の記録がない学習は描かない
        if not series:
            continue
        # 選んだ重みのエポックを黒い星で描く
        marks = {k: next((e, v) for e, v in series[k] if e == chosen[k]) for k in series if any(e == chosen[k] for e, _ in series[k])}
        if key in f2:
            series["F2 (no training)"] = [(0, f2[key]), (last, f2[key])]
        out = common.RESULTS_DIR / "curves" / f"reid_{key}.png"
        plot_eval_curves(series, out, f"{role}: mean mAP (gap 15) of MOT17 / DanceTrack / KITTI MOTS car", ylabel="mAP (%)",
                         legend_outside=True, marks=marks)
        print(out.relative_to(common.EXP_DIR), flush=True)


if __name__ == "__main__":
    main()
