"""条件 9(生成画像でのセグメンテーションの事前学習)の voc_val の mask AP の推移の図(README の付録)。

学習の記録(runs/segpre_synth_dinov3_vitb_gtr_ep17.log の [eval] の行)から、エポックごとの voc_val(先頭 500 枚)の mask AP・
APs・APl を描く。出力: results/curves/segpre_synth_voc_val.png。
"""
import re

import common
from lib_common.plots import plot_eval_curves

NAME = "segpre_synth_dinov3_vitb_gtr_ep17"


def main() -> None:
    """記録を読み、図を保存する。"""
    rows = re.findall(r"^\[eval\] epoch (\d+) .*?mask AP ([\d.]+) .*?mask APs ([\d.]+) .*?mask APl ([\d.]+)",
                      (common.RUNS_DIR / f"{NAME}.log").read_text(), re.M)
    series = {k: [(int(r[0]), 100 * float(r[i])) for r in rows] for i, k in ((1, "mask AP"), (2, "mask APs"), (3, "mask APl"))}
    best = max(series["mask AP"], key=lambda p: p[1])
    out = common.RESULTS_DIR / "curves" / "segpre_synth_voc_val.png"
    plot_eval_curves(series, out, "condition 9: voc_val (first 500) during segmentation pretraining on synthetic images",
                     ylabel="AP (%)", legend_outside=True, marks={"mask AP": best})
    print(out.relative_to(common.EXP_DIR), flush=True)


if __name__ == "__main__":
    main()
