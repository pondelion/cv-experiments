"""学習の終わった方式の結果を、README の表と図にする。

結果のファイル(results/{名前}.json。val で選んだ重みでの lvis_val・lvis_test の評価と、学習中の val の推移)を読み、次を作る。

- 標準出力: test(lvis_test = LVIS val の全部)の精度の表(README に貼る Markdown。値は %)
- results/curves/compare_val_mask_ap.png: val(2,500 枚)の mask AP の推移(方式ごとに 1 本。星は選んだエポック)
- results/curves/compare_val_box_ap.png: val の box AP の推移(マスクを出さない公式の YOLO-World を含む)

使い方: `python make_results.py`(このディレクトリで)。
"""
import json

import common
from lib_common.plots import plot_eval_curves

TEST, VAL = "lvis_test", "lvis_val"
# (README の表の名前, 図の凡例の名前, 結果のファイルの名前)。方式の表の順。S3 は S1 の重みを評価し直すだけなので、推移の図には描かない
RUNS = [
    ("S1 分類を文の特徴との類似度に", "S1", "ov_s1_gtr_light_cnxtt_lvis10k_ep40"),
    ("S2 S1 + 画像と文を早めに混ぜる", "S2", "ov_s2_gtr_light_cnxtt_lvis10k_ep40"),
    ("S3 S1 + 凍結した CLIP の画像の特徴", "S3", "ov_s3_gtr_light_cnxtt_lvis10k_ep40"),
    ("S4 S1 + 与える名前を毎回無作為に", "S4", "ov_s4_gtr_light_cnxtt_lvis10k_ep40"),
    ("P1 YOLOE(自作)※2", "P1 YOLOE", "ov_p1_yoloe_bbfix_officialrecipe_cnxtt_lvis10k_ep40"),
    ("P1 YOLOE(公式のコード)", "P1 YOLOE official", "ov_p1_yoloe_official_cnxtt_lvis10k_ep40"),
    ("P2 FC-CLIP ※1", "P2 FC-CLIP", "ov_p2_fcclip_cnxtl_lvis10k_ep40"),
    ("P2 FC-CLIP(偏りのない split)※1", "P2 FC-CLIP (balanced split)", "ov_p2_fcclip_balsplit_cnxtl_lvis10k_ep40"),
    ("P4 SAM 3 型 ※3", "P4 SAM 3", "ov_p4_sam3_hardtarget_cnxtt_lvis10k_ep40"),
    ("P5 YOLO-World(自作)※4", "P5 YOLO-World", "ov_p5_yolo_world_bbfix_cnxtt_lvis10k_ep40"),
    ("P5 YOLO-World(公式のコード。枠だけ)", "P5 YOLO-World official (box)",
     "ov_p5_yolo_world_official_det_adamw_bblr_cnxtt_lvis10k_ep40"),
    ("P6 Grounding DINO + マスクの head", "P6 Grounding DINO", "ov_p6_grounding_dino_cnxtt_lvis10k_ep40"),
]
NO_CURVE = {"S3"}
# 表の下に出す注記(表の名前の ※N と対応)
NOTES = [
    "<details>\n<summary>※1 P2 の逆転(含まれない > 含まれる)は、split を偏りなく作り直すと −9.6 → −1.7 に縮んだ</summary>\n\n"
    "- 元の split の「学習に含まれない」= LVIS の rare(LVIS の train で写っている画像が 1〜10 枚のクラス)\n"
    "- 偏りのない split: 画像の数の順に 4 クラスに 1 つを外した。「学習に含まれない」は 304 クラス(ほかの行の 337 とは別)\n"
    "- 詳細は考察の「P2 で学習に含まれないクラスの方が高い件」\n\n</details>",
    "<details>\n<summary>※2 P1(自作)は、backbone の学習率のバグを直し、学習の仕方を公式の YOLOE に合わせたもの(修正前 3.1)</summary>\n\n"
    "- 最適化(AdamW 2e-3)・データ拡張(Mosaic)・warmup が公式と同じで、ほかの方式(LSJ)と拡張が違う\n"
    "- 修正の経緯と、修正ごとの精度は付録の「P1(自作)の修正の経緯」\n\n</details>",
    "<details>\n<summary>※3 P4 は、分類の教師の値を公式から変えている(割り当てたクエリは 1)。neck と encoder の出力にも正規化を足している</summary>\n\n"
    "- 公式の SAM 3 の分類の損失(IABCE)は、割り当てたクエリの教師の値を確信度と IoU から作る(確信度^0.25 × IoU^0.75)。"
    "一から学習すると、これでは確信度が上がらなかった(公式の公開された学習は、学習済みの SAM 3 からの微調整だけ)\n"
    "- 修正の経緯と、修正ごとの精度は付録の「P4(SAM 3 型)の修正の経緯」\n\n</details>",
    "<details>\n<summary>※4 P5(自作)は、P1 と同じ backbone の学習率のバグを直したもの(修正前 9.1)</summary>\n\n"
    "- 直したのはバグだけで、学習の設定はほかの方式と同じ(LSJ など)\n"
    "- 修正前後の精度は付録の「P5(自作)の修正の経緯」\n\n</details>",
]


def pct(m: dict | None, key: str) -> str:
    """指標の辞書の値を小数 1 桁の % の文字にする(指標がなければ「—」)。"""
    return "—" if m is None else f"{100 * m[key]:.1f}"


def history_points(r: dict, kind: str) -> list[tuple[int, float]]:
    """学習中の val の推移 [(エポック, %), ...](その指標を記録していなければ空)。"""
    return [(h["epoch"], 100 * h[kind]["AP"]) for h in r["history"] if kind in h]


def main() -> None:
    """結果を読み、表を出力して図を保存する。"""
    res = {label: json.loads((common.RESULTS_DIR / f"{name}.json").read_text()) for label, _, name in RUNS}
    legend = {label: short for label, short, _ in RUNS}

    # 学習に含まれないクラス = LVIS の rare(OV-LVIS の分け方)なので、AP_r は「学習に含まれない」の列と同じ値になり、載せない
    print("| 方式 | mask AP 全体 | mask AP 学習に含まれる | mask AP 学習に含まれない | box AP 全体 | "
          "box AP 学習に含まれる | box AP 学習に含まれない | val の最良(エポック) |")
    print("|---|---|---|---|---|---|---|---|")
    for label, r in res.items():
        t = r["eval"][TEST]
        s, b = t.get("segm"), t.get("bbox")
        kind = "segm" if s is not None else "bbox"
        val = dict(history_points(r, kind))
        best = f"{val[r['best_epoch']]:.1f}({r['best_epoch']})" if legend[label] not in NO_CURVE else "S1 の重み"
        print(f"| {label} | {pct(s, 'AP')} | {pct(s, 'AP_base')} | {pct(s, 'AP_novel')} | {pct(b, 'AP')} | "
              f"{pct(b, 'AP_base')} | {pct(b, 'AP_novel')} | {best} |")
    print("\n" + "\n\n".join(NOTES))

    outs = []
    for kind, fname, title, ylabel in (("segm", "compare_val_mask_ap.png", "val (2,500 images) mask AP", "mask AP (%)"),
                                       ("bbox", "compare_val_box_ap.png", "val (2,500 images) box AP", "box AP (%)")):
        series = {legend[k]: history_points(r, kind) for k, r in res.items() if legend[k] not in NO_CURVE}
        series = {k: v for k, v in series.items() if v}
        marks = {k: (res_best, dict(v)[res_best]) for k, v in series.items()
                 for res_best in [next(r["best_epoch"] for lab, r in res.items() if legend[lab] == k)] if res_best in dict(v)}
        out = common.RESULTS_DIR / "curves" / fname
        plot_eval_curves(series, out, title, ylabel=ylabel, legend_outside=True, marks=marks)
        outs.append(out)
    print("\n" + "\n".join(str(p.relative_to(common.EXP_DIR)) for p in outs), flush=True)


if __name__ == "__main__":
    main()
