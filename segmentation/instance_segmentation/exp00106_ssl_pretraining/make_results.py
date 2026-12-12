"""画像の条件 1〜9 の下流の学習の結果を、README の表と図にする。

結果のファイル(results/{名前}.json。学習の最後に、val で最良のエポックの重みで評価した値と、学習中の val の推移)を読み、
次を作る。

- 標準出力: test(`coco_val_test_cls8`)の精度の表と、クラスごとの mask AP の表(README に貼る Markdown)
- results/curves/compare_down_val_curve.png: val(`coco_val_dev_cls8` の先頭 500 枚)の mask AP の推移(条件ごとに 1 本。星は選んだエポック)
- results/curves/compare_down_per_class.png: クラスごとの test の mask AP(条件ごとの棒)

使い方: `python make_results.py`(このディレクトリで)。
"""
import json

import common
from lib_common.plots import plot_eval_curves, plot_per_class_ap

TEST, VOC = "coco_val_test_cls8", "voc_val_cls8"
# (README の表の条件の名前, 図の凡例の名前, 結果のファイルの名前)。条件の表の順
RUNS = [
    ("1 DINOv3 の学習済みのまま", "1 DINOv3 (as is)", "down_gtr_vitb_dinov3_cls8_2k_ep100"),
    ("1 ImageNet の学習済みのまま", "1 ImageNet-1K (as is)", "down_1b_gtr_vitb_in1k_cls8_2k_ep100"),
    ("2 事前学習なし", "2 scratch", "down_2_gtr_vitb_scratch_cls8_2k_ep100"),
    ("3 生成画像だけで一から", "3 SSL synthetic (from scratch)", "down_3_gtr_vitb_ssl_synth_scratch_cls8_2k_ep100"),
    ("4 ImageNet の学習済みから追加", "4 ImageNet-1K -> SSL synthetic", "down_4_gtr_vitb_ssl_synth_in1k_cls8_2k_ep100"),
    ("5 DINOv3 の学習済みから追加", "5 DINOv3 -> SSL synthetic", "down_5_gtr_vitb_ssl_synth_dinov3_cls8_2k_ep100"),
    ("6 ImageNet の学習済みから COCO(2k)で追加", "6 ImageNet-1K -> SSL COCO 2k", "down_6_gtr_vitb_ssl_coco2k_in1k_cls8_2k_ep100"),
    ("7 DINOv3 の学習済みから COCO(2k)で追加", "7 DINOv3 -> SSL COCO 2k", "down_7_gtr_vitb_ssl_coco2k_dinov3_cls8_2k_ep100"),
    ("8 DINOv3 の学習済みから COCO(全部)で追加", "8 DINOv3 -> SSL COCO all", "down_8_gtr_vitb_ssl_cocoall_dinov3_cls8_2k_ep100"),
    ("9 DINOv3 の学習済みから生成画像でセグメンテーション", "9 DINOv3 -> seg synthetic", "down_9_gtr_vitb_segpre_synth_dinov3_cls8_2k_ep100"),
]


def pct(x: float) -> str:
    """0〜1 の値を、小数 1 桁の % の文字にする。

    Args:
        x: 0〜1 の値。

    Returns:
        "38.6" のような文字。
    """
    return f"{100 * x:.1f}"


def main() -> None:
    """結果を読み、表を出力して図を保存する。"""
    res = {label: json.loads((common.RESULTS_DIR / f"{name}.json").read_text()) for label, _, name in RUNS}
    legend = {label: short for label, short, _ in RUNS}

    # test の精度の表
    print("| 条件 | test mask AP | AP50 / AP75 | APs / APm / APl | box AP | boundary AP | PQ | voc mask AP | val の最良(エポック) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, r in res.items():
        t = r["eval"][TEST]
        s, val = t["segm"], {h["epoch"]: h["segm"]["AP"] for h in r["history"]}
        print(f"| {label} | {pct(s['AP'])} | {pct(s['AP50'])} / {pct(s['AP75'])} | {pct(s['APs'])} / {pct(s['APm'])} / "
              f"{pct(s['APl'])} | {pct(t['bbox']['AP'])} | {pct(t['boundary']['AP'])} | {pct(t['pq']['PQ'])} | "
              f"{pct(r['eval'][VOC]['segm']['AP'])} | {pct(val[r['best_epoch']])}({r['best_epoch']}) |")

    # クラスごとの test の mask AP の表
    classes = list(next(iter(res.values()))["eval"][TEST]["per_class_segm_AP"])
    print("\n| 条件 | " + " | ".join(classes) + " |")
    print("|---|" + "---|" * len(classes))
    for label, r in res.items():
        pc = r["eval"][TEST]["per_class_segm_AP"]
        print(f"| {label} | " + " | ".join(pct(pc[c]) for c in classes) + " |")

    # val の推移の図(星は最良の重みを選んだエポック)
    series = {legend[k]: [(h["epoch"], 100 * h["segm"]["AP"]) for h in r["history"]] for k, r in res.items()}
    marks = {legend[k]: (r["best_epoch"], dict(series[legend[k]])[r["best_epoch"]]) for k, r in res.items()}
    out = common.RESULTS_DIR / "curves" / "compare_down_val_curve.png"
    plot_eval_curves(series, out, "downstream: val (coco_val_dev_cls8 first 500) mask AP", legend_outside=True, marks=marks)

    # クラスごとの test の mask AP の図
    out2 = common.RESULTS_DIR / "curves" / "compare_down_per_class.png"
    plot_per_class_ap({legend[k]: r["eval"][TEST]["per_class_segm_AP"] for k, r in res.items()},
                      next(iter(res.values()))["train_class_images"], out2,
                      "downstream: per-class mask AP (test: coco_val_test_cls8)", legend_outside=True)
    print("\n" + "\n".join(str(p.relative_to(common.EXP_DIR)) for p in (out, out2)), flush=True)


if __name__ == "__main__":
    main()
