"""exp00402: オープンボキャブラリーの自作系(S1〜S4)を、exp00401 の LVIS の split で学習・評価する。

モデルと学習の設定は、exp00105 の速度バランス型の最良(GTR 系 + hybrid encoder、ConvNeXt-T(DINOv3)、後段 G1 + E2(64) + E3)の
学習の記録(results の JSON の config)をそのまま読み、データ・評価・長さ・分類の部分だけを替える:
    学習: lvis_train_10k / 最良の重みを選ぶ: lvis_val(2,500 枚の全部、4 エポックごと = 10 回)/
    test: lvis_test(最後に val で選んだ重みで 1 回だけ。全部で 1 回約 37 分かかるので途中では測らない)/
    長さ: 40 エポック(のべ 40 万枚)/ 評価は LVIS の数え方
メモリ: LVIS には物体が数百個ある画像があり(最大 778 個)、そのまとめでは denoising のクエリ・割り当ての組が非常に多くなる。
    GPU 1 枚(32 GB)に収めるため、方式ごとに 1 回の更新(16 枚)を分けて勾配をためる(MEMORY。計算は同じで、速さだけ変わる)。
    GTR 系は decoder の自己注意を scaled_dot_product_attention にする(注意の重みの表を持たない。計算は同じ)。
    どれも物体の最も多い 32 枚だけのまとめで、学習が通ることを確かめた
方式(--method):
    s1: 分類の線形層を文の特徴との類似度に替える / s2: s1 + 画像と文の特徴の cross-attention / s4: s1 + まとめごとのクラスの絞り込み
    s3: s1 の学習済みの重みで、推論のときだけ凍結した CLIP の分類と掛け合わせる(学習しない。--from で s1 の学習の名前)
    p1: YOLOE-26-seg の方式(自作の YOLO26-seg の分類を、MobileCLIP2-B の文の特徴との類似度に替える)
    p2: FC-CLIP(凍結した CLIP の ConvNeXt-L + 自作の Mask2Former + 推論の掛け合わせ。models/vision_language/fcclip.py)
    p4: SAM 3 型(クラスの名前を 1 つずつプロンプトにする検出器。models/vision_language/sam3.py)
    p5: YOLO-World の seg(自作の YOLO26-seg の首の部分と分類に CLIP ViT-B/32 の文の特徴を取り込む。models/vision_language/yolo_world.py)
    p6: Grounding DINO + Mask DINO 型のマスクの head(BERT の文の特徴を首・クエリの選び方・decoder で混ぜる。
        models/vision_language/grounding_dino.py)

使い方(このフォルダで):
    ../../../.venv/bin/python -u train.py --method s1 --name ov_s1_gtr_light_cnxtt_lvis10k_ep40
    ../../../.venv/bin/python -u train.py --method s3 --from ov_s1_gtr_light_cnxtt_lvis10k_ep40 --name ov_s3_...
    (動作確認: --max-steps 30 --eval-n 20)
"""
import argparse
import json
import shutil

import common
from lib_common.datasets import set_path
from segmentation.instance_segmentation.lib_common.train import YOLO_RECIPE, TrainConfig, evaluate_saved, train

BASE = common.EXP_DIR.parent / "exp00105_backbone" / "results" / "gtr_light_cnxtt_dinov3_cls8_2k_ep100.json"
KEEP = ("arch", "backbone", "size", "batch_size", "lr", "backbone_lr_mult", "weight_decay", "clip", "gtr_encoder",
        "model_kwargs", "gtr_mask_loss", "ema_decay", "ema_tau", "schedule", "flat_frac", "tail_frac", "lrf", "augmentation",
        "num_queries", "eval_resize", "warmup", "compile", "optimizer", "amp", "amp_dtype")  # exp00105 から引き継ぐ項目
METHODS = {"s1": {}, "s2": {"fusion": True}, "s4": {"vocab_size": 50}, "s3": {"clip_ensemble": True},
           "p1": {"yoloe": True}, "p1_official_optim": {"yoloe": True},
           "p1_official_recipe": {"yoloe": True}, "p2": {"fcclip": True},
           "p2_temp100": {"fcclip": True, "init_logit_scale": 100.0},
           "p2_clip_lora": {"fcclip": True, "clip_lora_rank": 16},  # P2 の CLIP の画像の部分を LoRA で学習する版
           "p4": {"prompts_per_image": 8, "eval_chunk": 64},
           "p4_hardtarget": {"prompts_per_image": 8, "eval_chunk": 64, "hard_target": True},  # 割り当てたクエリの教師の値を 1 にした P4
           "p5": {"yolo_world": True, "text_lr_mult": 0.01},
           "p5_frozen_text": {"yolo_world": True, "text_lr_mult": 0.0},  # 文の符号化器を凍結した P5(公式の ultralytics と同じ)
           "p6": {"text_lr_mult": 0.1, "eval_chunk": 40}}
# メモリの設定(方式ごと。grad_accum = 1 回の更新 16 枚を何回に分けるか)。物体の最も多い 32 枚のまとめで確かめた GPU のピーク:
# S 系 24 GB(2 回)、P6 25 GB(4 回)、P4 30 GB(8 回)。P1・P2・P5 は分けなくても 21 GB 以下
SDPA_GTR = {"grad_accum": 2, "sdpa": True}
MEMORY = {"s1": SDPA_GTR, "s2": SDPA_GTR, "s3": SDPA_GTR, "s4": SDPA_GTR, "p4": {"grad_accum": 8}, "p4_hardtarget": {"grad_accum": 8}, "p6": {"grad_accum": 4}}
# P5(YOLO-World の seg):P1 と同じ YOLO_RECIPE + P1_KEEP に、公式の seg の「全部を学習」の設定の最適化(AdamW 2e-4・weight decay
# 0.05・β1 0.9。文の符号化器は学習率 0.01 倍)を重ねる。学習率は公式と同じ直線で 0.01 倍まで下げる(YOLO_RECIPE の linear・lrf)。
# torch.compile は使わない(1 回ごとに文の符号化器に通す名前の数が変わり、形が毎回変わるため)
P5_OPTIM = {"optimizer": "adamw", "lr": 2e-4, "weight_decay": 0.05, "momentum": 0.9, "compile": False}
# P6(Grounding DINO + マスクの head): 学習の仕方は MM-Grounding-DINO の Swin-T の事前学習の設定(AdamW 4e-4 は合計 64 枚のまとめの値
# なので、まとめ 16 枚に比例で 1e-4。weight decay 1e-4、勾配の上限 0.1、backbone と BERT は学習率 0.1 倍、0.1 倍から 1000 回の warmup、
# 19/30・26/30 の所で 0.1 倍、EMA なし)。backbone・画像の大きさ・まとめの大きさ・拡張・評価の変換は S 系と同じ
P6_RECIPE = {"arch": "grounding_dino", "optimizer": "adamw", "lr": 1e-4, "backbone_lr_mult": 0.1, "weight_decay": 1e-4,
             "clip": 0.1, "schedule": "gdino_step", "warmup": 1000, "ema_decay": None, "compile": False}
P6_KEEP = ("backbone", "size", "batch_size", "augmentation", "eval_resize", "amp", "amp_dtype")
# P2(FC-CLIP): 学習の仕方は TrainConfig の既定(公式の Mask2Former・FC-CLIP と同じ AdamW 1e-4・weight decay 0.05・
# 勾配の切り捨て 0.01)。画像の大きさ・まとめの大きさ・拡張はほかの方式と同じ
P2_KEEP = ("size", "batch_size", "augmentation", "amp", "amp_dtype")
# P1(YOLOE-26-seg の方式): 学習の仕方は自作の YOLO26-seg の YOLO_RECIPE(SGD など)。backbone・画像の大きさ・まとめの大きさ・
# 拡張(lsj)・backbone の学習率の倍率は S 系と同じにする
P1_KEEP = ("backbone", "size", "batch_size", "augmentation", "backbone_lr_mult", "amp", "amp_dtype")
# p1_official_optim: P1 の最適化だけを公式の YOLOE の学習(official_yolo.py と同じ AdamW 2e-3・weight decay 0.025・β1 0.9)に替えたもの。
# 自作の P1(3.1)と公式(6.9)の test の差が、最適化と拡張(LSJ / Mosaic。全方式でそろえるため LSJ にしている)のどちらから来るかを分ける
P1_OFFICIAL_OPTIM = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 0.025, "momentum": 0.9}
# p1_official_recipe: 公式のコードで学習した YOLOE(official_yolo.py)の再現の確認用。最適化に加え、拡張(Mosaic、最後の 2 エポックは
# 止める)と warmup(3 エポック = 1,875 回)も公式に合わせる
P1_OFFICIAL_RECIPE = P1_OFFICIAL_OPTIM | {"augmentation": "yolo_mosaic", "close_mosaic": 2, "warmup": 1875}


def main() -> None:
    """引数を読んで学習(s3 は評価だけ)する。"""
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=list(METHODS), required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--from", dest="src", default=None, help="s3: 重みを使う s1 の学習の名前")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--test-every", type=int, default=10)
    p.add_argument("--test-sets", nargs="*", default=[], help="学習の途中に test-every ごとに全部の画像で測るセット")
    p.add_argument("--train-set", default="lvis_train_10k",
                   help="学習のセット(lvis_bal_train_10k = 学習に含まれる / 含まれないクラスの画像の数をそろえた split)")
    p.add_argument("--grad-accum", type=int, default=None, help="1 回の更新 16 枚を何回に分けるか(既定は MEMORY の値)")
    p.add_argument("--no-test-bbox", action="store_true", help="途中の test の評価は mask の AP だけ(RAM を抑える)")
    p.add_argument("--eval-n", type=int, default=2500)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-vram-gb", type=float, default=30.0)  # 1 本ずつ GPU を占有して流す
    p.add_argument("--augmentation", default=None, help="原因の切り分け用: 拡張だけを変える(例 yolo_mosaic)")
    p.add_argument("--close-mosaic", type=int, default=10, help="--augmentation yolo_mosaic のとき、Mosaic を止める最後のエポック数")
    p.add_argument("--warmup", type=int, default=None, help="原因の切り分け用: warmup の回数だけを変える")
    a = p.parse_args()
    base = json.loads(BASE.read_text())["config"]
    recipe = {k: base[k] for k in KEEP if k in base}
    if a.method in ("p1", "p1_official_optim", "p1_official_recipe", "p5", "p5_frozen_text"):
        recipe = YOLO_RECIPE | {k: base[k] for k in P1_KEEP if k in base} | (P5_OPTIM if a.method.startswith("p5") else {}) \
            | (P1_OFFICIAL_OPTIM if a.method == "p1_official_optim" else {}) \
            | (P1_OFFICIAL_RECIPE if a.method == "p1_official_recipe" else {})
    if a.method.startswith("p2"):  # p2_temp100 = P2 の学習した分類の温度の初期値だけ 100 に変えたもの
        recipe = {"arch": "mask2former", "backbone": "convnext_large_d_320.laion2b_s29b_b131k_ft_soup"} | \
            {k: base[k] for k in P2_KEEP if k in base}  # backbone は記録用(FC-CLIP は凍結した CLIP を自分で読む)
    if a.method.startswith("p4"):  # P4(SAM 3 型): 学習の仕方(AdamW・学習率・EMA など)は S 系と同じ。モデルだけ替える
        recipe["arch"] = "sam3_ov"
    if a.method == "p6":
        recipe = P6_RECIPE | {k: base[k] for k in P6_KEEP if k in base}
    if a.augmentation:  # 原因の切り分け用: 拡張だけを変える(yolo_mosaic は公式と同じく最後の close_mosaic エポックで止める)
        recipe |= {"augmentation": a.augmentation, "close_mosaic": a.close_mosaic}
    if a.warmup is not None:  # 原因の切り分け用: warmup の回数だけを変える
        recipe["warmup"] = a.warmup
    mem = MEMORY.get(a.method, {})
    recipe["grad_accum"] = a.grad_accum or mem.get("grad_accum", 1)
    if mem.get("sdpa"):
        recipe["model_kwargs"] = dict(recipe.get("model_kwargs") or {}, sdpa_self_attn=True)
    cfg = TrainConfig(name=a.name, train_json=str(set_path(a.train_set)), out_dir=str(common.RUNS_DIR),
                      results_dir=str(common.RESULTS_DIR), eval_sets=["lvis_val", "lvis_test"], test_sets=a.test_sets, test_bbox=not a.no_test_bbox,
                      test_every=a.test_every, epochs=a.epochs, eval_every=a.eval_every, eval_n=a.eval_n,
                      max_steps=a.max_steps, max_vram_gb=a.max_vram_gb, open_vocab={"method": a.method} | METHODS[a.method], lvis_eval=True,
                      **recipe)
    if a.method != "s3":
        train(cfg)
        return
    # s3: s1 の重みと記録を、この名前の場所に写してから、CLIP との掛け合わせで評価し直す
    src_run, dst_run = common.RUNS_DIR / a.src, common.RUNS_DIR / a.name
    dst_run.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_run / "best.pt", dst_run / "best.pt")
    shutil.copy(common.RESULTS_DIR / f"{a.src}.json", common.RESULTS_DIR / f"{a.name}.json")
    evaluate_saved(cfg)


if __name__ == "__main__":
    main()
