"""自己教師ありの事前学習を 1 つ行う(画像: DINOv3、動画: DoRA・V-JEPA 2.1)。

使い方(例):
    python pretrain.py --method dinov3 --name dinov3_synth_scratch --backbone vit_small_patch16_224
    python pretrain.py --method dinov3 --name dinov3_synth_from_dinov3 --backbone vit_small_patch16_dinov3.lvd1689m --pretrained
    python pretrain.py --method dora --name dora_k400 --backbone deit3_small_patch16_224.fb_in1k --pretrained
    python pretrain.py --method vjepa --name vjepa_k400 --backbone deit3_small_patch16_224.fb_in1k --pretrained

`--set key=value` で各手法の設定(DINOv3Config・DoRAConfig・VJEPAConfig)の項目を上書きする(値は JSON として読む)。
重みは runs/{name}/ に保存する(後の学習の `--init-weights` に渡す)。
"""
import argparse
import json
from pathlib import Path

import common
from lib_common.ssl import dora, vjepa
from lib_common.ssl.dinov3 import train as dinov3


LR_VITL = 1e-3  # vitl_im1k_lin834.yaml の lr
UPDATE_IMAGES = 256  # 1 回の更新の画像の数(全部の段階。DINO・iBOT の Sinkhorn はこの全部でまとめてかける)
GPU_BATCH = {1: 16, 2: 16, 3: 2}  # 1 回に GPU に載せる画像の数(残りは勾配累積。段階 3 は 768 画素で 15 GB に収まる数)
OLD_UPDATE_IMAGES = {1: 16, 2: 16, 3: 2}  # 修正前の 1 回の更新の画像の数(換算の元)
EPOCH_IMAGES = {1: 720, 2: 720, 3: 2000}  # 1 エポックの画像の数(修正前の 45 回 × 16 枚、1,000 回 × 2 枚)


def stage_config(stage: int, name: str) -> dict:
    """公式の DINOv3 の 3 段階(dinov3_vit7b16_{pretrain,gram_anchor,high_res_adapt}.yaml)の設定。値は公式のまま、1 エポックの
    回数 e(公式は 1,000)だけを変える。エポックで書かれた値(warmup の長さ・Gram の先生を更新する時期など)は、全部 e に比例して縮む。
    モデルの大きさで決まる値(head の大きさ・drop path・層ごとの lr の減衰・勾配のクリップ)は ViT-L の設定(vitl_im1k_lin834.yaml。
    DINOv3Config の既定)のままにする。lr も 7B 用の値(5e-5)は小さすぎるので、ViT-L の lr(LR_VITL)を段階 1 の最大にし、段階 2・3 は
    公式の段階 1 との比(3e-5 / 5e-5、1.25e-5 / 5e-5)で決める。1 回の更新の学習率は修正前(1 回 16 / 16 / 2 枚)と同じ値にする。

    1 回の更新は全部の段階で UPDATE_IMAGES 枚(勾配累積)。更新の回数で決まる値は、同じ画像の数を見たときに修正前と同じだけ
    変わるように換算する: 1 エポックの回数 e = EPOCH_IMAGES / UPDATE_IMAGES(四捨五入)、先生の EMA の係数 m → m^(UPDATE_IMAGES /
    OLD_UPDATE_IMAGES)、記録・保存の間隔も同じ比で縮める。

    Args:
        stage: 1(事前学習)・2(Gram anchoring。段階 1 の状態の続き)・3(大きい解像度に慣らす。段階 2 の先生から)。
        name: 学習の名前(段階ごとの保存先は {name}_stage{k})。

    Returns:
        DINOv3Config の上書き。
    """
    e = round(EPOCH_IMAGES[stage] / UPDATE_IMAGES)  # 段階 1・2 は 3、段階 3 は 8
    r = UPDATE_IMAGES / OLD_UPDATE_IMAGES[stage]  # 1 回の更新の画像の数の、修正前との比(16・16・128)
    ema = lambda m: m ** r  # 同じ画像の数で、先生が修正前と同じだけ生徒に近づく係数
    # 1 回の更新の学習率は修正前と同じ値に据え置く(公式の直し方 4·√(枚数 / 1,024) で上がる分 √r を打ち消す)。段階 1 の 1 回 256 枚・
    # 1,500 回の比べで、学習率を 4 倍にすると近傍分類の mIoU が 47.9 → 43.4 に下がり(定数への崩れはどちらもなし)、学習済みの重みからの
    # 学習では学習率が高いほど特徴が崩れたため
    lr = lambda v: v / r ** 0.5
    run = lambda k: str(common.RUNS_DIR / f"{name}_stage{k}")
    const = lambda v: {"start": v, "peak": v, "end": v, "warmup_epochs": 0}
    sched = lambda lr, mom: {"lr": {"start": 0, "peak": lr, "end": lr, "warmup_epochs": 100, "freeze_last_layer_epochs": 5},
                             "weight_decay": const(0.04), "momentum": const(mom),
                             "teacher_temp": {"start": 0.04, "peak": 0.07, "end": 0.07, "warmup_epochs": 100}}
    # 公式の 3 段階に共通: 小さい切り抜きの先頭のトークンは別の LayerNorm、RoPE の座標を 1/2〜2 倍に拡大縮小
    base = dict(epoch_length=e, lr_scaling="sqrt_wrt_1024", batch_size=GPU_BATCH[stage],
                grad_accum=UPDATE_IMAGES // GPU_BATCH[stage], untie_local_cls_norm=True, rope_rescale_coords=2,
                log_every=max(1, round(500 / r)), save_every=max(1, round(5000 / r)))  # 修正前の 500・5,000 回と同じ画像の数ごと
    if stage == 1:
        return base | dict(epochs=1000, schedules=sched(lr(LR_VITL), ema(0.994)), crops={"global_crops_size": 256, "local_crops_size": 112})
    gram = dict(gram_img_level=True, gram_normalize=True, gram_tokens_used="all")
    if stage == 2:
        return base | gram | dict(
            epochs=1200, schedules=sched(lr(LR_VITL * 3 / 5), ema(0.999)), resume=run(1) + "/state.pt",
            crops={"global_crops_size": 256, "local_crops_size": 112, "gram_teacher_crops_size": 512,
                   "gram_teacher_no_distortions": True},  # 公式: Gram の先生への切り抜きには色の揺らぎ・ぼかしをかけない
            reweight_dino_local_loss={"start": 1, "peak": 1, "end": 0.5, "warmup_epochs": 1000, "cosine_epochs": 1},
            gram_loss_weight_schedule={"start": 0, "peak": 0, "end": 2.0, "warmup_epochs": 1000, "cosine_epochs": 1},
            gram_it_load_ema_teacher=1000 * e, gram_update_frequency=10 * e, gram_it_first_update=1010 * e, gram_max_updates=3)
    return base | gram | dict(
        epochs=30, koleo_group_images=16,  # 公式の段階 3 は KoLeo を 16 枚ずつ(koleo_distributed_loss_group_size)
        resume_from_teacher=run(2) + "/teacher.pt", gram_ckpt=run(2) + "/teacher_backbone.pt",
        crops={"gram_teacher_no_distortions": True},  # 大きさは crop_pairs で決める
        schedules={"lr": {"start": 0, "peak": 0, "end": lr(LR_VITL / 4), "warmup_epochs": 0, "cosine_epochs": 10},
                   "weight_decay": const(0.04), "momentum": const(ema(0.999)), "teacher_temp": const(0.07)},
        crop_pairs=[[512, 112, 768, 0.3], [768, 112, 1152, 0.3], [768, 168, 1152, 0.3], [768, 224, 1152, 0.05],
                    [768, 336, 1152, 0.05]],
        reweight_dino_local_loss=const(0.5), gram_loss_weight_schedule=const(1.5), gram_update_frequency=0)


def main() -> None:
    """選んだ方式(--method)の自己教師ありの事前学習を行う。"""
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["dinov3", "dora", "vjepa"])
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", default="vit_small_patch16_224")
    p.add_argument("--pretrained", action="store_true", help="timm の学習済みの重みから始める(追加の事前学習)")
    p.add_argument("--max-files", type=int, default=None, help="使う画像・動画の数(確かめるとき)")
    p.add_argument("--max-steps", type=int, default=None, help="途中で止める step(確かめるとき)")
    p.add_argument("--set", nargs="*", default=[], help="設定の上書き key=value")
    p.add_argument("--images", default="synthetic", choices=["synthetic", "coco2k", "coco_all"],
                   help="画像の事前学習に使う画像: 生成画像 / 下流の学習の coco_train_cls8_2k の 2,000 枚 / COCO の train2017 の全部"
                        "(どれも正解は使わない。評価の val の画像は含まない)")
    p.add_argument("--stage", type=int, default=None, choices=[1, 2, 3],
                   help="公式の DINOv3 の段階(stage_config)。保存先は {name}_stage{k}")
    p.add_argument("--epoch-length", type=int, default=1000, help="1 エポックの回数(--stage のときは stage_config で決める)")
    a = p.parse_args()
    over = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    name = a.name
    if a.stage:
        st = stage_config(a.stage, a.name)
        if "crops" in st:
            st["crops"] = dinov3.CropConfig(**st["crops"])
        over = st | over
        name = f"{a.name}_stage{a.stage}"
    base = dict(name=name, out_dir=str(common.RUNS_DIR), backbone=a.backbone, pretrained=a.pretrained)
    if a.method == "dinov3":
        if a.images == "synthetic":
            files = sorted(str(f) for d in common.SYNTH_IMAGES for f in Path(d).glob("*.jpg"))
        elif a.images == "coco2k":
            sets = common.REPO_ROOT / "datasets/sets/coco_train_cls8_2k.json"
            files = sorted(str(common.REPO_ROOT / "datasets" / im["file_name"]) for im in json.loads(sets.read_text())["images"])
        else:
            files = sorted(str(f) for f in (common.REPO_ROOT / "datasets/coco/train2017").glob("*.jpg"))
        files = files[: a.max_files]
        print(f"画像 {len(files)} 枚({a.images})", flush=True)
        cfg = dinov3.DINOv3Config(**base, max_steps=a.max_steps, **over)
        dinov3.train_dinov3(cfg, dinov3.ImageListDataset(files, cfg.crops))
        return
    files = common.kinetics_files()[: a.max_files]
    print(f"動画 {len(files)} 本", flush=True)
    if a.method == "dora":
        cfg = dora.DoRAConfig(**base, max_steps=a.max_steps, **over)
        dora.train_dora(cfg, dora.VideoClipDataset(files, cfg))
    else:
        cfg = vjepa.VJEPAConfig(**base, **over)
        vjepa.train_vjepa(cfg, vjepa.VideoClips(files, cfg), vjepa.VideoClips(files, cfg, as_image=True), max_steps=a.max_steps)


if __name__ == "__main__":
    main()
