"""言葉(テキスト)と画像の 2 つのモダリティを入力にするセグメンテーションのモデル(exp004xx)。決まったクラスだけの画像の
モデルは 1 つ上の models/ に、動画のモデルは models/video/ に置く。

004xx の 2 つのタスクをここに置く:
    - オープンボキャブラリー: クラスの名前(単語)で物体を指す(exp00402〜00404)
    - visual grounding: 文で物体を指す(RIS / RES・GRES・reasoning segmentation。exp00405〜)
文の符号化器(CLIP など。特徴は一度計算して保存する)は lib_common/vision_language_encoders.py、評価は lib_common/vision_language_eval.py。

オープンボキャブラリーのモデル(学習では学習に含まれるクラスだけを分類の相手にし、推論では全部のクラス(学習に含まれないクラスを
含む)の名前を与える):
    gtr.py        S1〜S4: 自作の GTR 系の分類を文の特徴との類似度に替えたもの(S2 は文との cross-attention、S4 はまとめごとの絞り込み)
    clip_dense.py S3: 推論で、凍結した CLIP の画像の特徴をマスクの中で平均した分類と掛け合わせる
    yoloe.py      P1: YOLOE-26-seg の方式(自作の YOLO26-seg の分類を、MobileCLIP2-B の文の特徴との内積に替える)
    fcclip.py     P2: FC-CLIP(凍結した CLIP の ConvNeXt-L + 自作の Mask2Former + 推論の掛け合わせ)
    sam3.py       P4: SAM 3 型(クラスの名前を 1 つずつプロンプトにする検出器)
    yolo_world.py P5: YOLO-World の seg(自作の YOLO26-seg の首の部分と分類に、CLIP ViT-B/32 の文の特徴を取り込む)
    grounding_dino.py P6: Grounding DINO + Mask DINO 型のマスクの head
"""
import json
from pathlib import Path

import torch.nn as nn


def build_open_vocab_model(cfg, categories: list[dict]) -> nn.Module:
    """学習の設定(cfg.arch と cfg.open_vocab)から、オープンボキャブラリーのモデルを作る。

    文の特徴は {cfg.out_dir}/text_features/ に保存して使い回す。学習に含まれるクラス = 学習のセット(cfg.train_json)に正解が
    1 つ以上あるクラス。

    Args:
        cfg: lib_common.train.TrainConfig。
        categories: 評価のセットのクラスの一覧(id の順。全部のクラス)。

    Returns:
        モデル(CPU の上)。
    """
    from segmentation.instance_segmentation.lib_common import vision_language_encoders as ovt
    with open(cfg.train_json) as f:
        train_ids = sorted({a["category_id"] - 1 for a in json.load(f)["annotations"]})
    cache = Path(cfg.out_dir) / "text_features" / Path(cfg.eval_sets[0]).name
    ov = cfg.open_vocab
    if cfg.arch == "gtr_seg":  # S1〜S4
        from .gtr import OVGTRSeg
        text = ovt.load_or_build(Path(f"{cache}_clip_b16.pt"), categories)
        return OVGTRSeg(text, train_ids, fusion=ov.get("fusion", False), vocab_size=ov.get("vocab_size", 0),
                        backbone=cfg.backbone, encoder=cfg.gtr_encoder, grad_checkpoint=cfg.grad_checkpoint,
                        **cfg.model_kwargs)
    if cfg.arch == "yolo_seg" and ov.get("yolo_world"):  # P5
        from .yolo_world import YOLOWorldSeg
        return YOLOWorldSeg(categories, train_ids, backbone=cfg.backbone, **cfg.model_kwargs)
    if cfg.arch == "yolo_seg":  # P1
        from .yoloe import YOLOESeg
        text = ovt.load_or_build(Path(f"{cache}_mobileclip2_b.pt"), categories, encoder="mobileclip2_b")
        return YOLOESeg(text, train_ids, backbone=cfg.backbone, **cfg.model_kwargs)
    if cfg.arch == "mask2former":  # P2
        from .fcclip import FCCLIP
        return FCCLIP(categories, train_ids, text_cache=Path(f"{cache}_fcclip_convnext_l.pt"),
                      init_logit_scale=ov.get("init_logit_scale", 1 / 0.07), clip_lora_rank=ov.get("clip_lora_rank", 0))
    if cfg.arch == "grounding_dino":  # P6
        from .grounding_dino import GroundingDINOSeg
        return GroundingDINOSeg(categories, train_ids, cfg.backbone, cfg.size)
    if cfg.arch == "sam3_ov":  # P4
        from .sam3 import SAM3OV
        text = ovt.load_or_build_tokens(Path(f"{cache}_clip_b16_tokens.pt"), categories)
        return SAM3OV(text, train_ids, cfg.backbone, prompts_per_image=ov.get("prompts_per_image", 8),
                      two_stage=ov.get("two_stage", False))
    raise ValueError(f"オープンボキャブラリーの版がないモデルの方式: {cfg.arch}")
