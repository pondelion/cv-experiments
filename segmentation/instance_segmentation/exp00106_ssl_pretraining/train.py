"""exp00106: 事前学習した重みからの下流の学習(COCO の画像のインスタンスセグメンテーション)。中身は exp00101 の train.py と同じで、
出力だけを exp00106 の runs/・results/ にする(exp00105 の train.py と同じ形)。

README の「事前学習の後の画像セグメンテーションモデル」の構成(exp00105 の gtr_vitb_dinov3_cls8_2k_ep100 と同じ)で、backbone の
初期値だけを条件ごとに替える: --backbone(timm の名前)、事前学習した重みは --init-backbone(runs/{名前}_stage3/teacher_backbone.pt)、
スクラッチは --model-kwargs '{"pretrained": false}'。引数は exp00101 の train.py と同じ。
"""
import runpy

import common

runpy.run_path(str(common.EXP_DIR.parent / "exp00101_arch_comparison" / "train.py"), run_name="__main__")
