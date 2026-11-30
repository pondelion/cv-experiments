# 101: Image captioning

## 目的

画像全体から英語の短い説明文を生成するモデルを実装・比較する。共通のデータ分割と評価コードを使い、caption decoder・画像と言語の接続部・事前学習済みモデルの利用が生成文の精度と object hallucination に与える影響を調べる。

captioning の中心部分は原則スクラッチで実装し、画像 backbone や言語モデルには timm・Transformers などの標準ライブラリを利用する。詳細説明・領域説明などは別の中分類で扱う。

## データセット

| データセット | train | val | test | 画像の扱い |
|---|---:|---:|---:|---|
| [COCO Captions・Karpathy split](../../datasets/coco_caption_karpathy/README.md) | 20,000画像・100,054文 | 1,000画像・5,004文 | 5,000 画像・25,010 文 | 既存 COCO 2017 を再利用 |

共通set `coco_caption_karpathy_20k_v1` の定義・選定根拠・固定IDは [exp10101](exp10101_dataset_preparation/README.md#image-captioning-共通-split-set) を参照。

## 評価指標

| 用途 | 指標 |
|---|---|
| 主な文章評価 | CIDEr-D |
| 併記する文章評価 | BLEU-4、METEOR、ROUGE-L、SPICE |
| object hallucination の補助評価 | CHAIR_i、CHAIR_s |

計算定義・実装・前処理・表示倍率は、下記の評価実験に記載する。

## 個別実験の一覧

| exp | 対象・内容 | 状態 |
|---|---|---|
| [exp10101](exp10101_dataset_preparation/README.md) | COCO Captions・Karpathy split の準備と画像・caption の対応確認 | 完了 |
| [exp10102](exp10102_evaluation/README.md) | 指標の定義・評価コード・入力検証・scorer の検証 | 実装・少数サンプルの検証済み |
| [exp10103](exp10103_methods_survey/README.md) | 最新系を中心とする手法・モデル調査と、スクラッチ実装する候補・公開モデルの選定 | 調査・候補選定済み |
| [exp10104](exp10104_arch_comparison/README.md) | 自作方式のスクラッチ実装・学習、学習済みモデルの zero-shot、学習済みモデルの fine-tuning の 3 区分を比較。評価データとの重複を注記 | Aのtest結果を掲載。その他の候補は順次比較 |
| [exp10105](exp10105_lightweight_models/README.md) | Image captioningの軽量モデル。小型アーキテクチャ・公開モデルの調査と候補整理 | 調査メモ・実装未着手 |

[vision_language 全体](../README.md)
