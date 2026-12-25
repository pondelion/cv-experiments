# exp10101: Image captioning のデータ準備

## 目的

Image captioning（中分類 01、番号帯 101xx）で使用する COCO Captions・Karpathy split の取得・配置・対応確認を行う。大分類 1 / 中分類 01 / 小分類 01 に対応する。

## 元データセット

| データセット | train | val | test | 配置 |
|---|---:|---:|---:|---|
| COCO Captions・Karpathy split | 113,287 画像 | 5,000 画像 | 5,000 画像 | [datasets/coco_caption_karpathy](../../../datasets/coco_caption_karpathy/README.md) |

画像と英語 caption は既存の COCO 2017 を再利用し、image ID により Karpathy split へ割り当てる。分割一覧は [Up-Down-Captioner の著者公開ファイル](https://github.com/peteanderson80/Up-Down-Captioner/tree/0b4e8e5e34953bac5f32368503a68be8a84b6866/data/coco_splits) を使用する。学習画像数には元の `restval` を含む。

画像ファイルのコピーは作らない。Karpathy split の train / val / test と、画像の保存先である COCO の train2017 / val2017 は異なる区分である。既存の `train2017/` をそのまま学習セットとして使わない。

## Image captioning 共通 split set

**101xx の学習・zero-shot・fine-tuning・評価は `coco_caption_karpathy_20k_v1` を共通使用する。** 集合の定義元は本実験であり、個別モデルの実行時に画像を抽出し直さない。

| split | 画像数 | captions | 元の集合 | 用途 |
|---|---:|---:|---|---|
| train | 20,000 | 100,054 | Karpathy train | 学習・train-only retrieval/合成テキストの材料 |
| val | 1,000 | 5,004 | Karpathy val | 毎epochの精度評価・設定と最良checkpointの選択 |
| test | 5,000 | 25,010 | Karpathy test | 5 epochsごとの経過確認・学習終了後の最終比較 |

[manifest](split_sets/coco_caption_karpathy_20k_v1/manifest.json)と [train ID](split_sets/coco_caption_karpathy_20k_v1/train_image_ids.json)・[val ID](split_sets/coco_caption_karpathy_20k_v1/val_image_ids.json)・[test ID](split_sets/coco_caption_karpathy_20k_v1/test_image_ids.json)を版管理する。画像はコピーせず、元のcaptionアノテーションを参照する。

### split別のデータセットファイル

`datasets/sets/` のタスク別サブディレクトリ `image_captioning/` に、固定IDに対応する画像情報と全captionアノテーションを含むCOCO形式のJSONを配置する。

| split | ファイル |
|---|---|
| train | [coco_caption_karpathy_20k_v1_train.json](../../../datasets/sets/image_captioning/coco_caption_karpathy_20k_v1_train.json) |
| val | [coco_caption_karpathy_20k_v1_val.json](../../../datasets/sets/image_captioning/coco_caption_karpathy_20k_v1_val.json) |
| test | [coco_caption_karpathy_20k_v1_test.json](../../../datasets/sets/image_captioning/coco_caption_karpathy_20k_v1_test.json) |

各JSONは `images`・`annotations` を持ち、`file_name` は既存のsetと同じく `datasets/` からの相対パスとする。画像はコピーしない。captioningのため、物体検出用のbbox・mask・categoriesは含めない。現在の学習コードは上記manifestの固定IDと元アノテーションを読み込む構成で、これらのJSONと同じ画像・caption集合を使用する。

### この規模を選ぶ理由

captioning は1画像に複数captionが付き、decoder が単語・文法・属性・動作・関係を学ぶ。検出・セグメンテーションの8クラスなどには限定せず、場面と語彙の多様性を残す。20,000画像では100,054組の学習例を確保し、元の全trainより画像・caption数を約82%削減する。

実データで候補規模を比較した結果は次のとおり。語彙は各候補のtrainのみから作り、固定valのtokenを表せる割合を測った。testは規模選定に使わない。

| train画像数 | caption組数 | 語彙数 | val token被覆率 | valの語の種類の被覆率 |
|---|---:|---:|---:|---:|
| 2,000 | 10,005 | 1,439 | 94.24% | 39.00% |
| 5,000 | 25,013 | 2,390 | 96.58% | 56.50% |
| 10,000 | 50,026 | 3,414 | 97.75% | 68.97% |
| 20,000 | 100,054 | 4,769 | 98.51% | 78.32% |
| 113,287 | 566,747 | 10,000 | 99.50% | 92.09% |

1万→2万画像でtoken被覆率は97.75%→98.51%、語の種類は68.97%→78.32%となる。初期比較では2万画像を採用し、頻出語だけでなく低頻度の物体・動作表現を残す。これはAの単語語彙に関する設計上の参考であり、生成精度や各LMのsubword被覆率ではない。将来のデータ量比較でもval/testは固定し、異なるtrain条件は同じ精度表に混ぜない。

### 正式学習の完了条件

全条件で**最大100 epochs、val CIDEr-Dのearly stopping（patience 20 epochs）**を適用する。最低epoch数は設けず、改善が止まった後の不要な学習を避ける。

| 項目 | 条件 |
|---|---|
| 学習量 | 共通train全100,054 caption組を各epochで使用。実効batch 32、最大100 epochs |
| 検証 | 共通val全1,000画像を毎epoch評価。最良checkpointはval CIDEr-Dの最大値で選択 |
| 学習率 | 1,000更新warmup後、val CIDEr-Dが5 epochs改善しなければ0.5倍。下限1e-6 |
| Early stopping | raw CIDEr-Dが0.005超（100倍表示で0.5超）改善しない状態が20 epochs続けば終了。改善時にpatienceをリセット |
| 上限 | 改善が続く場合も100 epochsで終了し、停止理由を記録 |
| test評価 | 5 epochsごとの経過評価はモデル選択に使わない。終了後にval最良checkpointをtest全5,000画像で全指標評価 |

384入力のAで、15 GiB上限・batch 32・画像decode 4 workers・cacheなしの更新速度と使用量を確認した。以下は設定検証の測定値で、精度比較の結果ではない。

| backbone | caption組/秒 | 1更新 | 最大reserved VRAM |
|---|---:|---:|---:|
| 凍結 | 500.1 | 0.064秒 | 0.84 GiB |
| 非凍結 | 196.7 | 0.163秒 | 7.95 GiB |

学習時間はbackbone更新・cache・並行処理で変わるため、各runの実測値を記録する。終了条件は上記のvalに基づく共通規則で統一する。Aの入力は384に固定する。backbone・凍結範囲の比較条件はexp10104で定義する。

<details>
<summary>学習条件を参照した一次資料</summary>

- [M² Transformer 原論文](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cornia_Meshed-Memory_Transformer_for_Image_Captioning_CVPR_2020_paper.pdf)・[著者の学習コード](https://github.com/aimagelab/meshed-memory-transformer/blob/master/train.py): XEとCIDEr最適化を区別し、warmup・val精度・学習率を管理して学習する。
- [MSSA 原論文](https://www.nature.com/articles/s41598-026-40164-8): cross-entropy学習100 epochsと、その後のCIDEr最適化を別段階として報告。異なる特徴・モデルなので、その回数を本実装の収束保証には使わない。
- [SmallCap 著者コード](https://github.com/RitaRamo/smallcap/blob/main/train.py): 既定10 epochsだが、学習済み画像encoder・言語モデルを使う接続部中心の条件。Aのランダム初期化decoderに、その短い設定をそのまま適用する根拠にはしない。

本実験のAはXE基準モデルであり、SCSTなどの追加学習を行った条件と区別して比較する。

</details>

### 固定・検証する条件

- trainとvalは、それぞれ元の集合から `sha256(captioning:42:{split}:{image_id})` の昇順で選ぶ。testはKarpathy test全5,000画像を保持する。選択は画像内容・予測値によらない。
- 画像IDの重複・split間の交差はゼロ。選択画像の元captionは全件保持し、captionを勝手に間引かない。原アノテーション・IDファイルのSHA-256、件数、選択方法をmanifestに固定する。
- Aの語彙は選択したtrain 20,000画像のcaptionだけから作る。LMを使う方式はその既存tokenizerを利用するが、追加学習するcaption集合は同じにする。
- valのCIDEr-D文書頻度は共通1,000画像、testは共通5,000画像から計算する。test画像のプレビューは予測前に6画像を固定し、全モデルで同じ画像を掲載する。
- 実行結果とcheckpointにset名・manifestとIDファイルのハッシュを保存する。別集合・動作確認checkpointの混入はエラーにする。定義変更時は新versionにし、既存比較へ上書きしない。

## 評価指標

| 指標 | 用途 | 定義 |
|---|---|---|
| CIDEr / CIDEr-D | 生成文と複数の参照文の類似度 | TF-IDF で重み付けした n-gram ベクトルを比較。実装・文書頻度・表示倍率を固定 |
| BLEU-4、METEOR、ROUGE-L、SPICE | 文章評価の併記 | n-gram、unigram alignment、LCS、semantic tuple に基づく指標 |
| CHAIR_i / CHAIR_s | object hallucination の補助評価 | 誤った物体言及の割合 / 誤った物体言及を含む生成文の割合 |

[評価指標の計算定義・出典](../../000_common/exp00002_benchmarks_and_metrics/README.md#共通の文章評価指標)を参照。評価実装の版・tokenizer・集計方法は [exp10102](../exp10102_evaluation/README.md) に記載する。生成条件は各モデル比較で固定する。

## 付録: 作成・再検証

リポジトリのルートで次を実行する。標準ライブラリのみを使用する。

```bash
.venv/bin/python vision_language/101_image_captioning/exp10101_dataset_preparation/prepare_dataset.py --download-only
.venv/bin/python vision_language/101_image_captioning/exp10101_dataset_preparation/prepare_dataset.py
```

`--download-only` は著者公開の split 一覧を、スクリプトで指定した commit に固定して保存する。2 行目は既存 COCO アノテーションから split 別の caption JSON を生成する。既存の split・生成済みアノテーションがある場合は上書きせず終了する。取得 URL・commit・SHA-256 は `splits/source.json`、画像・caption 件数と入力・出力の SHA-256 は `validation.json` に記録する。

### 対象範囲

この個別実験の対象はデータ準備。手法・モデルの調査と候補選定は [exp10103](../exp10103_methods_survey/README.md) を参照。モデルの実装・比較は同じ 101xx の別の小分類で管理し、具体的な計画と番号は着手時に決める。



元データの準備後に共通集合を一度作成する。既存のset定義は上書きしない。

```bash
.venv/bin/python vision_language/101_image_captioning/exp10101_dataset_preparation/prepare_dataset.py --build-split-set
.venv/bin/python vision_language/101_image_captioning/exp10101_dataset_preparation/prepare_dataset.py --export-dataset-sets
.venv/bin/python vision_language/101_image_captioning/exp10101_dataset_preparation/prepare_dataset.py --analyze-split-sizes
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py benchmark
```

[語彙被覆率の測定値](split_sets/selection_analysis.json) / [Aの速度測定値](split_sets/throughput_analysis.json)。規模設計の測定であり、モデルの精度比較結果には含めない。
