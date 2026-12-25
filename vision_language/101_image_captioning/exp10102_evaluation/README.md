# exp10102: Image captioning の評価指標と評価コード

## 目的

Image captioning（101xx）のモデル比較で使用する評価指標・前処理・集計方法を固定し、保存した生成文を評価する。COCO Captions・Karpathy split を対象に、論文で用いられる文章評価指標と object hallucination の補助指標を計算する。

モデルに依存する生成処理と評価処理を分け、異なるモデルの出力に同じ評価コードを適用する。指標そのものを独自に変更しないため、文章評価は [COCO caption 評価実装](https://github.com/tylin/coco-caption)の [Python 3 移植版](https://github.com/salaniz/pycocoevalcap)と同梱の公式 JAR を利用する。CHAIR は[原著者実装](https://github.com/LisaAnne/Hallucination)の物体語彙・単数化・複合語処理に従う。

## タスクとデータセット

| タスク | データセット | 評価対象 | 正解データ |
|---|---|---|---|
| Image captioning | [COCO Captions・Karpathy split](../../../datasets/coco_caption_karpathy/README.md) | val / test 各 5,000 画像、1 画像につき生成文 1 件 | 各 split の全参照 caption。各 25,010 文 |
| 同上の object hallucination 評価 | 同上 + COCO instance アノテーション | 生成文中の COCO 80 カテゴリへの物体言及 | 対象画像の instance category と、全参照 caption から抽出した物体の和集合 |

val は方式選定・生成条件の調整、test は選定後の比較に使用する。CHAIR 用の instance アノテーションは既存の `instances_train2017.json` と `instances_val2017.json` を参照する。Karpathy split と COCO 2017 の画像保存先の分割は一致しないため、両方のアノテーションが必要となる。

## 評価指標

参照文（reference caption）は人手の説明文、生成文（candidate caption）はモデルが出力した説明文を指す。文章指標は生成文と参照文を比較する。画像のピクセルから事実の正誤を直接判定する指標ではない。

| 指標 / 出力キー | 測るものと定義 | 集計・設定 | 良い方向 |
|---|---|---|---|
| BLEU-1〜4 / `BLEU_1`〜`BLEU_4` | 連続する単語列（n-gram）の一致。生成側の各 n-gram の一致数を、参照文中の最大出現数で clipping した precision を `p_n` とする。`BLEU_N = BP × exp(Σ log(p_n) / N)`（n=1〜N）。短すぎる生成文を BP で減点する | corpus 全体の一致数・生成 n-gram 数を集計。生成長 c、有効参照長 r として、c>r では BP=1、それ以外は `exp(1-r/c)`。各画像で生成文長に最も近い参照長を選び、同距離なら短い方を使う。COCO 実装の微小値処理をそのまま使用 | 高い方がよい |
| METEOR / `METEOR` | 単語・句を exact match、語幹、同義語、paraphrase の規則で対応付ける。対応付けた語から求める precision・recall の重み付き調和平均を、対応の分断が多いほど大きくなる fragmentation penalty で減点する | METEOR 1.5、`-l en -norm`。パラメータ・辞書・複数参照の選択・corpus 集計は公式 JAR に従う。corpus score は文ごとのスコアの単純平均ではなく、JAR の EVAL による集計値 | 高い方がよい |
| ROUGE-L / `ROUGE_L` | 連続していなくても語順が一致する最長の単語列（LCS）の長さ L を用いる。`P=L/生成文長`、`R=L/参照文長`、`F=(1+β²)PR/(R+β²P)` | COCO 実装の β=1.2。各画像で参照文ごとの P と R の最大値をそれぞれ採用して F を求め、画像について平均 | 高い方がよい |
| CIDEr-D / `CIDEr_D` | 1〜4-gram の出現数を TF-IDF で重み付けし、生成文と各参照文のベクトルを比較する。多くの画像の参照文に現れる語句の重みを下げ、参照側の重みによる clipping と文長差の Gaussian penalty を加える | `Cider(n=4, sigma=6.0)`。参照文・n について平均した類似度を実装内で 10 倍し、画像について平均。クラス名は `Cider` だが、処理は CIDEr-D。IDF の文書単位は画像であり、その画像の全参照文をまとめて扱う | 高い方がよい |
| SPICE / `SPICE` | 生成文と参照文を scene graph に変換し、object・attribute・relation の semantic tuple 集合を比較する。対応する tuple 数を M とすると `P=M/生成 tuple 数`、`R=M/正解 tuple 数`、`F1=2PR/(P+R)` | SPICE 1.0 と CoreNLP 3.6.0。複数参照から得た tuple 集合と比較し、`All/f` を画像について平均。カテゴリ別の結果も保存 | 高い方がよい |
| CHAIR_i / `CHAIR_i` | `画像の正解物体集合にない物体への言及数 / 全物体言及数`。例：正解が dog で、生成文が dog と cat に各 1 回言及すると 1/2 | 全画像の言及数を合計した比率。画像別比率の平均ではない。同じ物体語の繰り返しも各出現を数える。全生成文に物体言及がない場合は未定義として `null` | 低い方がよい |
| CHAIR_s / `CHAIR_s` | `誤った物体言及を 1 件以上含む生成文数 / 全生成文数`。同じ文に誤った物体名が複数あっても、その文は 1 件と数える | 空の生成文も分母に含める。CHAIR は物体の存在に関する指標であり、色・個数・位置関係の誤りは測らない | 低い方がよい |

主要な文章評価は CIDEr-D とし、BLEU-4・METEOR・ROUGE-L・SPICE を併記する。CHAIR_i / CHAIR_s は補助評価として別に報告する。

出典: [BLEU 原論文](https://aclanthology.org/P02-1040/)、[METEOR 1.5](https://www.cs.cmu.edu/~alavie/METEOR/README.html)、[COCO ROUGE-L 実装](https://github.com/tylin/coco-caption/blob/master/pycocoevalcap/rouge/rouge.py)、[CIDEr 原論文](https://openaccess.thecvf.com/content_cvpr_2015/html/Vedantam_CIDEr_Consensus-Based_Image_2015_CVPR_paper.html)・[CIDEr-D 計算コード](https://github.com/tylin/coco-caption/blob/master/pycocoevalcap/cider/cider_scorer.py)、[SPICE 原論文](https://arxiv.org/abs/1607.08822)、[CHAIR 原論文](https://aclanthology.org/D18-1437/)。

### 前処理と比較条件

- 文章指標には Stanford PTBTokenizer 3.4.1 の小文字化と、COCO 実装の句読点除去を適用する。
- CHAIR には原文を渡し、NLTK の英語 tokenizer、Pattern の単数化、原著者の同義語・複合語規則を適用する。WordNet による独自の単数化には置き換えない。
- CIDEr-D の文書頻度は評価対象の画像群から計算する。通常は val / test の 5,000 画像全体。明示した subset ではその subset から計算するため、全件評価のスコアと直接比較しない。1 画像のみでは IDF が 0 になり、CIDEr-D も 0 となる。
- `scores` は各実装の値、`scores_x100` はその 100 倍。例：CIDEr-D が 1.20 の場合、100 倍表示は 120。CIDEr-D の値を百分率と呼ばない。
- モデル比較では split、参照文、評価対象 ID、実装の版に加え、画像解像度・入力 prompt・最大生成長・beam / sampling 条件も揃える。生成条件は各モデルの実験で記録する。

## 実装構成

| 配置 | 役割 |
|---|---|
| [evaluate.py](evaluate.py) | Image captioning の評価 CLI。COCO の既定パスと split を設定 |
| [setup_resources.py](setup_resources.py) | 辞書・CoreNLP モデル・Java 互換 JAR の明示的な取得 |
| [check_eval.py](check_eval.py) | 少数の実データで、参照文の再出力と画像の対応をずらした出力を比較 |
| [tests/test_evaluation.py](tests/test_evaluation.py) | ID の検証、公式 scorer との一致、空文、CHAIR の集計規則を確認 |
| [lib_common/captioning/evaluation](../lib_common/captioning/evaluation/) | caption の読込・入力検証、tokenizer、文章評価、CHAIR、結果保存。ほかの captioning 系タスクから再利用する共通処理 |

関数・クラスには Google style の docstring を記載する。評価コードは重みの読込や生成処理を行わず、保存された予測 JSON を入力とする。

## 環境と評価資源の準備

リポジトリのルートで実行する。Python の依存は [requirements.txt](requirements.txt)。既存環境を使う場合は、先に dry-run で依存関係の変更内容を確認する。

```bash
uv pip install --dry-run --python .venv/bin/python -r vision_language/101_image_captioning/exp10102_evaluation/requirements.txt
uv pip install --python .venv/bin/python -r vision_language/101_image_captioning/exp10102_evaluation/requirements.txt
.venv/bin/python vision_language/101_image_captioning/exp10102_evaluation/setup_resources.py
```

PTBTokenizer・METEOR・SPICE は Java を使用する。SPICE の JAR は変更せず、近年の Java で削除された JavaScript engine を Nashorn 15.4 と ASM 7.3.1 で補う。CoreNLP の reflection 用に Java の起動オプションも設定する。

| 追加の評価資源 | 配布サイズ | 配置 |
|---|---:|---|
| CoreNLP 3.6.0 本体 | 7,270,741 bytes | インストール済み `pycocoevalcap/spice/lib/` |
| CoreNLP 3.6.0 モデル | 378,116,526 bytes | 同上 |
| Nashorn 15.4 + ASM 7.3.1 の JAR | 2,531,765 bytes | `vision_language/.cache/caption_evaluation/java_compat/` |
| NLTK punkt_tab 配布 ZIP | 4,319,076 bytes | `vision_language/.cache/caption_evaluation/`。英語の辞書のみ展開 |
| CHAIR 同義語表 | 3,577 bytes | `vision_language/.cache/caption_evaluation/chair/` |

PTBTokenizer・METEOR・SPICE 本体の JAR は pycocoevalcap に同梱される。取得元・サイズ・SHA-256 は `resources.json` に保存する。辞書・一時ファイル・CHAIR の正解物体集合キャッシュは `.cache/` に配置し、Git の対象外とする。評価処理自体は自動ダウンロードを行わない。

## 評価の実行

予測ファイルは COCO result 形式で、`image_id` は整数、`caption` は文字列。1 画像につき 1 行とする。

```json
[
  {"image_id": 11169, "caption": "A person riding a bicycle on a street."}
]
```

この JSON は形式例。通常の評価では split の全 5,000 画像分を用意する。

```bash
.venv/bin/python vision_language/101_image_captioning/exp10102_evaluation/evaluate.py \
  --split val \
  --predictions predictions.json \
  --output metrics.json
```

| オプション | 既定値 / 意味 |
|---|---|
| `--split` | `val`。`test` も選択可能 |
| `--references` | 任意の COCO caption アノテーションを指定。省略時は準備済み Karpathy split |
| `--metrics` | `bleu meteor rouge cider spice chair`。必要な指標だけの指定も可能 |
| `--image-ids` | subset の整数 ID リスト JSON。省略時は split 全件を要求 |
| `--instances` | CHAIR の COCO train2017 / val2017 instance アノテーション |
| `--cache-dir` | `vision_language/.cache/caption_evaluation/`。変更時は資源準備にも同じ値を指定 |
| `--java-heap-mb` | METEOR / SPICE の最大 heap、既定 2,048 MiB。JVM の総使用メモリとは異なる |
| `--timeout` | 各 Java scorer の上限秒数、既定 600 秒 |

予測 ID の欠落・余剰・重複はエラーにする。部分予測を黙って除外しない。空文字列は有効な予測として件数を保存する。subset を指定した場合も、指定した ID と予測の ID の集合が一致することを要求する。

結果には raw / 100 倍表示のスコア、評価件数・画像 ID・参照文数、入力 JSON の SHA-256、scorer の版とハッシュ、画像別スコア、SPICE のカテゴリ別結果、CHAIR の物体言及・誤言及の内訳を保存する。環境固有の絶対パスは保存しない。scorer の失敗をスコア 0 として扱わない。

## 検証

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover \
  -s vision_language/101_image_captioning/exp10102_evaluation/tests -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  vision_language/101_image_captioning/exp10102_evaluation/check_eval.py
```

8 件の自動テストを通過し、BLEU・ROUGE-L・CIDEr-D および METEOR の corpus / sentence score が公式 scorer と一致することを確認した。

`check_eval.py` は Karpathy val の先頭 8 画像について、同じ画像の参照文を再出力する条件と、別画像の参照文を出力する条件を比較する。検証結果は [results/checks](results/checks/) に保存する。これは評価コードの動作確認であり、モデルの性能測定ではない。

8 画像での検証結果（raw 値）は次のとおり。

| 条件 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | SPICE | CHAIR_i | CHAIR_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 同一画像の参照文を再出力 | 1.0000 | 1.0000 | 1.0000 | 2.3632 | 0.4613 | 0.0000 | 0.0000 |
| 別画像の参照文を出力 | 0.0000 | 0.1030 | 0.3023 | 0.0411 | 0.0335 | 0.6667 | 0.7500 |

参照文を再出力しても、CIDEr-D・SPICE は複数の参照文との比較のため満点にはならない。予測の画像対応をずらすと文章指標が低下し、CHAIR が増加することを確認した。

## 対応する実験

| exp | 内容 |
|---|---|
| [exp10101](../exp10101_dataset_preparation/README.md) | COCO Captions・Karpathy split の準備 |
| exp10102 | 評価指標の定義、共通評価コード、CLI と検証 |
| [exp10103](../exp10103_methods_survey/README.md) | 手法・モデル調査と比較候補の選定 |
