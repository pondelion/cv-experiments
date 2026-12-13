# exp01004: 2D keypoint detection のアーキテクチャ比較

## 目的

画像から定義されたキーポイントの 2D 座標を推定するモデルを実装し、同じデータ・評価コードで構造と学習目的を比較する。
[exp01003](../exp01003_methods_survey/README.md) の調査を基に、**完全オリジナル自作ベース**・**survey論文参考ベース**・**公式実装ベース**を区別する。
対象カテゴリ・点数・点名・反転時の対応・graph は設定で与え、人体固有の定数をモデルに持たせない。
COCO 人体 17 点は最初の評価データであり、タスクや応用先を人体に限定しない。

## 比較する区分

| 区分 | 作るもの・初期値 | 比較の目的 |
|---|---|---|
| 完全オリジナル自作ベース（O） | 特定論文の再現ではない単純な構成を設計・実装。head・decoder はランダム初期化 | 点表現・座標回帰・補正・関係情報の基準 |
| survey論文参考ベース（P） | 公開コードのロジックを `lib_common` に移植し、共通の timm ResNet50 に接続。初期化も公開コードに合わせる | 論文の設計要素が単純な構成に対して何を変えるか |
| 公式実装ベース（R） | `vendor/` 配下の公式コードを使用し、backbone だけを同じ timm ResNet50 に差し替えて学習 | 自作方式と公式の方式・学習処理の比較 |

全区分とも現在の設定は backbone を含め `pretrained: false`。公式実装も学習対象とし、公開の学習済み pose checkpoint は使用しない。
論文参考方式は、公開コードと同じロジックを `lib_common` に移植する。backbone・点定義・入出力接続など必要な差し替えだけを行い、独自の簡略化はしない。

## 比較対象

比較対象は **24 条件**。公開コードへの準拠を確認していない条件は修正中として区別する。モデル名が共通でも target の異なる条件は別行とする。
実行用の一覧は [comparisons.json](comparisons.json) に置き、ID・config・モデル登録の対応をテストする。

### 完全オリジナル自作ベース

| ID | 方式 | 年 | 自作した部分 | 比較する内容 | config |
|---|---|---|---|---|---|
| O1 | 単一解像度 Gaussian map | — | 最も細かい特徴に局所畳み込みと K-channel head。MSE、最大応答位置 | 点表現の単純な基準 | [plain_heatmap](configs/plain_heatmap.json) |
| O2 | 単一解像度の二値点領域 | — | O1 と同じ構造。点の周辺を円領域として BCE + Dice で学習 | O1 に対する教師表現・損失の違い | [plain_disk](configs/plain_disk.json) |
| O3 | 直接座標・尺度回帰 | — | 空間プーリングと MLP で K 点の座標・尺度。Laplace 尤度 | 空間 map を出さない回帰の基準 | [coordinate_regression](configs/coordinate_regression.json) |
| O4 | Gaussian map + local offset | — | map の最大位置に、そのセルで予測した offset を加算 | 格子の量子化誤差を局所回帰で補う効果 | [offset](configs/offset.json) |
| O5 | 画像特徴 + 設定 graph の座標補正 | — | 期待座標で画像特徴を取り出し、schema の辺で message passing、座標を補正 | 与えた関係構造の効果。人体の辺はモデルに埋め込まない | [graph](configs/graph.json) |

「オリジナル」は構成の出典区分であり、新規性の主張ではない。畳み込み・標準的な損失などの一般的な部品は使用する。

### survey論文参考ベース

年は参照論文の発表年。独立したモデルのほか、損失や decode の差を比較する条件も含む。

| ID | 参考方式・一次資料 | 年 | 比較する機構 | 比較する内容 | config | 状態 |
|---|---|---:|---|---|---|---|
| P1 | [SimpleBaseline](https://arxiv.org/abs/1804.06208) | 2018 | 最深部の特徴から 3 段の転置畳み込み、Gaussian MSE、argmax | O1 に対する学習可能な拡大 decoder | [deconv_heatmap](configs/deconv_heatmap.json) | 公開コード準拠へ修正中 |
| P2a | [U-Net 型 Gaussian map](https://arxiv.org/abs/1505.04597) | 2015 | 複数解像度の lateral skip と上方向の融合、Gaussian MSE | O1・P1 に対する多解像度特徴の融合 | [unet_heatmap](configs/unet_heatmap.json) | 公開コード準拠へ修正中 |
| P2b | [U-Net 型二値点領域](https://arxiv.org/abs/1505.04597) | 2015 | P2a と同じ構造で円領域 BCE + Dice | P2a と教師表現だけを替える比較 | [unet_disk](configs/unet_disk.json) | 公開コード準拠へ修正中 |
| P3 | [SimCC](https://arxiv.org/abs/2107.03332) | 2022 | x/y 軸ごとの座標区間分類、Gaussian target、KL divergence | 2D map と 1D 座標分類の違い | [simcc_plain](configs/simcc_plain.json) | 公開コード準拠へ修正中 |
| P4 | [RTMPose / RTMCC](https://arxiv.org/abs/2303.07399) | 2023 | P3 に gated attention による点 token 間の混合を追加 | 同じ軸分類に対する token 間関係の効果 | [simcc](configs/simcc.json) | 公開コード準拠へ修正中 |
| P5 | [SpatialConfiguration-Net](https://arxiv.org/abs/1908.00748) | 2019 | local response と粗い spatial context を学習し、積で融合 | 局所の見た目と学習した点配置の組み合わせ | [spatial_context](configs/spatial_context.json) | 公開コード準拠へ修正中 |
| P6 | [ProbPose](https://arxiv.org/html/2412.02254v1) | 2025 | sparsemax、画素ごとの期待リスク、空間正則化、期待類似度最大化、存在・可視性・品質 head | Gaussian 形状を教師に強制しない位置分布と点属性の分離 | [probability](configs/probability.json) | 公開コード準拠へ修正中 |
| P7 | [PMPose](https://arxiv.org/html/2601.15200v2) | 2026 | P6 にマスク外の減光とマスク特徴を加算。正解マスクを明示入力 | P6 に対する対象領域の追加情報の効果 | [mask_probability](configs/mask_probability.json) | 公開コード準拠へ修正中 |
| P8 | [Integral Regression](https://arxiv.org/abs/1711.08229) | 2018 | 空間 softmax の期待値から連続座標、map と座標の損失 | P2a の argmax と微分可能な座標の読み出し | [integral](configs/integral.json) | 公開コード準拠へ修正中 |
| P9 | [DSNT](https://arxiv.org/abs/1801.07372) | 2018 | 期待座標の Euclidean loss と Gaussian 分布への JS 正則化 | P8 に対する座標・分布正則化の違い | [dsnt](configs/dsnt.json) | 公開コード準拠へ修正中 |
| P10 | [RLE](https://arxiv.org/abs/2107.11291) | 2021 | O3 と同じ座標・尺度 head に、学習時だけ使う 6 層 RealNVP 残差密度 | O3 に対する学習可能な誤差分布の効果 | [rle](configs/rle.json) | 公開コード準拠へ修正中 |
| P11 | [Heatmap Regression without Soft-Argmax](https://arxiv.org/html/2508.14929v1) | 2025 | 距離 margin を加えた logsumexp から正解付近の score を引く structured loss | P2a に対する学習目的の差。推論は argmax | [structured](configs/structured.json) | 公開コード準拠へ修正中 |
| P12 | [DARK](https://arxiv.org/abs/1910.06278) | 2020 | Gaussian blur、対数 map の勾配・Hessian による Taylor 補正 | P2a と同じ map 学習に対する subpixel decode の効果 | [dark](configs/dark.json) | 公開コード準拠へ修正中 |
| P13 | [ED-Pose](https://arxiv.org/html/2302.01593v1) | 2023 | 対象 box decoder、対象から点 box query への展開と相互作用、Hungarian matching | 画像全体から対象の発見・点集合を同時に予測 | [instances](configs/instances.json) | 公開コード準拠へ修正中 |
| P14a | [Teacher-Reviewer-Student の教師あり対照](https://arxiv.org/html/2501.09565v1) | 2025 | 単一モデルの decoder と penultimate stage の複数段教師あり学習 | P14b と同じ点ラベル 10%・同じ画像・同じ単体 head | [multilevel](configs/multilevel.json) | 公開コード準拠へ修正中 |
| P14b | [Teacher-Reviewer-Student](https://arxiv.org/html/2501.09565v1) | 2025 | 2 student、2 EMA reviewer、相互の弱拡張教師、複数段教師、点周辺 patch mix | P14a に対するラベルを隠した画像の利用。モデル数・計算量も変わる | [teacher_reviewer](configs/teacher_reviewer.json) | 公開コード準拠へ修正中 |
| P15 | [Spatial-Aware Regression](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Spatial-Aware_Regression_for_Keypoint_Localization_CVPR_2024_paper.pdf) | 2024 | 格子の位置を起点に全セルで座標回帰し、selector と回帰品質の統一目的で学習 | O3 に対する位置の事前情報と、O4 に対する全セルの学習可能な選択 | [spatial_regression](configs/spatial_regression.json) | 公開コード準拠へ修正中 |
| P16 | [YOLO26-pose 系](https://arxiv.org/html/2606.03748v1) | 2026 | CSP/PAN、one-to-many / one-to-one head、TAL/STAL、DFL なしの box 回帰、点座標・可視性・尺度、期待リスク + RLE | 画像全体からの密な予測。R1 の公式実装との対比較 | [yolo26](configs/yolo26.json) | 公開コード準拠へ修正中 |

### 公式実装ベース

| ID | 方式・一次資料 | 年 | 公式のまま利用する部分 | 変更する部分 | config |
|---|---|---:|---|---|---|
| R1 | [YOLO26-pose l](https://docs.ultralytics.com/models/yolo26/) | 2026 | `vendor/ultralytics` 8.4.211 の SPPF・C2PSA・PAN・Pose26 head・損失・optimizer・augmentation・checkpoint 選択 | backbone の Conv / C3k2 段を timm `resnet50` に置換。点数・クラスはデータ設定に合わせる | [yolo26_official_r50](configs/yolo26_official_r50.json) |

公式コードはリポジトリ直下の `vendor/` に clone して管理する。本条件は instance segmentation でも使用している既存の `vendor/ultralytics` と、その `TimmBackbone` 拡張を再利用する。公式ソースの写しを `keypoint_detection/` に置かない。

## データセット

| set | split | 画像数 | キーポイント付き対象数 | 用途 |
|---|---|---:|---:|---|
| `coco_keypoints_2k_v1` | train | 2,000 | 5,382 | 構造・損失の学習 |
| 同上 | val | 500 | 1,302 | checkpoint・設定の選択 |
| 同上 | test | 5,000 | 6,352 | 選択後の最終比較 |

[exp01001](../exp01001_dataset_preparation/README.md) の分割を共通利用する。既存画像を参照し、追加取得・複製は行わない。
P14a・P14b は同じ annotation ID の SHA-256 順から下位 10%（最低 1 件）を選び、残りの点座標・可視性・既知点 mask を学習 batch に渡す前に消す。
val / test は隠さない。COCO の元の未ラベル点も負例として扱わない。

## 評価指標・比較条件

[exp01002](../exp01002_evaluation/README.md) の COCO keypoint AP・AR と内訳を使用する。

| 項目 | 条件 |
|---|---|
| backbone | 全方式 timm `resnet50`。公開の pose 学習済み重みは使わない |
| データ | 全方式で同じ train 2,000 枚・val 500 枚・test 5,000 枚 |
| 入力条件 | 正解切り出し・正解マスク付き・画像全体入力を分けて比較 |
| 設定の選択 | val を使用。test は学習中の設定選択に使わない |
| 公開コード準拠 | モデル・target・loss・decode・初期化を照合し、必要な変更だけを記録 |

## 補足

<details>
<summary>公開コードの照合・実装修正の詳細</summary>

公開コードがある方式はその版・ファイルを基準に移植する。コードが見つからないことだけを理由に非公開とは判断しない。非公開と確認できた方式だけ、論文から補う設定・ロジックを記録する。

[取得済み参照コードの commit・ファイル hash](reference_sources.json) と [各条件の実装状態](comparisons.json) を記録する。
許容する差し替えは timm backbone・データの点定義・共通 I/F への接続。活性化・正規化・幅・attention・損失・decode などの独自変更は、必要性を確認できなければ元コードに戻す。

| ID | 照合元 | 現実装の不一致・未確認事項 |
|---|---|---|
| P1 | `vendor/mmpose` | BN/ReLU、decoder 幅、初期化、MSE の重み・reduction を公開コードと未照合 |
| P2a | 公開コードの有無・参照先を確認中 | U-Net の参照公開コードと必要な encoder 差し替え範囲を未確定 |
| P2b | 公開コードの有無・参照先を確認中 | P2a と同じ。二値領域の教師・損失を独自に変更している |
| P3 | `vendor/mmpose` | 軸 target、decode、head の pooling と分類層を公開コードと未一致 |
| P4 | `vendor/mmpose` | ScaleNorm と RTMCCBlock を独自の小型 attention に置換しており不一致 |
| P5 | `vendor/MedicalDataAugmentationTool-HeatmapRegression` | local/context の構造・活性化・補間・損失を著者実装と未一致 |
| P6 | `vendor/ProbPose` | head・損失係数・正則化・decode を著者実装と未一致 |
| P7 | `vendor/BBoxMaskPose` | 現在の参照先に MaskPose と PMPose API が混在。対応する実装ファイルと版を未確定 |
| P8 | `vendor/mmpose` | 座標損失と heatmap 損失の独自の組み合わせ。原コードの loss/target/decode と未一致 |
| P9 | `vendor/dsntnn` | DSNT コアは著者コードと出力・損失・勾配を照合済み。実験全体の条件は引き続き確認中 |
| P10 | `vendor/res-loglikelihood-regression` | flow 幅・構造・初期化・logQ・reduction が著者実装と不一致 |
| P11 | `vendor/regression-without-softarg` | 画像依存 smoothing と Monte Carlo 学習を省略し、margin も不一致 |
| P12 | `vendor/mmpose` | blur・Taylor 補正の差分、境界条件・clamp・座標系を未照合 |
| P13 | `vendor/ED-Pose` | deformable attention・query selection・denoising 等を省略。公開コードと不一致 |
| P14a | 公開コードの有無・参照先を確認中 | TRS の公開コードの有無と対照条件を未確定 |
| P14b | 公開コードの有無・参照先を確認中 | 公開コードの有無が未確定。現実装は論文の交互更新からも変更している |
| P15 | `vendor/SAR` | 著者実装の係数 16・補助 heatmap/GFL・decoder・decode と不一致 |
| P16 | `vendor/ultralytics` | neck/head・TAL/STAL・box/pose loss・progressive loss を独自に簡略化しており不一致 |

</details>

<details>
<summary>学習・評価条件の詳細</summary>

精度は [exp01002](../exp01002_evaluation/README.md) の COCO keypoint AP・AR と内訳を使用する。
正解領域入力・マスク付き・画像全体入力・ラベル量の異なる条件は結果の表を分ける。

| 項目 | 条件 |
|---|---|
| 画像 backbone | 全条件で timm `resnet50`。画像以外の入力を持つ P7 も同じ backbone |
| 初期化 | 全体をランダム初期化。backbone 事前学習を使う場合は別条件 |
| 入力 | 通常は RGB、256×192、ImageNet mean/std。P16・R1 は共通して 256×256、縦横比を保った resize + 値 114 の余白、画素値 / 255 |
| O1〜O5・P1〜P12・P14・P15 | 正解 bbox を縦横比調整・1.25 倍に拡張して切り出す。対象検出は評価に含まない |
| P7 | 上記に正解マスクを追加した条件。予測マスクを使う実用条件とは区別 |
| P13 | bbox を入力せず、画像全体を 256×192 に resize。点付き対象が 0 件の画像も学習・推論に残す。全 query を出力し評価側で順位付け |
| 自作方式の学習設定 | AdamW、lr=0.001、weight decay=0.01、100 epochs、batch=2、cosine、gradient clip=1、seed=42 |
| 公式 R1 の学習設定 | 同じ split・入力サイズ・epochs・batch・seed。optimizer・学習率・拡張・EMA・損失・val fitness は公式の既定。実行引数を保存する |
| 位置教師 | Gaussian の sigma / 二値領域の半径は入力画素で 4。異なる損失の係数は上表に記録 |
| 反転 | 確率 0.5。点ラベルの交換は schema に従う |
| checkpoint | 自作は共通 val AP 最大。R1 は公式の val fitness 最良。test は学習中に自動評価しない |
| 保存 | 設定、分割のハッシュ、履歴、最良・最終 checkpoint。学習可能な損失と EMA reviewer も保存 |
| 速度・メモリ | 未計測。同じ機器・dtype・batch で前処理とモデル本体を分け、複数モデルを使う P14b は全体も測る |

P13・P16・R1 と切り出し方式では入力情報・対象の発見の有無が異なるため、精度差を head だけの差と解釈しない。
COCO 専用 evaluator は点定義を確認して適用し、別対象の schema に自動適用しない。

</details>

<details>
<summary>自作 YOLO と公式 YOLO の比較条件</summary>

| 項目 | P16: 自作 YOLO26 系 | R1: 公式 YOLO26-pose |
|---|---|---|
| backbone・初期値 | timm `resnet50`、ランダム | 同左。vendor の adapter で `pretrained=False` を明示 |
| データ・入力 | 共通 split、256×256、RGB / 255、letterbox | 同左。学習は公式の拡張を使用、最終推論は `rect=False` で正方形に揃える |
| neck・head | 公開コード同一ロジックへ修正中 | 公式 l の neck・Pose26 head |
| 学習 | 共通 engine と自作 loss・progressive 重み | 公式 trainer・loss・optimizer・augmentation・EMA |
| 最良の重み | 共通 val AP | 公式 val fitness |
| 最終評価 | 検出 score、上位 100、NMS なし、共通 COCO evaluator | 同じ評価条件。公式が元画像座標へ戻した点と score を変換 |
| 実装の確認 | 人工データ検査のみ。公開コードとの一致は未確認 | YAML の接続と metadata 変換、mock API による train / predict の委譲を確認 |

R1 は公式の学習処理も含む比較であり、差をアーキテクチャだけの効果とは解釈しない。AMP は重み取得を伴う自動確認を避けるため無効、workers=0・plots=False とする。`YOLO_AUTOINSTALL=False`・`YOLO_OFFLINE=1` を設定し、使用する公式版・主要ソースの SHA-256・実行時の学習引数を保存する。

</details>

<details>
<summary>実装構成</summary>

[lib_common/keypoints](../lib_common/keypoints/README.md) にデータ・モデル・損失・後処理・学習推論を分けて置く。
実験ディレクトリは比較一覧・config・CLI・軽量テストを持つ。

| 境界 | I/F |
|---|---|
| backbone | `forward(images) -> list[Tensor]`、`channels`・`strides` は timm metadata から取得 |
| モデル | `forward(images, masks=None) -> KeypointOutput`。必須の正規化座標・confidence と、損失用の追加出力 |
| 対象集合 | P13・P16 の座標は B×Q×K×2、通常は B×K×2。データ adapter が可変対象数を padding し mask を返す |
| 損失 | `forward(output, targets) -> dict[str, Tensor]`。全方式で `total` と名前付きスカラー |
| 状態更新 | `update_state()`。通常は何もしない。P14b は optimizer の更新後に EMA reviewer を更新 |
| 学習・推論 | 自作は共通 engine、画像全体入力は専用 adapter。R1 は `integrations/ultralytics/` から公式 API に委譲し、出力は共通 COCO 評価に接続 |

</details>

<details>
<summary>実行方法</summary>

リポジトリ直下の `.venv` を使用する。config の確認は torch・画像・モデルを読み込まない。

```bash
.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py describe \
  --config keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/configs/rle.json
```



`--execute` を明示した場合だけモデルを実行する。device 既定値は CPU、CPU threads=1、DataLoader workers=0。
出力先は新しいディレクトリを指定する。

```bash
.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py train \
  --config keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/configs/rle.json \
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/results/rle \
  --device cuda:0 --execute

.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py predict \
  --checkpoint keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/results/rle/best.pt \
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/results/rle_test \
  --split test --device cuda:0 --execute
```


公式 R1 も同じ CLI を使う。`predict` は公式 checkpoint を識別するため、元の `--config` を明示する。

```bash
.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py train \
  --config keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/configs/yolo26_official_r50.json \
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/yolo26_official_r50 \
  --device cuda:0 --execute

.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py predict \
  --config keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/configs/yolo26_official_r50.json \
  --checkpoint keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/yolo26_official_r50/weights/best.pt \
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/yolo26_official_r50_test \
  --split test --device cuda:0 --execute
```

</details>

<details>
<summary>実装状態・軽量検査の記録</summary>

| 対象 | 状態 | 実データでの学習・評価 |
|---|---|---|
| O1〜O5 | 人工データによる実装確認済み | 未実施 |
| P1〜P16 | 公開コードとの照合・準拠修正中。比較実行は未解禁 | 未実施 |
| R1 | 公式実装への接続と mock 検査済み。実モデル未確認 | 未実施 |

数値計算のテストと公開コードへの準拠を区別する。現時点で全方式の実装修正は完了していない。

35 テスト成功。うち公開コードとの数値照合は DSNT の forward・loss・gradient を確認。残りの smoke test は公開コードとの一致を保証しない。Ruff（Google style docstring を含む）・pycodestyle（79 文字）で検査する。

```bash
timeout 45s nice -n 19 .venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/tests/run_checks.py
```

検査は CPU 1 スレッド・CUDA 無効・低優先度で実施する。人工テンソルとメモリ上で生成した画像だけを使い、実 backbone の生成や実画像の読み込みは行わない。
RLE の学習可能な損失の optimizer / checkpoint 接続は、人工 batch の 1 step で確認する。
精度や原論文との同等性、人物以外の対象への有効性は未検証。

</details>

<details>
<summary>座標・スコア・ラベルの扱い</summary>

- 座標は x/y 順、画素中心を `(x + 0.5) / width`、`(y + 0.5) / height` で正規化。全構成で同じ切り出しの逆変換を使う。
- 点の confidence は方式ごとの順位付け用のスコアで、校正済みの確率とは扱わない。P6・P7 は presence × quality を使い、遮蔽点を visibility だけで棄却しない。
- 通常のインスタンス score は全点 confidence の平均 × bbox score。正解 bbox では bbox score=1、P13 は予測 objectness を使う。P16・R1 は共通して検出の score を使い、visibility の低い点だけを理由に対象の順位を下げない。
- 点の「未知」「ラベルありだが遮蔽」「領域外」を別の mask で扱う。点の損失は既知かつ領域内が対象。presence は既知点の領域内外で学習する。
- COCO 以外で表示する補助誤差は、x/width・y/height の Euclidean 距離の平均。P13 は bbox の Hungarian 対応後に計算する。データ固有の NME / PCK とは呼ばない。

</details>

[2D keypoint detection](../README.md)
