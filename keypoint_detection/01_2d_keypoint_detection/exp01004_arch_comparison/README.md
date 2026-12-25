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
| survey論文参考ベース（P） | 論文と公式コードを参考に、`lib_common` に一から自作で実装し、共通の timm ResNet50 に接続。公式コードは写さない | 論文の設計要素が単純な構成に対して何を変えるか |
| 公式実装ベース（R） | `vendor/` 配下の公式コードを使用し、backbone だけを同じ timm ResNet50 に差し替えて学習 | 自作方式と公式の方式・学習処理の比較 |

backbone は全条件で timm `resnet50` の ImageNet pretrained に統一する。初期重みを変える比較は行わない。どの条件でも公開の学習済み pose checkpoint は使用しない。

実装の決まり:

- 自作（O 系・P 系）は、論文と公式コードを読んで、`lib_common` に一から実装する。公式コードのファイル・関数を写したり、写したものの名前や書き方だけを変えたりしない。公式のライセンスのファイルも自作の側に置かない
- P 系は、コードは独自に書くが、ロジック（構造・損失・教師の作り方・復元の仕方・初期化）は公式コードと同じにする。backbone・点定義・入出力の接続は共通のものに替える。それ以外を変えてよいのは、精度に影響しない範囲の違いか、修正が必要な場合だけで、変えた所とその理由を記録する
- 公式と同じになっているかは、同じ入力で公式コードと出力・勾配が一致するかのテスト（`tests/`）で確かめる。テストの中でだけ `vendor/` の公式コードを読み込む
- 自作のコードは、学習・推論のどちらでも `vendor/` の公式コードに依存しない
- 公式実装ベース（R 系）だけが `vendor/` に clone した公式コードをそのまま使う（backbone の差し替えだけ行う）

## 比較対象

比較対象は **25 条件**。公式コードを参考にした自作と、対応する公開コードが見つからない方式の論文だけからの自作を区別する。モデル名が共通でも target の異なる条件は別行とする。
実行用の一覧は [comparisons.json](comparisons.json) に置き、ID・config・モデル登録の対応をテストする。

> **構成と評価条件：** 「2段階構成」は枠検出 → 切り出し画像からのキーポイント推定を指す。本実験では枠検出を実行せず、GT（正解）の枠を使用するため、検出漏れ・誤検出・枠の位置ずれを評価に含まない。「一体型」は画像全体から対象の枠とキーポイントを予測する。2段階構成は正解の枠を与えられる分、一体型より有利な評価条件であり、両者の AP を同条件の精度として直接順位付けしない。P7 はさらに正解マスクも使用する。

### 完全オリジナル自作ベース

| ID | 方式 | 年 | 構成 | 自作した部分 | 比較する内容 | config |
|---|---|---|---|---|---|---|
| O1 | 単一解像度 Gaussian map | — | 2段階構成 | U-Net decoder で全段の特徴を融合した stride 4 の map に K-channel head。MSE、最大応答位置 | 点表現の単純な基準 | [plain_heatmap](configs/plain_heatmap.json) |
| O2 | 単一解像度の二値点領域 | — | 2段階構成 | O1 と同じ構造。点の周辺を円領域として BCE + Dice で学習 | O1 に対する教師表現・損失の違い | [plain_disk](configs/plain_disk.json) |
| O3 | 直接座標・尺度回帰 | — | 2段階構成 | 空間プーリングと MLP で K 点の座標・尺度。Laplace 尤度 | 空間 map を出さない回帰の基準 | [coordinate_regression](configs/coordinate_regression.json) |
| O4 | Gaussian map + local offset | — | 2段階構成 | O1 と同じ map の最大位置に、そのセルで予測した offset を加算。offset head は勾配を止めた特徴で学習 | 格子の量子化誤差を局所回帰で補う効果 | [offset](configs/offset.json) |
| O5 | 画像特徴 + 設定 graph の座標補正 | — | 2段階構成 | O1 と同じ map の最大応答位置で画像特徴を取り出し、schema の辺で message passing、座標を補正 | 与えた関係構造の効果。人体の辺はモデルに埋め込まない | [graph](configs/graph.json) |

「オリジナル」は構成の出典区分であり、新規性の主張ではない。畳み込み・標準的な損失などの一般的な部品は使用する。

### survey論文参考ベース

年は参照論文の発表年。独立したモデルのほか、損失や decode の差を比較する条件も含む。

| ID | 参考方式・一次資料 | 年 | 構成 | 比較する機構 | 比較する内容 | config | 状態 |
|---|---|---:|---|---|---|---|---|
| P1 | [SimpleBaseline](https://arxiv.org/abs/1804.06208) | 2018 | 2段階構成 | 最深部の特徴から 3 段の転置畳み込み、Gaussian MSE、argmax | O1 に対する学習可能な拡大 decoder | [deconv_heatmap](configs/deconv_heatmap.json) | 自作・公式と数値照合済み |
| P2a | [U-Net 型 Gaussian map](https://arxiv.org/abs/1505.04597) | 2015 | 2段階構成 | 複数解像度の lateral skip と上方向の融合、Gaussian MSE | O1・P1 に対する多解像度特徴の融合 | [unet_heatmap](configs/unet_heatmap.json) | 自作・公式と数値照合済み |
| P2b | [U-Net 型二値点領域](https://arxiv.org/abs/1505.04597) | 2015 | 2段階構成 | P2a と同じ構造で円領域 BCE + Dice | P2a と教師表現だけを替える比較 | [unet_disk](configs/unet_disk.json) | 自作・公式と数値照合済み |
| P3 | [SimCC](https://arxiv.org/abs/2107.03332) | 2022 | 2段階構成 | x/y 軸ごとの座標区間分類、Gaussian target、KL divergence | 2D map と 1D 座標分類の違い | [simcc_plain](configs/simcc_plain.json) | 自作・公式と数値照合済み |
| P4 | [RTMPose / RTMCC](https://arxiv.org/abs/2303.07399) | 2023 | 2段階構成 | P3 に gated attention による点 token 間の混合を追加 | 同じ軸分類に対する token 間関係の効果 | [simcc](configs/simcc.json) | 自作・公式と数値照合済み |
| P5 | [SpatialConfiguration-Net](https://arxiv.org/abs/1908.00748) | 2019 | 2段階構成 | 5x5 local appearance、他点のみの15x15 spatial context、固定線形拡大、積で融合 | 局所の見た目と学習した点配置の組み合わせ | [spatial_context](configs/spatial_context.json) | 自作・公式と数値照合済み |
| P6 | [ProbPose](https://arxiv.org/html/2412.02254v1) | 2025 | 2段階構成 | sparsemax、画素ごとの期待リスク、空間正則化、期待類似度最大化、存在・可視性・品質 head | Gaussian 形状を教師に強制しない位置分布と点属性の分離 | [probability](configs/probability.json) | 自作・公式と数値照合済み |
| P7 | [PMPose](https://arxiv.org/html/2601.15200v2) | 2026 | 2段階構成 | P6 と同じ確率 head、RGB 空間でマスク外の背景を .75 倍に減光。正解マスクを明示入力 | P6 に対する対象領域の追加情報の効果 | [mask_probability](configs/mask_probability.json) | 自作・公式と数値照合済み |
| P8 | [Integral Regression](https://arxiv.org/abs/1711.08229) | 2018 | 2段階構成 | 公開の deconv head、空間 softmax の期待座標、座標のみの Smooth L1 | P2a の argmax と微分可能な座標の読み出し | [integral](configs/integral.json) | 自作・公式と数値照合済み |
| P9 | [DSNT](https://arxiv.org/abs/1801.07372) | 2018 | 2段階構成 | 期待座標の Euclidean loss と Gaussian 分布への JS 正則化 | P8 に対する座標・分布正則化の違い | [dsnt](configs/dsnt.json) | 自作・公式と数値照合済み |
| P10 | [RLE](https://arxiv.org/abs/2107.11291) | 2021 | 2段階構成 | 空間平均と正規化 Linear の座標 head、sigmoid 尺度、64幅6段 RealNVP・著者の RLE loss | O3 に対する学習可能な誤差分布の効果 | [rle](configs/rle.json) | 自作・公式と数値照合済み |
| P11 | [Heatmap Regression without Soft-Argmax](https://arxiv.org/html/2508.14929v1) | 2025 | 2段階構成 | 輪郭由来PCA smoothing、radial距離margin、10回samplingのstructured loss | P2a に対する学習目的の差。推論は argmax | [structured](configs/structured.json) | 自作・公式と数値照合済み |
| P12 | [DARK](https://arxiv.org/abs/1910.06278) | 2020 | 2段階構成 | Gaussian blur、対数 map の勾配・Hessian による Taylor 補正 | P2a と同じ map 学習に対する subpixel decode の効果 | [dark](configs/dark.json) | 自作・公式と数値照合済み |
| P13 | [ED-Pose](https://arxiv.org/html/2302.01593v1) | 2023 | 一体型 | 対象 box decoder、対象から点 box query への展開と相互作用、Hungarian matching | 画像全体から対象の発見・点集合を同時に予測 | [instances](configs/instances.json) | 自作・公式と数値照合済み |
| P14a | [Teacher-Reviewer-Student の教師あり対照](https://arxiv.org/html/2501.09565v1) | 2025 | 2段階構成 | SimpleBaselineの最後/最後から2番目のfeatureを独立deconvで教師あり学習 | P14b と同じ点ラベル 10%・同じ画像・同じ単体 head | [multilevel](configs/multilevel.json) | 論文から実装（対応する公開コード未発見） |
| P14b | [Teacher-Reviewer-Student](https://arxiv.org/html/2501.09565v1) | 2025 | 2段階構成 | 2 student、2 EMA reviewer、相互の弱拡張教師、複数段教師、同一画像の5点周辺patchを平均して戻すKeypoint-Mix | P14a に対するラベルを隠した画像の利用。モデル数・計算量も変わる | [teacher_reviewer](configs/teacher_reviewer.json) | 論文から実装（対応する公開コード未発見） |
| P15 | [Spatial-Aware Regression](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Spatial-Aware_Regression_for_Keypoint_Localization_CVPR_2024_paper.pdf) | 2024 | 2段階構成 | 公開 deconv、location-minus-offset、正規化selector、係数16の品質mixtureと補助Gaussian/GFL | O3 に対する位置の事前情報と、O4 に対する全セルの学習可能な選択 | [spatial_regression](configs/spatial_regression.json) | 自作・公式と数値照合済み |
| P16 | [YOLO26-pose 系](https://arxiv.org/html/2606.03748v1) | 2026 | 一体型 | CSP/PAN、one-to-many / one-to-one head、TAL/STAL、DFL なしの box 回帰、点座標・可視性・尺度、OKS loss + RLE | 画像全体からの密な予測。R1 の公式実装との対比較 | [yolo26](configs/yolo26.json) | 自作・公式と数値照合済み |
| P17 | [ALIKED DKD 部品](https://github.com/Shiaoming/ALIKED/blob/main/nets/soft_detect.py) | 2023 | 2段階構成 | NMS・境界除外・局所 soft-argmax・補間スコア・スコア分散度 | 点種別ごとの map に各 top-1 を適用。Gaussian MSE + 座標 Smooth L1。ALIKED 全体の再現ではない | [dkd](configs/dkd.json) | DKD 部品を自作・公式と数値照合済み |

<details>
<summary>12/25 の自作への書き直しと、学習時のコードとの関係</summary>

- 12/22〜12/24 の学習に使ったコードは、一部が公式コードの写しに近かった。12/25 に公式を参考にして一から書き直した。
- 書き直した部品は、MSRA 教師・復元、RTMCC block、確率 map の復元、RealNVP、YOLO26（neck・head・TAL・loss）、ED-Pose（model・denoising・loss）。
- 書き直し後のコードは、学習時のコードと同じ重み・同じ乱数で、出力・損失・勾配が一致する（例: YOLO26 の損失は相対差 6e-6 以下・学習時出力は 4e-5 以下、ED-Pose の損失・出力は 1e-5 以下）。P13・P16 の保存済み best checkpoint は書き直し後のコードにそのまま読み込める。このため学習結果はそのまま有効。
- 書き直し後のコードで、P16 以外の全条件の保存済み best checkpoint を評価し直した。保存済みの AP・AR と完全に一致した。P13 だけ test AP が 1.14 → 1.13 になった。学習時のコードのままでも deformable attention を CUDA kernel から PyTorch 版に替えるだけで同程度動くので、bf16 評価での計算順の差による。
- P16: 学習時のコードでは、bf16 の評価中に点座標を bf16 のまま復元していた。そのため 128px を超える座標が整数に丸められていた。書き直し後は座標を float32 で復元する。この修正の影響は小さい。学習時の best checkpoint を修正後のコードで評価すると、test AP は 7.88 → 7.87 だった。
- P16 は修正後のコードで学習し直し、表の値（test AP 8.18）に差し替えた。書き直しでモジュールの作成順が変わったので、同じ seed でも初期重みの乱数が変わる。学習時と同じ初期重みから始めても、勾配がほぼ 0 の BN bias で計算順による符号の差が AdamW で増幅され、1 step 目から学習の軌跡が分かれる。同じ設定の学習3回の test AP は、学習時 7.88、学習し直し 8.18、学習時と同じ初期重みから学習し直し 9.09。
- P13: 公式の COCO 設定は2クラス、本実験は人物の1クラス（学習時から同じ）。deformable attention は公式 CUDA kernel を使わず、公式の PyTorch 版と同じ grid_sample の計算にした。出力は一致するが、学習速度への影響はまだ測っていない。

</details>

### 公式実装ベース

| ID | 方式・一次資料 | 年 | 構成 | 公式のまま利用する部分 | 変更する部分 | config |
|---|---|---:|---|---|---|---|
| R1 | [YOLO26-pose l](https://docs.ultralytics.com/models/yolo26/) | 2026 | 一体型 | `vendor/ultralytics` 8.4.211 の SPPF・C2PSA・PAN・Pose26 head・損失・optimizer・augmentation・checkpoint 選択 | backbone の Conv / C3k2 段を timm `resnet50` に置換。点数・クラスはデータ設定に合わせる | [yolo26_official_r50](configs/yolo26_official_r50.json) |
| R2 | 公式 YOLO26-pose l / GT crop | 2026 | 枠検出→キーポイント（GT枠入力） | R1と同じ公式モデルを共通GT cropで学習・評価。GT枠で対象を与える有利な条件 | crop 256×192・余白1.25倍。公式入力は256×256 letterbox | [yolo26_official_r50_gtcrop](configs/yolo26_official_r50_gtcrop.json) |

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
| backbone | 全方式 timm `resnet50`・ImageNet pretrained。公開の pose 学習済み重みは使わない |
| データ | 全方式で同じ train 2,000 枚・val 500 枚・test 5,000 枚 |
| 入力条件 | 正解切り出し・正解マスク付き・画像全体入力を分けて比較 |
| 設定の選択 | val を使用。test は学習中の設定選択に使わない |
| 公開コード準拠 | モデル・target・loss・decode・初期化を照合し、必要な変更だけを記録 |

## 結果

<!-- KEYPOINT_RESULTS_START -->
### ① test セットの精度

学習 2,000 枚。val 最良重みを共通 test 5,000 枚で評価。AP・AR は raw 値の 100 倍。

#### 正解 bbox の切り出し / ImageNet backbone / 最大 100 epochs

| ID・run | seed | 選択 epoch | val AP | test AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|---:|---:|---:|
| [R2 / yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100](results/yolo26_official_l_gtcrop_r50_coco_kpt_2k_v1_256x256_imagenet_ep100.json) | 42 | 45 | 35.08 | 32.98 | 67.04 | 28.65 | 36.93 |
| [O1 / plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/plain_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 95 | 43.42 | 42.27 | 74.45 | 41.87 | 47.44 |
| [O2 / plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 60 | 40.75 | 38.57 | 71.49 | 36.99 | 46.12 |
| [O3 / coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/coordinate_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 65 | 30.49 | 28.32 | 61.14 | 22.98 | 34.72 |
| [O4 / offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 95 | 44.05 | 42.95 | 74.52 | 42.53 | 48.09 |
| [O5 / graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/graph_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 80 | 43.66 | 41.85 | 72.61 | 42.74 | 46.99 |
| [P9 / dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/dsnt_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 81 | 13.33 | 11.67 | 37.99 | 3.65 | 21.58 |
| [P17 / dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/dkd_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 96 | 42.25 | 40.95 | 72.69 | 40.34 | 45.67 |
| [P2b / unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/unet_heatmap_disk_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 90 | 40.56 | 38.34 | 70.20 | 36.13 | 44.73 |
| [P14b / teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/teacher_reviewer_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 10 | 27.37 | 25.96 | 59.84 | 19.50 | 30.20 |
| [P7 / mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/mask_probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 40 | 35.63 | 34.02 | 69.04 | 30.09 | 39.15 |
| [P10 / rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 83 | 35.80 | 33.95 | 67.64 | 30.07 | 39.14 |
| [P12 / dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/dark_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 85 | 43.30 | 41.72 | 74.09 | 41.31 | 46.44 |
| [P8 / integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/integral_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 85 | 23.47 | 23.04 | 53.79 | 15.86 | 38.49 |
| [P1 / deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/deconv_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 72 | 41.63 | 40.60 | 73.93 | 39.18 | 45.36 |
| [P2a / unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/unet_heatmap_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 41 | 44.78 | 42.81 | 73.92 | 42.50 | 47.43 |
| [P14a / multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/multilevel_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 85 | 22.28 | 21.15 | 52.05 | 13.77 | 25.34 |
| [P5 / spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/spatial_context_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 85 | 16.17 | 15.47 | 43.07 | 7.89 | 19.40 |
| [P11 / structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/structured_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 55 | 30.35 | 28.81 | 61.69 | 23.66 | 45.18 |
| [P15 / spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/spatial_regression_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 40 | 35.42 | 34.01 | 68.05 | 30.41 | 40.37 |
| [P6 / probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/probability_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 45 | 28.05 | 26.51 | 60.89 | 18.32 | 31.89 |
| [P3 / simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/simcc_plain_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 85 | 29.32 | 27.96 | 61.64 | 21.32 | 42.55 |
| [P4 / simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100](results/simcc_r50_coco_kpt_2k_v1_256x192_imagenet_ep100.json) | 42 | 15 | 28.66 | 26.66 | 60.39 | 20.09 | 30.45 |

<details>
<summary>12/25 に原因を特定して再学習した条件（O1〜O5・P3・P4・P5・P13）</summary>

旧 run は `runs/_archive/` に残している。test AP は 旧 → 新。

| 条件 | 原因（確認した根拠） | 修正 | test AP |
|---|---|---|---:|
| P3 SimCC | head 初期化のループが backbone まで標準偏差 0.001 で上書きし、ImageNet 重みが消えていた（初期化後の conv1 重みの標準偏差 0.001、修正後 0.249） | 公式 mmpose と同じく head だけ初期化 | 4.38 → 27.96 |
| P4 RTMCC | P3 と同じ初期化の不具合 | 同上 | 6.59 → 26.66 |
| P5 SCN | 教師 Gaussian の幅が stride 4 の map で 0.75 セルしかなく、ほぼ 1 点の教師になっていた。公式は入力と同じ解像度の map で sigma 3 | sigma を入力画素で 12（map 上 3 セル）。20 epoch の短い学習で val AP 1.9 → 13.5 を確認 | 0.24 → 15.47 |
| O1 / O2 | 最も細かい stage-1 特徴だけを使っていた。深い層はほぼ学習されず（layer4 の重み変化 0%）、顔の点は 3〜10 px、体の点は 36〜90 px ずれていた | U-Net decoder で全段の特徴を融合 | O1 0.70 → 42.27、O2 1.44 → 38.57 |
| O1〜O5 共通 | batch 64 で学習 step が少なく、sigma 4 px は map 上 1 セルで、学習が立ち上がる前に終わっていた。O4 の map だけを学習する短い試験で、batch 64 / sigma 4 は 20 epoch で val AP 0.18、batch 16 / sigma 8 は 15 epoch で 40.5 | batch 16、sigma 8 px | O3 24.55 → 28.32 |
| O4 | offset 損失（約 0.04）が map 損失（約 0.001）の約 40 倍で、共有特徴の学習が offset に引っ張られていた（同じ短い試験で offset ありは val AP 5.89） | offset head は勾配を止めた特徴で学習 | 0.09 → 42.95 |
| O5 | MSE で学習した map に softmax をかけた期待座標が画像によらずほぼ同じ位置に潰れていた（予測位置の画像間のばらつき 6.7 px） | map の最大応答位置から始めて graph で補正 | 0.00 → 41.85 |
| P13 ED-Pose | コードの不具合はなし（公式と照合）。100 epoch（約 6,300 step）の時点で val AP がまだ上がり続けていた | 300 epoch で再学習。書き直し後の deformable attention は公式 CUDA kernel より GPU メモリを使うため、batch 16 × 勾配累積 2（実効 batch 32） | 1.14 → 5.64 |

- 修正後の O1 も P2a も複数解像度の特徴を融合する。違いは、P2a が論文型 U-Net（stride 2 の特徴も使う、幅 64、sigma 4）で、O1 が stride 4〜32 の特徴を融合する簡易 decoder（幅 128、sigma 8）であること。
- P13 の val AP は epoch 205 以降 6.1〜6.6 で横ばいになり、300 epoch で収束した。それでも P16（8.18）・R1（17.29）より低い。
- 折りたたんだ（参考）全体ランダム初期化の表の O1〜O5 も同じ設定の問題を含むが、再学習していない。

</details>

<details>
<summary>（参考）正解 bbox の切り出し / 全体ランダム初期化 / 最大 100 epochs</summary>

| ID・run | seed | 選択 epoch | val AP | test AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|---:|---:|---:|
| [O1 / plain_heatmap_r50_coco_kpt_2k_v1_256x192_scratch_ep100](results/plain_heatmap_r50_coco_kpt_2k_v1_256x192_scratch_ep100.json) | 42 | 90 | 0.32 | 0.13 | 0.89 | 0.00 | 0.87 |
| [O2 / plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_scratch_ep100](results/plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_scratch_ep100.json) | 42 | 64 | 1.29 | 0.76 | 3.78 | 0.05 | 2.94 |
| [O3 / coordinate_regression_r50_coco_kpt_2k_v1_256x192_scratch_ep100](results/coordinate_regression_r50_coco_kpt_2k_v1_256x192_scratch_ep100.json) | 42 | 57 | 11.98 | 11.02 | 32.69 | 5.47 | 15.38 |
| [O4 / offset_r50_coco_kpt_2k_v1_256x192_scratch_ep100](results/offset_r50_coco_kpt_2k_v1_256x192_scratch_ep100.json) | 42 | 66 | 0.01 | 0.01 | 0.01 | 0.00 | 0.05 |
| [O5 / graph_r50_coco_kpt_2k_v1_256x192_scratch_ep100](results/graph_r50_coco_kpt_2k_v1_256x192_scratch_ep100.json) | 42 | 7 | 0.01 | 0.00 | 0.00 | 0.00 | 0.05 |
| [P9 / dsnt_r50_coco_kpt_2k_v1_256x192_scratch_ep100](results/dsnt_r50_coco_kpt_2k_v1_256x192_scratch_ep100.json) | 42 | 88 | 1.72 | 1.63 | 7.88 | 0.12 | 4.60 |

</details>

<details>
<summary>（参考）正解 bbox の切り出し / 全体ランダム初期化 / 最大 300 epochs</summary>

| ID・run | seed | 選択 epoch | val AP | test AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|---:|---:|---:|
| [O1 / plain_heatmap_r50_coco_kpt_2k_v1_256x192_scratch_ep300](results/plain_heatmap_r50_coco_kpt_2k_v1_256x192_scratch_ep300.json) | 42 | 167 | 1.22 | 0.82 | 3.23 | 0.01 | 1.90 |
| [O2 / plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_scratch_ep300](results/plain_heatmap_disk_r50_coco_kpt_2k_v1_256x192_scratch_ep300.json) | 42 | 92 | 1.48 | 1.14 | 5.11 | 0.04 | 3.11 |
| [O3 / coordinate_regression_r50_coco_kpt_2k_v1_256x192_scratch_ep300](results/coordinate_regression_r50_coco_kpt_2k_v1_256x192_scratch_ep300.json) | 42 | 196 | 12.17 | 11.54 | 33.79 | 5.59 | 16.30 |
| [O4 / offset_r50_coco_kpt_2k_v1_256x192_scratch_ep300](results/offset_r50_coco_kpt_2k_v1_256x192_scratch_ep300.json) | 42 | 149 | 0.03 | 0.00 | 0.00 | 0.00 | 0.04 |
| [O5 / graph_r50_coco_kpt_2k_v1_256x192_scratch_ep300](results/graph_r50_coco_kpt_2k_v1_256x192_scratch_ep300.json) | 42 | 7 | 0.01 | 0.00 | 0.00 | 0.00 | 0.05 |

</details>

#### 画像全体入力 / ImageNet backbone / 最大 100 epochs（P13 のみ 300 epochs）

| ID・run | seed | 選択 epoch | val AP | test AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|---:|---:|---:|
| [R1 / yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100](results/yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100.json) | 42 | 100 | 19.23 | 17.29 | 43.02 | 11.20 | 21.57 |
| [P16 / yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100](results/yolo26_r50_coco_kpt_2k_v1_256x256_imagenet_ep100.json) | 42 | 100 | 9.92 | 8.18 | 26.65 | 2.99 | 14.66 |
| [P13 / instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300](results/instances_r50_coco_kpt_2k_v1_256x192_imagenet_ep300.json) | 42 | 230 | 6.56 | 5.64 | 15.63 | 3.04 | 18.77 |

#### 画像全体入力 / 全体ランダム初期化 / 最大 100 epochs

| ID・run | seed | 選択 epoch | val AP | test AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|---:|---:|---:|
| [R1 / yolo26_official_l_r50_coco_kpt_2k_v1_256x256_scratch_ep100](results/yolo26_official_l_r50_coco_kpt_2k_v1_256x256_scratch_ep100.json) | 42 | 100 | 12.64 | 11.17 | 32.31 | 5.29 | 15.41 |

<!-- KEYPOINT_RESULTS_END -->

<!-- OFFICIAL_GT_CROPS_START -->
#### 公式R1：GT bbox crop入力での追加評価

| 入力条件 | val AP | test AP | test AP50 | test AP75 | test AR |
|---|---:|---:|---:|---:|---:|
| [R1 / GT bbox crop](results/official_gt_crops.json) | 28.18 | 26.73 | 59.63 | 20.25 | 30.47 |

他方式と同じGT bbox crop（256×192、余白1.25倍）を入力し、公式API内部で256×256へletterboxする。両splitとも共通COCO評価。

<details>
<summary>追加評価の条件</summary>

画像全体で学習したR1のbest重みを再利用し、推論入力のみ変更。GT cropで学習した公式モデルの結果ではない。YOLOの検出headは残り、crop内で与えたGT bboxとIoU最大の検出を選ぶ。GTキーポイントによる選択は行わず、検出なしは未検出として評価する。確信度は公式検出scoreを使う。推論入力の比較であり、学習条件までcrop方式と一致させた比較ではない。

</details>
<!-- OFFICIAL_GT_CROPS_END -->

<!-- KEYPOINT_ANALYSIS_START -->
### ② val 精度の epoch 推移

![val APのepoch推移](results/curves/validation_ap.png)

![val AP50のepoch推移](results/curves/validation_ap50.png)

実測epochを点で示し、未評価epochの値は補完しない。実線は最終test評価済み、破線は最終test評価前の条件。入力情報・ラベル予算が異なる条件の直接順位付けはしない。
R1のval曲線は公式pose validatorの値で、他方式の共通COCO評価とは区別する。test表は全方式で共通COCO評価。P13 は 300 epochs 学習したが、横軸を他の方式とそろえて 100 epoch までを表示する。
[図の元データ](results/curves/validation_history.json)

### ③ 結果の考察

- **通常の正解bbox群のtest AP上位はO4 42.95、P2a 42.81、O1 42.27。** 同じ入力情報の群内で比較し、正解mask付き・画像全体入力・ラベル10%の条件とは分けて読む。
- **座標回帰群ではP10 33.95、P15 34.01が、直接回帰O3 28.32を上回った。** 誤差分布・位置候補・補助損失などを含む方式全体の比較であり、各要素の単独効果までは切り分けていない。
- **P12はP1に対してtest APが+1.12。** DARKでは教師生成と座標復元の両方が異なるため、復元処理だけの効果とはしない。
- **画像全体入力のtest APはP13 5.64、P16 8.18、R1 17.29。** GT bboxを与える方式との直接順位付けはできず、一体型の中でも入力解像度・学習recipeの違いがある。
- **最終test評価が確定した26/26条件を対象に考察する。** 学習中のval曲線をtest結果として扱わない。単一seed・今回のCOCO分割での結果であり、小さな差の再現性や他ドメインでの順位は確定しない。

<details>
<summary>詳細考察：O1 / 単一解像度 Gaussian map</summary>

- **test：AP 42.27、AP50 74.45、AP75 41.87、AR 47.44。** 選択epochは95。
- val APは初回測定のepoch 5で30.09、観測最大はepoch 95で43.42、最新測定のepoch 100で43.01。
- 最も単純な map の基準であり、低いAPはこの構成・学習設定での結果として扱う。heatmap方式全体の限界とは解釈しない。

</details>

<details>
<summary>詳細考察：O2 / 単一解像度の二値点領域</summary>

- **test：AP 38.57、AP50 71.49、AP75 36.99、AR 46.12。** 選択epochは60。
- val APは初回測定のepoch 5で30.63、観測最大はepoch 60で40.75、最新測定のepoch 100で40.21。
- O1に対するtest APの差は-3.69。
- O1とは教師をGaussianから円領域へ替え、損失もBCE＋Diceへ変更している。教師表現だけの単独効果とは切り分けていない。

</details>

<details>
<summary>詳細考察：O3 / 座標の直接回帰</summary>

- **test：AP 28.32、AP50 61.14、AP75 22.98、AR 34.72。** 選択epochは65。
- val APは初回測定のepoch 5で13.58、観測最大はepoch 65で30.49、最新測定のepoch 100で29.90。
- 直接回帰の基準。P10・P15との比較では、座標head・尺度や位置候補の表現・損失を含む方式全体が異なる。

</details>

<details>
<summary>詳細考察：O4 / map と offset</summary>

- **test：AP 42.95、AP50 74.52、AP75 42.53、AR 48.09。** 選択epochは95。
- val APは初回測定のepoch 5で31.45、観測最大はepoch 95で44.05、最新測定のepoch 100で43.89。
- O1に対するtest APの差は+0.69。
- mapにoffsetを追加したこの設定を評価した結果。低APだけでは、offset表現そのものと学習・復元処理の影響を切り分けられない。

</details>

<details>
<summary>詳細考察：O5 / graph による補正</summary>

- **test：AP 41.85、AP50 72.61、AP75 42.74、AR 46.99。** 選択epochは80。
- val APは初回測定のepoch 5で21.12、観測最大はepoch 80で43.66、最新測定のepoch 100で42.94。
- O1に対するtest APの差は-0.42。
- graphを利用しただけで改善するとは限らない。今回の低APから、異なる点配置・対象にもgraphが無効と一般化しない。

</details>

<details>
<summary>詳細考察：P1 / SimpleBaseline</summary>

- **test：AP 40.60、AP50 73.93、AP75 39.18、AR 45.36。** 選択epochは72。
- val APは初回測定のepoch 1で5.86、観測最大はepoch 72で41.63、最新測定のepoch 100で41.28。
- 公開SimpleBaselineの基準。P2aとの比較ではdecoderの構造・幅・使う特徴段も異なるため、skip接続だけの効果とはしない。

</details>

<details>
<summary>詳細考察：P2a / U-Net / Gaussian</summary>

- **test：AP 42.81、AP50 73.92、AP75 42.50、AR 47.43。** 選択epochは41。
- val APは初回測定のepoch 1で0.00、観測最大はepoch 41で44.78、最新測定のepoch 100で43.49。
- P1に対するtest APの差は+2.21。
- 多解像度特徴を使うU-Net全体の結果。P1やO1との差を、単一の融合処理だけの効果には帰属させない。

</details>

<details>
<summary>詳細考察：P2b / U-Net / 二値点領域</summary>

- **test：AP 38.34、AP50 70.20、AP75 36.13、AR 44.73。** 選択epochは90。
- val APは初回測定のepoch 1で0.00、観測最大はepoch 90で40.56、最新測定のepoch 100で40.05。
- P2aに対するtest APの差は-4.47。
- P2aと同じdecoderで教師表現・損失を変更している。mapの出力やconfidenceの解釈も含めた条件差として評価する。

</details>

<details>
<summary>詳細考察：P3 / SimCC</summary>

- **test：AP 27.96、AP50 61.64、AP75 21.32、AR 42.55。** 選択epochは85。
- val APは初回測定のepoch 5で17.37、観測最大はepoch 85で29.32、最新測定のepoch 100で29.22。
- 軸別分類の結果。P4とはhead・教師分布・温度等も異なるため、P3/P4の差をtoken混合だけの効果とはしない。

</details>

<details>
<summary>詳細考察：P4 / RTMPose / RTMCC</summary>

- **test：AP 26.66、AP50 60.39、AP75 20.09、AR 30.45。** 選択epochは15。
- val APは初回測定のepoch 5で25.14、観測最大はepoch 15で28.66、最新測定のepoch 100で26.26。
- P3に対するtest APの差は-1.30。
- RTMCCを含む公開設定の結果。heatmap群との差から、軸分類全般の優劣や別ドメインでの順位までは判断しない。

</details>

<details>
<summary>詳細考察：P5 / SCN</summary>

- **test：AP 15.47、AP50 43.07、AP75 7.89、AR 19.40。** 選択epochは85。
- val APは初回測定のepoch 5で8.52、観測最大はepoch 85で16.17、最新測定のepoch 100で16.14。
- 局所応答と点配置の融合を使うSCNの結果。低APだけでは収束不足や教師・復元設定の影響を切り分けられず、点配置情報の有用性を否定する根拠にはしない。

</details>

<details>
<summary>詳細考察：P6 / ProbPose</summary>

- **test：AP 26.51、AP50 60.89、AP75 18.32、AR 31.89。** 選択epochは45。
- val APは初回測定のepoch 5で14.49、観測最大はepoch 45で28.05、最新測定のepoch 100で26.87。
- 位置分布と点属性を分ける方式。confidenceには予測OKSを使うため、Gaussian map群とは学習目的に加えて予測の順位付けも異なる。

</details>

<details>
<summary>詳細考察：P7 / PMPose</summary>

- **test：AP 34.02、AP50 69.04、AP75 30.09、AR 39.15。** 選択epochは40。
- val APは初回測定のepoch 5で21.40、観測最大はepoch 40で35.63、最新測定のepoch 100で33.88。
- P6に対するtest APの差は+7.51。
- 正解maskが追加入力される条件で、通常の正解bbox群より情報が多い。P6とは公開headの入力幅も異なるため、差をmaskだけの効果とはしない。

</details>

<details>
<summary>詳細考察：P8 / Integral Regression</summary>

- **test：AP 23.04、AP50 53.79、AP75 15.86、AR 38.49。** 選択epochは85。
- val APは初回測定のepoch 1で1.70、観測最大はepoch 85で23.47、最新測定のepoch 100で23.30。
- O3に対するtest APの差は-5.28。
- 空間分布の期待値から座標を読む方式。APとARの順位が一致するとは限らず、片方だけで他方式より優れるとは判断しない。

</details>

<details>
<summary>詳細考察：P9 / DSNT</summary>

- **test：AP 11.67、AP50 37.99、AP75 3.65、AR 21.58。** 選択epochは81。
- val APは初回測定のepoch 1で0.59、観測最大はepoch 81で13.33、最新測定のepoch 100で12.79。
- P8に対するtest APの差は-11.37。
- P8とはhead・座標の定義・optimizerも異なるため、精度差をJS正則化だけの効果とはしない。

</details>

<details>
<summary>詳細考察：P10 / RLE</summary>

- **test：AP 33.95、AP50 67.64、AP75 30.07、AR 39.14。** 選択epochは83。
- val APは初回測定のepoch 1で3.94、観測最大はepoch 83で35.80、最新測定のepoch 100で35.63。
- O3に対するtest APの差は+5.64。
- RLEによる誤差分布学習の結果。O3との差には座標head・尺度予測・損失の違いも含まれ、flowだけの比較ではない。

</details>

<details>
<summary>詳細考察：P11 / Heatmap Regression without Soft-Argmax</summary>

- **test：AP 28.81、AP50 61.69、AP75 23.66、AR 45.18。** 選択epochは55。
- val APは初回測定のepoch 5で26.99、観測最大はepoch 55で30.35、最新測定のepoch 100で28.66。
- P2aに対するtest APの差は-13.99。
- P2aと同じU-Netに公開のstructured lossを接続する。輪郭由来の平滑化・サンプリング・損失係数も含めた変更で、soft-argmaxの有無だけの比較ではない。

</details>

<details>
<summary>詳細考察：P12 / DARK</summary>

- **test：AP 41.72、AP50 74.09、AP75 41.31、AR 46.44。** 選択epochは85。
- val APは初回測定のepoch 1で6.43、観測最大はepoch 85で43.30、最新測定のepoch 100で43.08。
- P1に対するtest APの差は+1.12。
- P1に対し、教師Gaussianの生成とDARKの復元処理が異なる。精度差を推論時のsubpixel補正だけの寄与とはしない。

</details>

<details>
<summary>詳細考察：P13 / ED-Pose</summary>

- **test：AP 5.64、AP50 15.63、AP75 3.04、AR 18.77。** 選択epochは230。
- val APは初回測定のepoch 5で0.00、観測最大はepoch 230で6.56、最新測定のepoch 300で6.47。
- 画像全体から対象と点集合を予測する。GT bbox群とのAP差をheadの優劣には使わない。R1/P16の256×256に対し256×192で、構造・学習recipeも異なる。

</details>

<details>
<summary>詳細考察：P14a / TRS の教師あり対照</summary>

- **test：AP 21.15、AP50 52.05、AP75 13.77、AR 25.34。** 選択epochは85。
- val APは初回測定のepoch 5で19.85、観測最大はepoch 85で22.28、最新測定のepoch 100で22.07。
- 点ラベル10%の教師あり対照。全ラベルを使う通常群と同じ学習条件ではなく、主な比較対象は同じラベル予算のP14b。

</details>

<details>
<summary>詳細考察：P14b / Teacher-Reviewer-Student</summary>

- **test：AP 25.96、AP50 59.84、AP75 19.50、AR 30.20。** 選択epochは10。
- val APは初回測定のepoch 5で24.87、観測最大はepoch 10で27.37、最新測定のepoch 100で24.45。
- P14aに対するtest APの差は+4.82。
- P14aとラベル予算は共通だが、学習時のモデル数・計算量・拡張も異なる。推論はG単体で、G/Fのensembleではない。

</details>

<details>
<summary>詳細考察：P15 / Spatial-Aware Regression</summary>

- **test：AP 34.01、AP50 68.05、AP75 30.41、AR 40.37。** 選択epochは40。
- val APは初回測定のepoch 5で19.94、観測最大はepoch 40で35.42、最新測定のepoch 100で23.40。
- O3に対するtest APの差は+5.70。
- 候補位置・offset・selectorと補助損失を使う結果。O3との差は位置表現と学習目的の両方を含む。

</details>

<details>
<summary>詳細考察：P16 / 自作 YOLO26</summary>

- **test：AP 8.18、AP50 26.65、AP75 2.99、AR 14.66。** 選択epochは100。
- val APは初回測定のepoch 5で1.54、観測最大はepoch 100で9.91、最新測定のepoch 100で9.91。
- R1に対するtest APの差は-9.12。
- R1と公開neck/headのロジックを合わせているが、trainer・拡張・optimizer・EMA・重み選択が異なる。精度差をアーキテクチャの差とは結論しない。

</details>

<details>
<summary>詳細考察：P17 / ALIKED DKD 部品</summary>

- **test：AP 40.95、AP50 72.69、AP75 40.34、AR 45.67。** 選択epochは96。
- val APは初回測定のepoch 1で0.00、観測最大はepoch 96で42.25、最新測定のepoch 100で41.81。
- 点種別mapにDKD部品を接続した結果で、ALIKED全体や局所特徴点タスクの比較ではない。P2aとはdecoderや座標損失も異なり、DKD単独の効果とはしない。

</details>

<details>
<summary>詳細考察：R1 / 公式 YOLO26</summary>

- **test：AP 17.29、AP50 43.02、AP75 11.20、AR 21.57。** 選択epochは100。
- val APは初回測定のepoch 1で0.00、観測最大はepoch 90で19.64、最新測定のepoch 100で19.60。
- testは共通COCO evaluator、epoch推移は公式pose validatorの値。checkpointは公式のbox AP＋pose APのfitnessで選ぶため、曲線のpose AP最大epochと一致するとは限らない。

</details>

<details>
<summary>詳細考察：R2 / 公式 YOLO26 / GT crop</summary>

- **test：AP 32.98、AP50 67.04、AP75 28.65、AR 36.93。** 選択epochは45。
- val APは初回測定のepoch 1で0.04、観測最大はepoch 63で31.35、最新測定のepoch 100で30.02。
- 共通GT cropで学習・評価する公式YOLO26。timm ResNet50 ImageNet初期値・100 epoch・単一seed。公式検出headは残り、crop内のGT枠とIoU最大の予測を選ぶ。optimizer・損失・checkpoint選択は公式処理のため、その差も含む比較。

</details>
<!-- KEYPOINT_ANALYSIS_END -->


## 予測可視化

[全条件の予測の見本](results/samples/README.md)

学習・最終test評価が完了した各条件について、共通の test 6枚を左から「正解・予測」で表示する。

<!-- KEYPOINT_REPRESENTATIVE_START -->
代表例：O4 / map と offset（test AP 42.95）。
GT bboxごとにキーポイントを推定する方式。GTで位置が未登録の点と接続線は両側で省略し、登録済みの遮蔽点は表示する。

![O4 の予測例](results/samples/offset_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/test/000000035682.jpg)
<!-- KEYPOINT_REPRESENTATIVE_END -->

## 補足

<details>
<summary>評価間隔と学習ログ</summary>

- val は基本5 epochs間隔（初回も5 epoch目）で、最終epochも必ず評価する。実測した評価時間が学習時間の10%を超える場合は、次の評価間隔を広げる。
- test は基本10 epochs間隔で記録だけ行い、checkpoint選択には使用しない。valからの所要時間の見積もり、または実測が1回300秒を超える方式では途中のtestを省略する。最良val重みでの最終val/test評価は別途必ず行う。
- `eval_every_epochs`・`test_every_epochs`・`max_val_time_fraction`・`max_test_eval_seconds` で調整する。学習stepのログは初回と設定した `log_every` steps間隔、epoch終了時にも出力する。
- `runs/<モデル条件>.log` に `[train]`・`[epoch_end]`・`[eval]`・`[eval_policy]` として、loss・学習率・AP/ARの内訳・評価時間・JSTの `time`・経過秒 `elapsed_s` を出力する。`history.jsonl` にも評価時間と時刻を保存する。
- 以前のrunは毎epochのval評価と終了後のtest評価。保存済み指標を `.log` に追記し `recovered=true` で区別する。未記録の過去のepoch時刻は `null`、最終評価はmetricsファイルの更新時刻と参照元を明記する。

</details>

<details>
<summary>P17: DKD の実装範囲と比較条件</summary>

- `postprocess/dkd.py` は公式 `vendor/ALIKED/nets/soft_detect.py` の NMS、境界除外、Top-K / 閾値選択（平均スコアへの fallback 含む）、局所 soft-argmax、補間スコア、スコア分散度を、同じロジックで自作する。参照 commit とファイルハッシュは `reference_sources.json` に記録する。
- 共通部品は1枚の map から複数点を抽出可能。比較用 `models/dkd.py` は共通 timm backbone + U-Net decoder の点種別別 K maps に、それぞれ top-1 で適用する。正解枠の切り出し入力であり、対象の発見・個体への点のグループ化は行わない。
- ALIKED 全体のネットワーク・記述子・学習損失は実装対象外。教師あり比較への接続として Gaussian MSE + 正規化座標の Smooth L1（係数1）を使用する。スコア分散度は出力するが、独自の損失や confidence には変換しない。
- 局所半径は出力 map 上の2画素、temperature は公式と同じ0.1。候補選択は非微分で、選択後の座標・スコア・分散度から map への勾配を保持する。公式の [-1, 1] 座標を共通 I/F の画素中心基準 [0, 1] に変換する。
- 人工 map で公式コードとの出力・勾配の照合を行い、人工 backbone で共通損失への接続を確認する。

</details>

<details>
<summary>可視化の条件・再作成</summary>

- 点の正解がある test 画像から seed 0 で6枚を無作為抽出し、全条件で共通使用する。選択画像・予測の参照元は [index.json](results/samples/index.json) に保存。
- 正解点は可視なら塗りつぶし、遮蔽なら輪郭のみ。正解位置が不明な点は描画しない。予測側は全点の位置を描画する。点の接続は各データの schema を使用する。
- 色は各パネル内の個体の区別に使う。正解と予測の対応付けを保証するものではない。
- 切り出し方式は正解 bbox 入力で、表示時の確信度フィルタなし。一体型は画像全体入力で、個体確信度 0.25 以上を表示する。この閾値は可視化専用で、AP の計算条件を変更しない。
- ImageNet pretrained・100 epochs・seed 42 の完了条件だけを掲載する。保存済みのtest予測から作成し、各条件の最終評価後にCPUで自動更新する。
- パネル周囲の余白なし、各パネルの長辺は最大480px。JPEG quality=78・最適化ありで保存する。
- 画像は `results/samples/<モデル条件>/test/<image_id>.jpg` に保存する。共通描画処理は `lib_common/keypoints/visualization/` に配置。

```bash
.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/render_samples.py
```

保存済みの予測だけを描画し、再学習・追加推論は行わない。

</details>

<details>
<summary>公開コードの照合・実装修正の詳細</summary>

公開コードがある方式は、その版・ファイルを参考に自作し、同じ入力で出力が一致するかを照合する(公式コードは写さない。上の「実装の決まり」)。コードが見つからないことだけを理由に非公開とは判断しない。非公開と確認できた方式だけ、論文から補う設定・ロジックを記録する。

[取得済み参照コードの commit・ファイル hash](reference_sources.json) と [各条件の実装状態](comparisons.json) を記録する。
許容する差し替えは timm backbone・データの点定義・共通 I/F への接続。活性化・正規化・幅・attention・損失・decode などの独自変更は、必要性を確認できなければ元コードに戻す。

| ID | 照合元 | 公式と同じロジックにした範囲・照合状況 |
|---|---|---|
| P1 | `vendor/mmpose` | 公開の ConvTranspose-BN-ReLU head・初期化・MSRA 教師/復元を自作。P8 は公開の零原点の期待座標・座標のみの Smooth L1、P12 は unbiased Gaussian と DARK 復元を使用。backbone と共通データ I/F のみ差し替え。 |
| P2a | `vendor/Pytorch-UNet` | 公開 Pytorch-UNet の DoubleConv/Up（bilinear=True、BN/ReLU・padding・concat）を自作し照合。timm の stride 2/4/8/16/32 と1x1の幅 adapter で encoder を置換。K maps と Gaussian 教師は点検出への接続。 |
| P2b | `vendor/Pytorch-UNet` | P2a と同じ公開 decoder。円領域教師・BCE+Dice は点検出への明示的な接続。 |
| P3 | `vendor/mmpose` | 公開 SimpleBaseline deconv と平坦化後の x/y Linear を自作。SimCCLabel sigma=6・正規化 Gaussian と KLDiscretLoss の係数・reduction を照合。 |
| P4 | `vendor/mmpose` | 公開 RTMCCHead の7x7 Conv、ScaleNorm、Linear、SiLU/二乗ReLUのGAUを自作。公開COCO設定 sigma=(4.9,5.66)、beta=10・label softmax・reductionを照合。 |
| P5 | `vendor/MedicalDataAugmentationTool-HeatmapRegression` | 著者hand_xray/network.pyの5x5局所3段・他点のみの15x15 context・固定線形transpose補間と積・二乗和/batchをTorchで自作。TF依存だけTorch演算に置換した原graph、公開補間kernel・Gaussian生成と照合。timm feature接続と未知点maskのみ共通I/Fに適応。 |
| P6 | `vendor/ProbPose` | 著者ProbMapHeadの2段deconv、temperature=.5 sparsemax、4属性Conv headとdetach/freeze、期待OKS/Sobel・BCE・calibration損失、期待OKS復元を自作。原head・codec・全損失と勾配を照合。timm接続は1x1幅変換と16x12へのresize、点数/sigmaのみschema化。 |
| P7 | `vendor/BBoxMaskPose` | 著者BBoxMaskPose/MultiHeadをP6と別途照合。MaskBackgroundのalpha=.25をRGB空間で適用（背景強度.75）。追加mask特徴分岐は使用しない。公開23点をschema点数へ変更。公開task重みの読み込み/凍結は共通ImageNet初期化・学習条件へ変更。 |
| P8 | `vendor/mmpose` | 公開の ConvTranspose-BN-ReLU head・初期化・MSRA 教師/復元を自作。P8 は公開の零原点の期待座標・座標のみの Smooth L1、P12 は unbiased Gaussian と DARK 復元を使用。backbone と共通データ I/F のみ差し替え。 |
| P17 | `vendor/ALIKED` | DKD 部品のみを自作。timm + 共通 U-Net decoder の K maps に各 top-1 を適用し、Gaussian MSE + 座標 Smooth L1 で学習する独自 adapter。ALIKED 全体や記述子・学習損失の再現ではない。 |
| P9 | `vendor/dsntnn` | 著者の任意 FCN を timm に置換。1x1 bias-free head・DSNT・Euclidean+JS・RMSprop を自作。共通 COCO データへの接続のみ変更。 |
| P10 | `vendor/res-loglikelihood-regression` | 著者の空間平均・正規化 Linear 座標 head・sigmoid sigma・64幅6段RealNVP・logQ・batch reduction を自作。密度・損失・勾配を著者コードと照合。 |
| P11 | `vendor/regression-without-softarg` | 公開TaskLossとOneHotMaskを自作。輪郭由来のPCA smoothing・radial SmoothL1 margin・10回categorical sampling・weight50000を維持し、原コードとloss/勾配を照合。P2aと同じ公開UNet decoderに損失部品として接続。輪郭はschema edgeから生成、未知点と特異共分散のみguard。 |
| P12 | `vendor/mmpose` | 公開の ConvTranspose-BN-ReLU head・初期化・MSRA 教師/復元を自作。P8 は公開の零原点の期待座標・座標のみの Smooth L1、P12 は unbiased Gaussian と DARK 復元を使用。backbone と共通データ I/F のみ差し替え。 |
| P13 | `vendor/ED-Pose` | 著者のdeformable attention・encoder/decoder・query selection・denoising・Hungarian matching/criterionを自作。deformable attention は公式の PyTorch 版と同じ grid_sample 計算（公式 CUDA kernel は使わない）。公式 model・criterion と出力・全損失・勾配を照合。timm・schema・共通I/Fを接続。 |
| P14a | 公開コード未発見（論文から実装） | 公開TRS codeは未発見。論文指定SimpleBaselineの2段階feature教師をP1公開headで実装。最後/最後から2番目の独立3段/2段deconv、2level MSE。P14bと同じ10%ラベル・mixed batch。 |
| P14b | 公開コード未発見（論文から実装） | 公開TRS codeは未発見。論文Eq9-12/Algorithm1から実装。2方向teacher/student、4networkの教師あり2level loss、detachしたweak target、K=5の同一画像patch平均、lambda=.5、gradient更新後EMA。未記載のmomentum/patch幅/auxiliary構成は明示。 |
| P15 | `vendor/SAR` | 公開SARHeadのBN/ReLU deconv・ゼロ原点location-minus-offset・selector正規化・係数16・補助Gaussian/GFL・decodeを自作し、forward/loss/gradientを原コードと照合。 |
| P16 | `vendor/ultralytics` | vendor UltralyticsのConv/CSP/SPPF/PSA/PAN/Pose26・両head/RealNVP・TAL/STAL・box/pose/RLE/E2E lossとepoch重み減衰を自作。公式l-scale YAML graph、3点/17点のloss・出力・勾配を照合。timm置換とschema・共通I/Fのみ適応し、損失簡略化は使用しない。 |

</details>

<details>
<summary>学習・評価条件の詳細</summary>

精度は [exp01002](../exp01002_evaluation/README.md) の COCO keypoint AP・AR と内訳を使用する。
正解領域入力・マスク付き・画像全体入力・ラベル量の異なる条件は結果の表を分ける。

| 項目 | 条件 |
|---|---|
| 画像 backbone | 全条件で timm `resnet50`。画像以外の入力を持つ P7 も同じ backbone |
| 初期化 | 主表は backbone を ImageNet 事前学習で初期化し、head はランダム初期化。全体ランダム初期化は（参考）表 |
| 入力 | 通常は RGB、256×192、ImageNet mean/std。P16・R1 は共通して 256×256、縦横比を保った resize + 値 114 の余白、画素値 / 255 |
| O1〜O5・P1〜P12・P14・P15・P17 | 正解 bbox を縦横比調整・1.25 倍に拡張して切り出す。対象検出は評価に含まない |
| P7 | 上記に正解マスクを追加した条件。予測マスクを使う実用条件とは区別 |
| 自作方式の学習設定 | AdamW、lr=0.001、weight decay=0.01、100 epochs、cosine、gradient clip=1、seed=42。batch は方式ごとに 16 / 32 / 64 で、各 run の config に記録 |
| 公式 R1 の学習設定 | 同じ split・入力サイズ・epochs・batch・seed。optimizer・学習率・拡張・EMA・損失・val fitness は公式の既定。実行引数を保存する |
| 位置教師 | Gaussian の sigma / 二値領域の半径は入力画素で 4〜12。stride 4 の map を使う O1〜O5 などは 8、P5 は 12。値は各 run の config に記録。異なる損失の係数は上表に記録 |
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
| backbone・初期値 | timm `resnet50`、ImageNet pretrained | 同左。vendor の timm adapter でImageNet重みを読み込む |
| データ・入力 | 共通 split、256×256、RGB / 255、letterbox | 同左。学習は公式の拡張を使用、最終推論は `rect=False` で正方形に揃える |
| neck・head | 公式 l の neck・Pose26 head と同じロジックで自作 | 公式 l の neck・Pose26 head |
| 学習 | 共通 engine と公開 loss / epoch別 E2E 重み | 公式 trainer・loss・optimizer・augmentation・EMA |
| 最良の重み | 共通 val AP | 公式 val fitness |
| 最終評価 | 検出 score、上位 300、NMS なし、共通 COCO evaluator | 同じ評価条件。公式が元画像座標へ戻した点と score を変換 |
| 実装の確認 | 公開 YAML graph・head・loss・勾配を原コードと照合 | YAML の接続・metadata変換・公式APIへの接続を確認 |

R1 は公式の学習処理も含む比較であり、差をアーキテクチャだけの効果とは解釈しない。AMP は重み取得を伴う自動確認を避けるため無効、workers=0・plots=False とする。`YOLO_AUTOINSTALL=False`・`YOLO_OFFLINE=1` を設定し、使用する公式版・主要ソースの SHA-256・実行時の学習引数を保存する。

</details>

<details>
<summary>実装構成</summary>

[lib_common/keypoints](../lib_common/keypoints/__init__.py) にデータ・モデル・損失・後処理・学習推論を分けて置く。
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
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100 \
  --device cuda:0 --execute

.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py predict \
  --checkpoint keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/best.pt \
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/rle_r50_coco_kpt_2k_v1_256x192_imagenet_ep100/evaluation_test \
  --split test --device cuda:0 --execute
```


公式 R1 も同じ CLI を使う。`predict` は公式 checkpoint を識別するため、元の `--config` を明示する。

```bash
.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py train \
  --config keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/configs/yolo26_official_r50.json \
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100 \
  --device cuda:0 --execute

.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/run.py predict \
  --config keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/configs/yolo26_official_r50.json \
  --checkpoint keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/weights/best.pt \
  --output-dir keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/runs/yolo26_official_l_r50_coco_kpt_2k_v1_256x256_imagenet_ep100/evaluation_test \
  --split test --device cuda:0 --execute
```

</details>

<details>
<summary>実装の検査</summary>

公開コードとの出力・損失・勾配の照合と、共通データI/F・未知点・空画像・checkpointの検査を行う。P14a/bは公開コード照合ではなく、論文の式・処理に対する検査とする。

```bash
.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01004_arch_comparison/tests/run_checks.py
```

検査はCPU 1スレッド・CUDA無効で、人工テンソルとメモリ上の画像を使う。実 backbone の生成・実画像の読み込みは行わない。

</details>

<details>
<summary>座標・スコア・ラベルの扱い</summary>

- 座標は x/y 順、画素中心を `(x + 0.5) / width`、`(y + 0.5) / height` で正規化。全構成で同じ切り出しの逆変換を使う。
- 点の confidence は方式ごとの順位付け用のスコアで、校正済みの確率とは扱わない。P6・P7 は公開実装と同じ予測 OKS を使い、遮蔽点を visibility だけで棄却しない。
- 通常のインスタンス score は全点 confidence の平均 × bbox score。正解 bbox では bbox score=1、P13 は予測 objectness を使う。P16・R1 は共通して検出の score を使い、visibility の低い点だけを理由に対象の順位を下げない。
- 点の「未知」「ラベルありだが遮蔽」「領域外」を別の mask で扱う。点の損失は既知かつ領域内が対象。presence は既知点の領域内外で学習する。
- COCO 以外で表示する補助誤差は、x/width・y/height の Euclidean 距離の平均。P13 は bbox の Hungarian 対応後に計算する。データ固有の NME / PCK とは呼ばない。

</details>

<details>
<summary>学習条件と保存先</summary>

比較は seed 42・最大100 epochs の1回とし、追加 seed の反復は行わない。例外として P13 は 100 epochs の時点で val AP が上がり続けていたため 300 epochs で学習した。backbone は ImageNet pretrained に統一し、本文もその結果を掲載する。
batch・BF16・workers・GPU メモリの確保上限は各 run の config で指定する。学習の再開は同じrunのcheckpointから行い、完了済みepoch・optimizer・schedulerを引き継ぐ。
run は `runs/<モデル>_<backbone>_<データ条件>_<入力>_<初期値>_ep<epoch>/` に保存する。日付による階層は作らない。

</details>

[2D keypoint detection](../README.md)
