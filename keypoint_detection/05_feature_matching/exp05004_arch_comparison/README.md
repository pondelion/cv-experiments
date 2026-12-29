# exp05004: 画像間の特徴点マッチングの方式の比較

## 目的

[exp05003](../exp05003_methods_survey/README.md) で選んだルールベース 4 方式（R1〜R4）、自作 4 方式（O1〜O4）、論文の 5 方式（P1〜P5）を、同じ学習データ（COCO 20,000 枚のホモグラフィの画像対、[exp05001](../exp05001_dataset_preparation/README.md)）と同じ評価（COCO の val 500 対で checkpoint を選び、HPatches・MegaDepth-1500 で test、[exp05002](../exp05002_evaluation/README.md)）で比べる。

- 特徴点を使う方式（R1〜R4・O1〜O3・P1〜P3）の特徴点・記述子は SIFT（1,024 点、MegaDepth は 2,048 点）に固定する。
- 画像を入力にとる方式（O3・O4・P3〜P5）の backbone は timm の DINOv3 ConvNeXt-T（`convnext_tiny.dinov3_lvd1689m`）にそろえる。
- それ以外（網・損失・推論の手順）は公式のままにし、公式のコードと出力が一致することを確かめた（下の「実装の確認」）。

## 比べる方式と学習の設定

### 方式

| ID | 方式 | 入力 | 学習 | 公式からの変更 |
|---|---|---|---|---|
| R1 | 相互最近傍（MNN） | SIFT | なし | — |
| R2 | MNN + Lowe の比の検定（0.8、両方向） | SIFT | なし | — |
| R3 | GMS（OpenCV の `matchGMS` の移植、閾値 6） | SIFT | なし | — |
| R4 | AdaLAM（kornia） | SIFT | なし | — |
| O1 | 記述子の MLP + 双方向 softmax + 対応の有無の確率 | SIFT | する | 自作 |
| O2 | O1 + 位置の MLP + 画像内・画像間の attention 4 層 | SIFT | する | 自作 |
| O3 | O2 + 特徴点の位置で読んだ画像特徴（1/8） | SIFT・画像 | する | 自作 |
| O4 | 1/8 の特徴の相関（双方向 softmax）+ 1/2 の 5×5 の窓での位置の補正 | 画像 | する | 自作 |
| P1 | SuperGlue | SIFT | する | 記述子の大きさ 128（SIFT） |
| P2 | LightGlue | SIFT | する | なし（SIFT の公開の重みと同じ形） |
| P3 | FlexGlue | SIFT・画像 | する | backbone（公式は DINOv3 ConvNeXt-B） |
| P4 | EDM | 画像 | する | backbone（公式は ResNet-18） |
| P5 | RoMa v2 | 画像 | する | backbone（公式は DINOv3 ViT-L）、細かい特徴（公式は VGG19-BN） |

### 学習の設定

自作の方式（O1〜O4）は共通の設定: 640×480、batch 8、Adam lr 1e-4、cosine、勾配の clip 1、40,000 step。論文の方式は公式の設定を使う。step 数は公式の長さで、学習の時間の予算を決めた後に、形（warmup・減衰の位置の割合）を保って縮める。

| 方式 | 入力 | batch | optimizer・lr | lr の変化 | 公式の step 数 |
|---|---|---|---|---|---|
| P1 SuperGlue（ホモグラフィの学習） | 不明（test は 640×480） | 32（SIFT の屋外は 24） | Adam 1e-4 | 200,000 step まで一定、その後 1 step ごとに 0.999998 倍 | 900,000 |
| P2 LightGlue（glue-factory の SIFT のホモグラフィの段） | 640×480 | 64 | Adam 1e-4 | 20 epoch まで一定、その後 10 epoch で 1/10 になる指数の減衰 | 93,750（40 epoch × 150,000 対） |
| P3 FlexGlue | 512×512 | 64 | 2e-4（optimizer は論文に書かれていない） | 5 epoch 一定、残り 45 epoch で 2e-5 まで減衰 | 117,188（50 epoch × 150,000 対） |
| P4 EDM | 832×832 | 32 | AdamW 2e-3、weight decay 0.1 | warmup 3 epoch（0.1 倍から線形）、8・12・16・20・24 epoch で半分 | 34,500（30 epoch） |
| P5 RoMa v2 matcher | 約 512×512（7 通りの縦横比） | 128 | 4e-4（optimizer は論文に書かれていない） | 書かれていない | 300,000 |
| P5 RoMa v2 refiner | 640×640 | 64 | 4e-4 | 書かれていない | 300,000 |

- 勾配の clip は公式どおり（P4 は 0.5、P2 はなし。P1・P3・P5 は書かれていない）。
- 現在の configs は全方式を共通の設定にしてある。論文の方式の設定は、時間の予算を決めるときに configs に入れる。

## 実装の確認

- 学習はまだしていない。
- 公式コードとの一致確認（同じ入力・同じ重みで同じ出力になるか、CPU）: 下の 13 件がすべて一致した。backbone を替えた方式（P3〜P5）は、公式の網に我々の backbone の特徴を入れ、backbone より後をすべて比べた。

| 方式 | 確かめたもの | 公式の側 |
|---|---|---|
| 正解の対応・損失 | ホモグラフィからの正解の対応、対応の NLL | glue-factory |
| P1 SuperGlue | 推論の対応、学習の損失（ランダムな重みを複製） | glue-factory の SuperGlue |
| P2 LightGlue | 推論の対応（SIFT の公開の重み）、学習の損失（各層の NLL + 打ち切りの確信度） | LightGlue の公式、glue-factory |
| P3 FlexGlue | 1/8 の特徴の head、両方向の対応（往復の誤差・端・確信度の判定まで） | FlexGlue の公式 |
| P4 EDM | 推論の対応（両方向の補正と sigma による選択まで） | EDM の公式 |
| P5 RoMa v2 | 2 回の refiner の後の両方向の位置・確信度・精度行列（float32、bfloat16 の両方）、抜き出した 5,000 対 | RoMa v2 の公式 |
| R3 GMS | 残す対応（MegaDepth を含む 4 対） | OpenCV の `matchGMS`（opencv-contrib を一時的に入れて確認し、消した） |

- 損失は、公式の学習コードがある P1・P2 だけ一致を確かめた。P4 の損失（focal + RLE）は公式の式と一行ずつ照らした（公式の正解の作り方が深度を使うので、出力の比較はしていない）。P3・P5 の損失は公式のコードがない。
- 動作確認: 13 方式すべてで、学習 → val → test → サンプル画像の保存までが最後まで動く（CPU、2 thread、8 枚・2 step、test は HPatches 2 対・MegaDepth 1 対）。

| 方式 | 時間（秒） | メモリの最大（GB） |
|---|---|---|
| R1〜R4 | 4〜8 | 1.4 |
| O1 | 5 | 1.5 |
| O2 | 9 | 1.8 |
| O3 | 32 | 5.3 |
| O4 | 46 | 6.2 |
| P1 | 17 | 4.4 |
| P2 | 24 | 4.9 |
| P3（入力 256 px） | 40 | 9.0 |
| P4 | 39 | 7.5 |
| P5（matcher 448 px・refiner 640 px、両段） | 195 | 17.9 |

<details><summary>動作確認の補足</summary>

- P3 の公式の大きさ（512 px、1 枚 4,096 トークン）では、CPU の attention が逆伝播のために 4,096 × 4,096 の行列を保つので 36.8 GB になった。GPU の attention（flash・memory-efficient）ではこの行列を作らないので、CPU の確認だけ 256 px にした。
- P5 は両段を通すため matcher の段を 1 step にし、CPU では bfloat16 の逆伝播が使えないので autocast を切った。
- R3 GMS は MegaDepth の 1 対で対応が 0 になる。SIFT 2,048 点（実際は約 1,500 点）では 20 × 20 の格子の 1 区画あたり約 8 点しかなく、閾値（6 × √点の数）を超える区画がない。OpenCV の `matchGMS` でも同じ 0 だった。GMS の公式の想定は ORB 1 万点規模で、閾値は公式の既定のままにする。

</details>

## 実装で決めたこと・公式との違い

- 全方式: 学習データは COCO のホモグラフィの画像対で、正解の対応はホモグラフィで点・画素を写して作る（公式は P1・P2 の 1 段目を除き MegaDepth などの深度）。
- P1: 損失は glue-factory の SuperGlue と同じ（Sinkhorn 50 回。論文は 100 回）。公式の学習の勾配 checkpointing は使わない。
- P2: 位置の符号化に特徴点の大きさ・向きも入れる（公開の SIFT 用の重みと同じ。glue-factory のホモグラフィの段の設定は入れない）。
- P3: 公式は推論コードだけなので、学習（query の作り方・各層の 1.5-entmax の Fenchel–Young 損失・位置の Charbonnier 損失・対応の有無の BCE）は論文の付録から作った。同じ場面かの判定（covisibility）は、論文の仕上げの学習と同じく画像 1 を左右反転した組を負例にして学べるが、既定では使わない（評価でもこの判定で捨てない。公式の既定と同じ）。
- P4: 1/32 の RoPE の位置を学習時の大きさ / 推論時の大きさで縮める公式の NPE を、画像ごとの実際の大きさで行う。推論は長辺 1,152 px 以下に縮めて行う（公式の MegaDepth の test の大きさ。1,600 px のままでは 1/8 の双方向 softmax が 1 対で数 GB になる）。
- P5: 公式は推論コードだけなので、学習は論文（3.3〜3.5 節）から作った。
  - 2 段で学習する: 前半は matcher（粗い対応の NLL + 位置の頑健な回帰 + 0.1 × 重なりの BCE）、後半は matcher を固定して refiner（各段で位置の回帰 + 0.01 × 重なりの BCE + 0.001 × 精度行列のガウス NLL）。公式は 2 回の学習に分けるが、ここでは 1 回の学習の前半・後半にした（学習率の変化も 1 本）。
  - 固定の encoder は ConvNeXt-T の 1/16 の段（384 ch、線形層で 768 ch にする。足した層はこれだけ）と 1/32 の段（768 ch、2 倍に拡大）。そのため multi-view ViT の幅が 768 になる（公式は ViT-L の 1024）。
  - refiner の特徴は同じ ConvNeXt-T（学習する）から 1/1・1/2・1/4 の 64・128・256 ch を作る（公式の VGG19-BN と同じ大きさ）。
  - refiner の重みの EMA（0.999）を推論に使う（論文と同じ）。
  - 公式と同じ所で bfloat16 の autocast を使う（CPU では学習の逆伝播が使えないので、CPU の動作確認だけ切った）。
  - 推論は公式の MegaDepth-1500 の設定（800 px の正方形で matcher、1,024 px でもう一度 refiner、双方向、5,000 対を KDE で偏りなく抜く）を全 benchmark で使う。

## 方式ごとの test の精度

学習していないので、まだない。

## 実行とファイル

```bash
# 学習 + test（GPU）
.venv/bin/python keypoint_detection/05_feature_matching/exp05004_arch_comparison/run.py --config p2_lightglue
# 動作確認（CPU、数 step）
.venv/bin/python keypoint_detection/05_feature_matching/exp05004_arch_comparison/run.py --config p2_lightglue --smoke --device cpu
# 公式コードとの一致確認
.venv/bin/python -m unittest discover keypoint_detection/05_feature_matching/exp05004_arch_comparison/tests
```
