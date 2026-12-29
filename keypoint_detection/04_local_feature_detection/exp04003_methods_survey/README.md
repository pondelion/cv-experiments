# exp04003: 局所特徴点の検出・記述の手法調査

## 目的

**画像 1 枚から、位置・スコア・記述子の組を出し、別の画像の同じ物理点と記述子で対応付けられるようにするタスク**について手法を調べ、[exp04004](../exp04004_arch_comparison/README.md) で比べる方式を決める。
対象のカテゴリを前提にしないタスクなので、人以外への流用はそのままできる。選定では、学習に何のデータ（深度・姿勢・SfM の track・画像対のラベル）が要るか、COCO の画像だけ（ホモグラフィの画像対）で学習できるかを軸にする。
完全に自作の方式（基準）、論文を基にした方式（2025〜2026 年を中心に、有名・高精度なものは古くても含める）、学習しないルールベースの方式の 3 系統を選ぶ。調査日は 2026-12-26。
本調査では学習・精度の計測はしていない。

## 結論: exp04004 で比べる方式

| ID | 方式 | 年 | 分類 | 学習の教師（公式） | 何と比べるか |
|---|---|---|---|---|---|
| R1 | [SIFT](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)（RootSIFT） | 2004 | ルールベース | — | 学習しない方式の代表。スケール・回転に不変 |
| R2 | [ORB](https://ieeexplore.ieee.org/document/6126544) | 2011 | ルールベース（2 値の記述子） | — | 最も速い方式の基準 |
| R3 | [AKAZE](http://www.bmva.org/bmvc/2013/Papers/paper0013/paper0013.pdf) | 2013 | ルールベース（2 値の記述子） | — | 非線形のスケール空間。SIFT と ORB の中間の速さ |
| R4 | [BRISK](https://ieeexplore.ieee.org/document/6126542) | 2011 | ルールベース（2 値の記述子） | — | R2 と同じ 2 値の記述子で、スケール空間の検出 |
| O1 | Harris の角 + 学習した記述子 | — | 自作 | 画像対の点の対応 | 検出をルールベースに固定し、記述子の学習だけの効果 |
| O2 | 8×8 の区画ごとの検出 + 記述子 | — | 自作 | 画像対の点の対応 | O1 に対する、検出の学習の効果 |
| O3 | O2 + 全解像度の記述子（backbone の 4 段の特徴を全解像度で合わせた地図から読む） | — | 自作 | 画像対の点の対応 | O2（1/4 の解像度の記述子）に対する、高解像度の記述子の効果 |
| O4 | O3 + 画像全体の attention | — | 自作 | 画像対の点の対応 | O3 に対する、画像全体の文脈の効果 |
| P1 | [SuperPoint](https://arxiv.org/abs/1712.07629) | 2018 | 合成図形 + 自己教師 | 合成図形の角、COCO のホモグラフィ | COCO だけで学習する方式の原型 |
| P2 | [ALIKED](https://arxiv.org/abs/2304.03608) | 2023 | 微分できる検出 + 変形する記述 | MegaDepth の深度・ホモグラフィ | 広く使われる軽量の方式。exp04002 の確認にも使った |
| P3 | [XFeat](https://arxiv.org/abs/2404.19174) | 2024 | 軽量 | MegaDepth・COCO のホモグラフィ、検出は ALIKE からの蒸留 | CPU での速さを重視した方式 |
| P4 | [SiLK](https://arxiv.org/abs/2304.06194) | 2023 | 自己教師 | 任意の画像のホモグラフィ（公式は COCO） | 対応の正しさを検出の教師にする、単純な方式 |
| P5 | [RDD](https://arxiv.org/abs/2505.08013) | 2025 | 変形 attention の transformer | MegaDepth と空撮・地上の画像対の深度 | 画像の広い範囲を見る記述子 |
| P6 | [RIPE](https://arxiv.org/abs/2507.04839) | 2025 | 強化学習 | 同じ場所か違う場所かのラベルだけの画像対 | 点の対応の正解なしに、推定の inlier の数を報酬にする |
| P7 | [TraqPoint](https://arxiv.org/abs/2602.20630) | 2026 | 強化学習 | MegaDepth の画像の系列（深度・姿勢） | 2 枚ではなく複数の画像にわたって追えるかを報酬にする |

- 学習はすべて COCO train2017 の 20,000 枚から作るホモグラフィの画像対（[exp04001](../exp04001_dataset_preparation/README.md)）で行う。公式が深度・姿勢を使う方式（P2・P3・P5・P7）は、同じ損失をホモグラフィの対応点で計算する。
- 学習する方式の backbone は、公平に比べるため timm の学習済みの網にそろえる（DINOv3 ConvNeXt-T。軽さが売りの P2・P3 は MobileNetV4-Conv-S）。head・損失・解像度は公式のままにする（詳細は [exp04004](../exp04004_arch_comparison/README.md#backbone)）。自作の方式は、同じ backbone の上で 1 つずつ変更を足す。
- ルールベースの方式は OpenCV の実装を使い、学習せずに同じ評価にかける。2 値の記述子は ±1 のベクトルにして L2 で正規化する。こうすると距離の順序がハミング距離と同じになり、他の方式と同じ相互最近傍で対応付けられる。
- R3（AKAZE）・R4（BRISK）は OpenCV 5 で contrib の版に移り、標準の版（本リポジトリの環境の 5.0.0）にはない。評価のときだけ opencv-contrib を一時的に使う（[exp04004](../exp04004_arch_comparison/README.md#方式ごとの-test-の精度)）。

<details>
<summary>比べない・後に回す方式と理由</summary>

| 方式 | 年 | 理由 |
|---|---|---|
| [DISK](https://arxiv.org/abs/2006.13566)（Apache-2.0） | 2020 | 強化学習の方式。報酬に深度による点の対応が要る。強化学習は新しい P6・P7 で代表させる |
| [DeDoDe v2](https://arxiv.org/abs/2404.08928)（MIT） | 2024 | 検出を SfM の track（多数の画像で再構成された 3D 点）の位置で学習する。ホモグラフィの画像対では track の意味が変わる |
| [DaD](https://arxiv.org/abs/2503.07347)（MIT） | 2025 | 検出器だけの方式で、記述子は別の方式（DeDoDe）を使う。強化学習の検出は P6・P7 で比べる |
| [LiftFeat](https://arxiv.org/abs/2505.03422) | 2025 | XFeat に、単眼の深度推定モデルから作った面の向きの教師を足したもの。公式リポジトリにライセンスの記載がない。構造は P3 で比べる |
| [EdgePoint2](https://arxiv.org/abs/2504.17280)（MIT） | 2025 | 組み込み機器向けの軽量の方式。公式は推論コードだけで、学習コードがない |
| [CLIDD](https://arxiv.org/abs/2601.09230)（MIT） | 2026 | ALIKED の検出を蒸留し、記述子を作り直す軽量の方式。公式は推論コードだけ。学習済みの ALIKED を教師に使う |
| [RIPE++](https://arxiv.org/abs/2608.19693) | 2026 | P6 の改良（同じ場所の画像対だけから、点ごとの報酬を作る）。P6 を実装した後に、その差分として足せる |
| [SANDesc](https://arxiv.org/abs/2601.13126) / [Booster++](https://arxiv.org/abs/2612.01161) | 2026 | 既存の検出器の点に記述子を付け直す・強める方式で、検出と記述の両方を出す方式ではない |
| [R2D2](https://arxiv.org/abs/1906.06195) | 2019 | 繰り返し現れる場所と識別できる場所を別の map で出す。公式は非商用のライセンス。ALIKED・SiLK で代表させる |
| [Key.Net](https://arxiv.org/abs/1904.00889) / [UnsuperPoint](https://arxiv.org/abs/1907.04011) / [ALIKE](https://arxiv.org/abs/2112.02906) | 2019〜2022 | それぞれ P1・P2 の系統の前身・類似で、後継を選んだ |
| SURF / KAZE | 2006 / 2012 | SURF は OpenCV の特許のある部分（nonfree）にあり、標準の版に入っていない。KAZE は AKAZE（R3）の遅い前身 |

</details>

## 方式の分類

| 分類 | 何をするか | 学習に要るもの | 弱点 |
|---|---|---|---|
| ルールベース | 画像の勾配・明るさの比較から、角・blob を見つけ、周りの勾配の分布や明るさの比較を記述子にする | なし | 照明の大きな変化・繰り返し模様・ぼけに弱い |
| 自己教師（ホモグラフィ） | 同じ画像を 2 通りに変形した画像対で、対応点の記述子を近く、他を遠くする。検出は、両方の画像で同じ点が選ばれるように学習する | 画像だけ | 立体物の視点変化（隠れ・奥行き）は教師に入らない |
| 深度・姿勢の教師 | 実写の画像対で、深度と姿勢から求めた対応点を教師にする | 多数の視点の画像と SfM の再構成（MegaDepth） | データの準備が大きい |
| 強化学習 | 点を確率的に選び、対応付けや姿勢の推定の結果を報酬にして検出を学習する | 公式は深度・姿勢、または画像対のラベル | 学習が不安定になりやすい |

<details>
<summary>検出の表し方の違い</summary>

- 区画ごとの分類（SuperPoint・XFeat）: 8×8 画素の区画ごとに、64 画素のどれか、または「点なし」の 65 クラスに分類する。区画に点は最大 1 個。
- スコアの画像と局所最大（ALIKED・SiLK・RDD・RIPE）: 画素ごとのスコアから局所最大（NMS）を取る。ALIKED は周りの画素のスコアの重み付き平均で、画素より細かい位置を出す（微分できる）。
- 強化学習（RIPE・TraqPoint・DISK）: スコアを確率とみなして点を抽出し、選んだ点の結果の良し悪しで確率を更新する。

</details>

## 2025〜2026 年の手法

| 手法・発表 | 年 | 仕組み | 学習データ | 公式コード（ライセンス） |
|---|---|---|---|---|
| TraqPoint（CVPR 2026 oral） | 2026 | 2 段で学習する。1 段目は変形 attention の transformer の記述子（RDD と同じ構造で、backbone は DINOv3 の ConvNeXt-B）を対応点で学習する。2 段目は記述子を固定し、検出の確率を、複数の画像にわたる track の一貫性と識別性を報酬にした policy gradient で学習する | MegaDepth の画像の系列 | [xiaomi-research/traqpoint](https://github.com/xiaomi-research/traqpoint)（Apache-2.0、学習コードあり） |
| RIPE（ICCV 2025） | 2025 | VGG の複数層の特徴（hypercolumn）。8×8 の区画ごとに点を抽出し、相互最近傍の対応から基礎行列を RANSAC で推定。同じ場所の画像対なら inlier の数を報酬、違う場所の対なら罰にする（REINFORCE）。記述子は inlier の対応で対照学習 | 同じ場所か違う場所かのラベルだけの画像対（MegaDepth・ACDC・Tokyo） | [fraunhoferhhi/RIPE](https://github.com/fraunhoferhhi/RIPE)（Fraunhofer の非商用ライセンス） |
| RDD（CVPR 2025） | 2025 | 記述子は ResNet-50 の複数の解像度の特徴に変形 attention の transformer（4 層）をかけ、画像の広い範囲を参照する。検出は別の小さな CNN で、ALIKED と同じ損失（位置の再投影誤差・ピークの鋭さ・スコアの一致） | MegaDepth と、自分たちで集めた空撮・地上の画像対 | [xtcpete/rdd](https://github.com/xtcpete/rdd)（Apache-2.0、学習コードあり） |
| CLIDD | 2026 | ALIKED の検出を蒸留し、層ごとに独立に変形した位置から特徴を取る軽量の記述子 | MegaDepth | [HITCSC/CLIDD](https://github.com/HITCSC/CLIDD)（MIT、推論のみ） |
| EdgePoint2 | 2025 | 3 解像度の軽量な encoder。記述子を 32〜64 次元に圧縮し、直交 Procrustes の損失で学習 | MegaDepth | [HITCSC/EdgePoint2](https://github.com/HITCSC/EdgePoint2)（MIT、推論のみ） |
| LiftFeat（ICRA 2025） | 2025 | XFeat の構造に、単眼の深度推定から作った面の向きの予測を足し、記述子に 3D の手がかりを混ぜる | MegaDepth・COCO | [lyp-deeplearning/LiftFeat](https://github.com/lyp-deeplearning/LiftFeat)（記載なし） |
| DaD | 2025 | 強化学習で学習した「明るい点」と「暗い点」の 2 つの検出器を 1 つに蒸留 | MegaDepth | [Parskatt/dad](https://github.com/Parskatt/dad)（MIT） |

## 有名な方式・強い基準

| 手法・発表 | 年 | 仕組み | 学習データ | 公式コード（ライセンス） |
|---|---|---|---|---|
| XFeat（CVPR 2024） | 2024 | 灰色の画像、1/8 の解像度の 64 次元の特徴。検出は区画ごとの 65 クラス、信頼度の head、半密な対応の細かい補正の MLP。記述子は対応点の双方向 softmax、検出は ALIKE の点を教師にした蒸留 | MegaDepth と COCO 2 万枚のホモグラフィを 6:4（COCO だけの設定も公式にある） | [verlab/accelerated_features](https://github.com/verlab/accelerated_features)（Apache-2.0、学習コードあり） |
| ALIKED（IEEE TIM 2023） | 2023 | 小さな CNN の 4 段の特徴を合わせ、スコアの画像から微分できる局所最大で点を出す。記述子は点ごとに変形した位置の特徴を集める（SDDH） | MegaDepth の深度と、R2D2 のホモグラフィの画像対 | [Shiaoming/ALIKED](https://github.com/Shiaoming/ALIKED)（BSD-3-Clause）。**学習コードは非公開で、前身の [ALIKE](https://github.com/Shiaoming/ALIKE) の学習コードを使うよう案内** |
| SiLK（ICCV 2023） | 2023 | 解像度を落とさない VGG で、画素ごとの 128 次元の記述子とスコア。記述子は双方向の対応の確率（softmax）で学習し、スコアは「その画素の記述子の相互最近傍が正しい対応か」を教師にした 2 値分類 | COCO のランダムなホモグラフィ | [facebookresearch/silk](https://github.com/facebookresearch/silk)（GPL-3.0、学習コードあり） |
| SuperPoint（CVPRW 2018） | 2018 | VGG 型の encoder（1/8）、区画ごとの 65 クラスの検出、256 次元の記述子。合成図形の角で検出器（MagicPoint）を学習し、COCO の画像を 100 通りに変形して検出を集約した結果（homographic adaptation）を教師に、検出と記述子を学習 | 合成図形、COCO | 公式は重みのみ（MagicLeap、非商用）。[rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint)（MIT、TensorFlow の再現と学習コード） |
| DISK（NeurIPS 2020） | 2020 | U-Net。区画ごとに点を抽出し、深度で求めた対応の正誤を報酬にする強化学習 | MegaDepth | [cvlab-epfl/disk](https://github.com/cvlab-epfl/disk)（Apache-2.0） |
| SIFT / ORB / AKAZE / BRISK | 2004〜2013 | ガウシアンの差のスケール空間の極値と勾配の向きの分布（SIFT）、FAST の角と明るさの 2 値比較（ORB・BRISK）、非線形の拡散のスケール空間（AKAZE） | — | OpenCV（Apache-2.0） |

<details>
<summary>公開モデルの値（exp04002、参考）</summary>

[exp04002](../exp04002_evaluation/README.md) で、公開の学習済みの重みを本実験と同じ評価にかけた値。公開の重みは公式のデータ（MegaDepth など）で学習しているので、COCO だけで学習する本実験の値とは学習データが違う。

</details>

## 本実験の条件で必要な変更

| 方式 | 公式との違い | 理由 |
|---|---|---|
| 全方式 | 学習は COCO 20,000 枚のホモグラフィの画像対。checkpoint は COCO の val の 500 対で選ぶ | 方式の差だけを比べるため。手元のデータで、アノテーションなしで作れる |
| P2・P5 | 深度による対応点の代わりに、ホモグラフィによる対応点で同じ損失を計算する | MegaDepth の学習データを使わない |
| P2 | 学習は ALIKE の公式の学習コード（損失・手順）に ALIKED の網を載せる | ALIKED の学習コードは非公開で、公式も ALIKE の学習コードを案内している |
| P3 | 検出の蒸留の教師を、公開の ALIKE ではなく、本実験で COCO だけで学習した P2 にする。COCO だけの公式の設定（xfeat_synthetic）を使う | 公開の ALIKE は MegaDepth で学習しているので、使うと学習データがそろわない |
| P6 | 同じ場所の画像対はホモグラフィの画像対、違う場所の画像対は別の COCO 画像の組。RANSAC で推定するのは基礎行列ではなくホモグラフィ | 画像対のラベルだけで学習する方式なので、ホモグラフィで正の対、別の画像で負の対を作れる |
| P7 | 系列は、同じ画像を複数のホモグラフィで変形した画像の列で作る | MegaDepth の系列を使わない。ホモグラフィなら全画像の間の対応が分かる |
| P1 | 合成図形のデータは自作の生成器で作る（公式の再現と同じ図形の種類） | 公式の生成コードは TensorFlow |

<details>
<summary>学習データがホモグラフィだけであることの影響</summary>

- ホモグラフィの画像対は平面の変形なので、立体物の視点変化（隠れ・奥行きによるずれ）が教師に入らない。公式が MegaDepth で学習する方式は、MegaDepth-1500 の値が公開の重みより下がることが予想される。
- ホモグラフィで公式に学習する方式（P1・P4）と、深度で学習する方式（P2・P3・P5・P7）の、学習データを替えたことによる差は、exp04002 の公開の重みの値と比べて記録する。

</details>

## 適用条件の違いをカバーする比較軸

以下は実施済みの比較ではなく、手法の選定と後の実験で確かめる範囲。

| 条件の違い | 関係する方式・機構 | 確かめること |
|---|---|---|
| 計算資源（CPU・組み込み機器・ブラウザ） | R1〜R4、P3、O の backbone | 1 枚の抽出の時間（GPU、CPU の 1 / 4 スレッド）と精度 |
| 回転・大きなスケールの変化 | R1（回転・スケールに不変）、P2 の変形する記述 | HPatches の視点変化、COCO の val（最大 45 度の回転） |
| 照明の変化 | 全方式 | HPatches の照明変化 |
| 立体物の視点変化 | 全方式（学習はホモグラフィのみ） | MegaDepth-1500 |
| 長い系列での追跡（SLAM・SfM） | P7 | 2 枚の評価との差（後の実験） |
| 学習データの種類（深度の有無） | P2・P3・P5・P7 の公式は深度を使う | 公開の重みの値との差 |

## 調査で分かったこと

- 局所特徴の方式を、ルールベース・ホモグラフィの自己教師・深度の教師・強化学習に分けて調べ、ルールベース 4 方式、自作 4 方式、論文を基にした 7 方式を選んだ。
- 論文の方式のうち、COCO のホモグラフィで公式に学習するのは SuperPoint・SiLK（と XFeat の COCO だけの設定）。ALIKED・RDD・TraqPoint は深度の対応点をホモグラフィの対応点に替え、RIPE は画像対のラベルをホモグラフィの正の対と別の画像の負の対で作る。
- 学習コードが公開されているもの（P3〜P7）は自作を公式と数値で照合できる。P2 は ALIKED の網と推論コード、ALIKE の学習コードと照合する。P1 は TensorFlow の再現コードと照合する。

[04: 局所特徴点の検出・記述](../README.md)
