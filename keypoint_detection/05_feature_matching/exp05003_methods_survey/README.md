# exp05003: 画像間の特徴点マッチングの手法調査

## 目的

**同じ場面・物体を写した 2 枚の画像から、同じ物理点の組（対応点）を出すタスク**について手法を調べ、[exp05004](../exp05004_arch_comparison/README.md) で比べる方式を決める。
対象のカテゴリを前提にしないタスクで、人物に特化した方式は選ばない。選定では、COCO の画像だけ（ホモグラフィの画像対）で学習できるか、公式の学習コードがあるかを軸にする。
完全に自作の方式（基準）、論文を基にした方式（2025〜2026 年を中心に、有名・高精度なものは古くても含める）、学習しないルールベースの方式の 3 系統を選ぶ。調査日は 2026-12-27。
本調査では学習・精度の計測はしていない。

## 結論: exp05004 で比べる方式

| ID | 方式 | 年 | 分類 | 入力 | 何と比べるか |
|---|---|---|---|---|---|
| R1 | 記述子の相互最近傍 | — | ルールベース | 特徴点・記述子 | 04xxx の比較で固定した対応付け。全方式の基準 |
| R2 | R1 + [比の検定](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)（Lowe） | 2004 | ルールベース | 特徴点・記述子 | 1 番目と 2 番目に近い候補の距離の比で、紛らわしい対応を捨てる効果 |
| R3 | [GMS](https://openaccess.thecvf.com/content_cvpr_2017/papers/Bian_GMS_Grid-based_Motion_CVPR_2017_paper.pdf) | 2017 | ルールベース | 特徴点・記述子 | 近くの対応が同じ向きに動くかの数え上げで、誤った対応を捨てる |
| R4 | [AdaLAM](https://arxiv.org/abs/2006.04250) | 2020 | ルールベース | 特徴点・記述子・スケール・向き | 局所ごとのアフィン変換との一致で、誤った対応を捨てる |
| O1 | 記述子の MLP + 双方向 softmax | — | 自作 | 特徴点・記述子 | 点ごとに記述子を変換するだけの学習の効果（周りの点を見ない） |
| O2 | O1 + 位置の符号化 + 自己・相互 attention | — | 自作 | 特徴点・記述子 | O1 に対する、画像内・画像間の文脈の効果 |
| O3 | O2 + 点の位置の画像特徴（共通の backbone） | — | 自作 | 特徴点・記述子・画像 | O2 に対する、記述子以外の画像の情報の効果 |
| O4 | 1/8 の特徴の相関 + 1/2 の窓での位置の補正 | — | 自作（特徴点を使わない） | 画像 | 特徴点を使わずに画像対から直接対応を出す、最も単純な方式 |
| P1 | [SuperGlue](https://arxiv.org/abs/1911.11763) | 2020 | attention + 最適輸送 | 特徴点・記述子 | 学習する対応付けの原型 |
| P2 | [LightGlue](https://arxiv.org/abs/2306.13643) | 2023 | attention + 適応的な打ち切り | 特徴点・記述子 | P1 を速く正確にした、広く使われる方式 |
| P3 | [FlexGlue](https://arxiv.org/abs/2610.32976) | 2026 | 疎から密へ | 特徴点（両方の画像）・画像 | 画像 1 の側の検出に頼らず、任意の画素に対応先を出す。対応しない画像対を判定して捨てる |
| P4 | [EDM](https://arxiv.org/abs/2503.05122) | 2025 | 半密（特徴点を使わない） | 画像 | 粗い格子の対応を細かく補正する LoFTR 系の、速さを重視した方式 |
| P5 | [RoMa v2](https://arxiv.org/abs/2511.15706) | 2025 | 密（特徴点を使わない） | 画像 | 全画素の対応と確信度を出す方式で、精度が最も高い系統 |

- 学習はすべて COCO train2017 の 20,000 枚から作るホモグラフィの画像対（[exp05001](../exp05001_dataset_preparation/README.md)）で行う。checkpoint は COCO の val の 500 対で選ぶ。
- **特徴点を使う方式（R・O1〜O3・P1〜P3）の特徴点・記述子は SIFT に固定する**（1,024 点、MegaDepth は 2,048 点）。理由は 2 つある。学習しない特徴なので、パイプライン全体が COCO だけで学習したことになる。また LightGlue の公開の重みが SIFT 用にあるので（[exp05002](../exp05002_evaluation/README.md)）、COCO だけで学習した P2 と比べられる。04xxx の学習後に、最も良い特徴に替えた比較を別に行う。
- 画像を入力にとる方式（O3・O4・P3〜P5）の backbone は、04xxx と同じ timm の DINOv3 ConvNeXt-T にそろえる。P3 の公式は DINOv3 ConvNeXt-B、P4 は ResNet、P5 は DINOv3 の ViT を使う。
- ルールベースの R2〜R4 は、R1 と同じ SIFT の特徴にかける。AdaLAM は kornia の実装を使う。GMS の公式（OpenCV の contrib の版）は本リポジトリの環境の OpenCV にないので、自作して、一時的に入れた contrib の版と照合する（04xxx の AKAZE・BRISK と同じ扱い）。

<details>
<summary>比べない・後に回す方式と理由</summary>

| 方式 | 年 | 理由 |
|---|---|---|
| [LoMa](https://arxiv.org/abs/2604.04931)（MIT） | 2026 | matcher は LightGlue から適応的な打ち切りを除いた構造で、新しい点は 16 種の学習データ・記述子（DeDoDe）・学習の手順。特徴と学習データを固定する本実験では P2 との差が小さい |
| [検出器によらない LightGlue](https://arxiv.org/abs/2602.08430) | 2026 | 複数の検出器の点で LightGlue を学習し直す方法で、構造は P2 と同じ。近すぎる点を除く工夫は、P2 の学習の 1 か所の変更として後で足せる。公式コードは見つからなかった |
| [CasP](https://arxiv.org/abs/2507.17312)（Apache-2.0） | 2025 | 半密の方式。公式は推論コードだけ。半密は学習コードのある P4 で代表させる |
| [JamMa](https://openaccess.thecvf.com/content/CVPR2025/papers/Lu_JamMa_Ultra-lightweight_Local_Feature_Matching_with_Joint_Mamba_CVPR_2025_paper.pdf)（MIT） | 2025 | 軽量の半密の方式。公式は mamba_ssm の CUDA カーネルが要り、CPU での確認・CPU の端末への展開ができない |
| [Efficient LoFTR](https://arxiv.org/abs/2403.04765) / [LoFTR](https://arxiv.org/abs/2104.00680) | 2024 / 2021 | P4 の前身。LoFTR は公開の重みを exp05002 で評価した。Efficient LoFTR は 2026 年に、組織での利用に登録が要るライセンス（PRL）に変わった |
| [UFM](https://arxiv.org/abs/2506.09278)（コードは BSD-3、重みは CC BY-NC） | 2025 | 密の方式。学習コードがない。P5 が学習データの作り方を参考にしている |
| [MASt3R](https://arxiv.org/abs/2406.09756)（CC BY-NC-SA） | 2024 | 対応と同時に 3D の点群を出す方式で、学習に 3D の正解が要る。非商用のライセンス |
| [RoMa](https://arxiv.org/abs/2305.15404)（MIT） / [DKM](https://arxiv.org/abs/2202.00667) | 2024 / 2023 | P5 の前身 |
| [OmniGlue](https://arxiv.org/abs/2405.12979)（Apache-2.0） | 2024 | 特徴点の対応付けに DINOv2 の特徴を使う方式。公式は推論コードだけ。画像特徴を足す効果は O3・P3 で比べる |
| [MatchAnything](https://arxiv.org/abs/2501.07556) | 2025 | 異なる種類の画像（可視・赤外など）の間の対応のための大規模な事前学習で、構造は既存の方式。学習コードは未公開 |
| [ALoMa](https://arxiv.org/abs/2611.18170) | 2026 | LoMa に点ごとのアフィン変換の head を足すもの。アフィン変換は本実験の評価にない |
| [GlueStick](https://arxiv.org/abs/2304.02008) | 2023 | 線分も対応付ける方式。本実験は点の対応だけを扱う |

</details>

## 方式の分類

| 分類 | 何をするか | 学習に要るもの | 弱点 |
|---|---|---|---|
| ルールベース | 記述子の距離で候補を作り、比の検定や周りの対応との一致で誤りを捨てる | なし | 記述子が紛らわしい場所（繰り返し模様・大きな視点変化）では、正しい候補がそもそも出ない |
| 疎（特徴点同士） | 2 枚の特徴点の集合に attention をかけ、対応の確率の行列から組を選ぶ | 特徴点の対応の正解 | 両方の画像で同じ点が検出されないと対応が出ない |
| 疎から密へ | 片方の画像の点について、もう一方の画像の任意の画素に対応先を出す | 画素の対応の正解 | 画像全体の特徴を計算するので、疎より重い |
| 半密・密（特徴点を使わない） | 画像の特徴の格子同士を対応付け、細かい位置を補正する | 画素の対応の正解 | 計算量・メモリが大きい。高い解像度ほど重い |

<details>
<summary>対応の確率の作り方の違い</summary>

- 双方向 softmax（O1〜O4・P2・P4）: 点同士の類似度の行列に、行方向と列方向の softmax をかけて掛け合わせる。P2 はこれに、点ごとの「対応がある確率」を掛ける。
- 最適輸送（P1）: 類似度の行列に「対応なし」の行と列を足し、Sinkhorn の反復で行と列の和をそろえる。
- 画素への対応先（P3・P5）: 画像 1 の特徴の地図との類似度の softmax から対応先の座標を出し、確信度を別に出す。細かい位置は回帰で補正する。

</details>

## 2025〜2026 年の手法

| 手法・発表 | 年 | 仕組み | 学習データ | 公式コード（ライセンス） |
|---|---|---|---|---|
| FlexGlue | 2026 | LightGlue の作者による。両方の画像を DINOv3 ConvNeXt-B で 1/8 の特徴の地図にし、transformer で画像内・画像間の文脈を混ぜる。画像 0 の点の位置で特徴を読み、画像 1 の地図との相関の窓つき soft-argmax で粗い対応先を出し、小さな head で画素以下に補正する。各層で画像対が同じ場面かを判定し、違う対は LightGlue と同じく早く打ち切る。点を与えず格子にすると密な対応になる | 公式の学習コードが未公開で、未確認 | [cvg/FlexGlue](https://github.com/cvg/FlexGlue)（MIT、backbone の重みは DINOv3 のライセンス）。**推論コードのみ。学習コードは glue-factory で公開予定** |
| LoMa | 2026 | LightGlue と同じ構造の matcher に、DeDoDe の記述子と DaD の検出を組み合わせ、16 種のデータで学習する | MegaDepth・ScanNet++・BlendedMVS など | [davnords/loma](https://github.com/davnords/loma)（MIT、matcher は Apache-2.0、学習コードあり） |
| RoMa v2（ECCV 2026） | 2025 | DINOv3 の特徴に 2 枚を交互に見る ViT をかけ、全画素のコサイン類似度の softmax で画像 1 の位置の埋め込みを集めて、粗い対応先を出す（RoMa のガウス過程を 1 頭の attention に替えた）。多段の CNN で細かく補正し、対応の確からしさを共分散で出す | UFM と同じ方針の多数のデータ | [Parskatt/romav2](https://github.com/Parskatt/romav2)（MIT、DINOv3 は別のライセンス）。**推論コードのみ** |
| EDM（ICCV 2025） | 2025 | 次元の小さい深い ResNet の 1/32 までの特徴に、深い段から順に 2 枚の相関を注入して混ぜ（Correlation Injection Module）、1/8 の格子で対応付ける。細かい位置は、熱マップを作らず縦・横の軸ごとの回帰で画素以下まで出す。ONNX への変換も公式にある | MegaDepth | [chicleee/EDM](https://github.com/chicleee/EDM)（Apache-2.0、学習コードあり） |
| CasP（ICCV 2025） | 2025 | 粗い対応の候補を 1 対多で出し、その範囲の中だけで細かい対応を探す 2 段の相互 attention | MegaDepth | [pq-chen/CasP](https://github.com/pq-chen/CasP)（Apache-2.0、推論のみ） |
| JamMa（CVPR 2025） | 2025 | 2 枚の特徴を交互に並べて Mamba で走査する、超軽量の半密の方式 | MegaDepth | [leoluxxx/JamMa](https://github.com/leoluxxx/JamMa)（MIT、学習コードあり、CUDA が要る） |
| 検出器によらない LightGlue | 2026 | 複数の検出器の点で LightGlue を学習し直す。精度の差は記述子より検出で決まり、近すぎる点を除くのが効くと報告 | MegaDepth | 見つからなかった |

## 有名な方式・強い基準

| 手法・発表 | 年 | 仕組み | 学習データ | 公式コード（ライセンス） |
|---|---|---|---|---|
| LightGlue（ICCV 2023） | 2023 | 9 層の自己・相互 attention（位置は回転の符号化）、双方向 softmax と点ごとの対応の確率。層ごとに確信度を出し、十分なら早く打ち切り、対応しない点を途中で除く | ホモグラフィで事前学習してから MegaDepth で調整 | [cvg/LightGlue](https://github.com/cvg/LightGlue)（Apache-2.0）。学習は [glue-factory](https://github.com/cvg/glue-factory)（Apache-2.0、ホモグラフィの段の設定あり） |
| SuperGlue（CVPR 2020） | 2020 | 位置と記述子を足した入力に 9 回の自己・相互 attention、Sinkhorn の最適輸送 | ホモグラフィ・ScanNet・MegaDepth | 公式は推論のみ（Magic Leap、非商用）。glue-factory に損失つきの版がある |
| LoFTR（CVPR 2021） | 2021 | 1/8 の特徴の格子に線形 attention をかけて対応付け、1/2 の窓で補正する | MegaDepth・ScanNet | [zju3dv/LoFTR](https://github.com/zju3dv/LoFTR)（Apache-2.0） |
| GMS（CVPR 2017） / AdaLAM（ECCV 2020） | 2017 / 2020 | 正しい対応の近くには同じ向きに動く対応が多いことを使う。GMS は格子ごとの数え上げ、AdaLAM は局所ごとのアフィン変換の RANSAC | — | OpenCV の contrib の版（GMS）、[kornia](https://github.com/kornia/kornia)（Apache-2.0、AdaLAM） |

<details>
<summary>公開モデルの値（exp05002、参考）</summary>

[exp05002](../exp05002_evaluation/README.md) で、公開の学習済みの重みを本実験と同じ評価にかけた。公開の重みは MegaDepth などで学習しているので、COCO だけで学習する本実験の値とは学習データが違う。

</details>

## 本実験の条件で必要な変更

| 方式 | 公式との違い | 理由 |
|---|---|---|
| 全方式 | 学習は COCO 20,000 枚のホモグラフィの画像対。正解の対応はホモグラフィで点を写して作る | 方式の差だけを比べるため |
| P1・P2 | 特徴を SIFT に固定する。glue-factory の SIFT + LightGlue のホモグラフィの段の設定を基にし、MegaDepth の段は行わない | 公式の 2 段の学習の 1 段目が、本実験の学習データと同じ |
| P3 | 学習の損失・手順は論文から作る。網の順伝播は公式の推論コードと照合する。同じ場面かの判定（covisibility）は、論文の仕上げの学習と同じく画像 1 を左右反転した組を負例にして学べるようにするが、既定では使わない（評価は公式の既定どおりこの判定で捨てない） | 公式の学習コードが未公開 |
| P3〜P5、O3・O4 | backbone を DINOv3 ConvNeXt-T（timm の学習済み）にする | 04xxx と同じく、公平に比べるため backbone をそろえる |
| P5 | 学習の損失・手順は論文から作る。網の順伝播は公式の推論コードと照合する | 公式の学習コードが未公開 |

<details>
<summary>学習データがホモグラフィだけであることの影響</summary>

- ホモグラフィの画像対は平面の変形なので、隠れ・奥行きによる対応の消え方が学習に入らない。公式が MegaDepth で学習する方式（P2〜P5）は、MegaDepth-1500 の値が公開の重みより下がると予想される。
- 密な方式（P5）は、全画素で正解の対応が分かるホモグラフィの画像対と相性が良い。ただし画像の外に出る部分以外に「対応なし」の領域ができないので、確信度の学習は MegaDepth より単純になる。

</details>

## 適用条件の違いをカバーする比較軸

以下は実施済みの比較ではなく、手法の選定と後の実験で確かめる範囲。

| 条件の違い | 関係する方式・機構 | 確かめること |
|---|---|---|
| 計算資源（CPU・組み込み機器・ブラウザ） | R1〜R4、O1、P2 の打ち切り、P4 | 画像対 1 組の時間（GPU、CPU の 1 / 4 スレッド）と精度 |
| 繰り返し模様・紛らわしい記述子 | R2〜R4、O2・P1〜P3 の文脈 | HPatches の視点変化、MegaDepth-1500 |
| 検出の繰り返し性に頼らない対応 | P3〜P5、O4 | 疎な方式との差（特に大きな視点変化） |
| 同じ場面でない画像対の判定 | P3 | 別の画像の組での誤った対応の数（後の実験） |
| 特徴点の方式による違い | R・O1〜O3・P1〜P3 | 04xxx の学習後に、固定する特徴を替えた比較 |

## 調査で分かったこと

- 対応付けの方式を、ルールベース・疎・疎から密へ・半密・密に分けて調べ、ルールベース 4 方式、自作 4 方式、論文を基にした 5 方式を選んだ。
- 2026 年の新しい方式（FlexGlue・RoMa v2）は推論コードだけが公開されている。網は公式と照合し、学習は論文から作る。
- 特徴点を使う方式の比較では、学習しない SIFT の特徴に固定する。

[05: 画像間の特徴点マッチング](../README.md)
