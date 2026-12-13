# exp00001: データ・評価の基盤と比較対象の基準

## 目的

keypoint_detection/ の各サブタスクで使うデータ・評価指標・座標と可視性の表現・速度の測り方を整理する。
既存データを流用できる範囲を確認し、スクラッチ実装を比較する公開モデルの評価条件を定める。

## 現在の段階

2026-12-12 時点で、タスク別の評価方針とデータの利用範囲を整理し、手元の COCO の注釈・画像の存在を確認した。
2D keypoint detection は [exp01001](../../01_2d_keypoint_detection/exp01001_dataset_preparation/README.md) で分割を作成し、[exp01002](../../01_2d_keypoint_detection/exp01002_evaluation/README.md) で評価の少数データ検証まで実施済み。
公開モデルの推論・計測、学習は未実施。
本 README の評価手順は実装時の仕様であり、計測結果ではない。

## サブタスクとデータの利用範囲

タスク・対象・手法は別の軸として管理する。人の体・顔・手・全身、動物・物体は対象・部位の違いであり、サブタスク番号にはしない。
番号体系と各タスクの定義は [トップ README](../../README.md#番号体系とサブタスク一覧) に従う。

| 番号帯 | サブタスク | 既存データの利用 | 評価に不足するもの |
|---|---|---|---|
| 01xxx | 2D keypoint detection | COCO の画像・person_keypoints 注釈で学習・評価できる | 人以外や指・詳細な顔を評価する場合は別の点注釈 |
| 02xxx | Point tracking | 手元の動画で可視化・処理時間の確認ができる | 任意点の軌跡・遮蔽の正解。枠やマスクの ID では代用できない |
| 03xxx | 3D keypoint detection | COCO の 2D 関節を入力処理・可視化に使える | 3D 関節とカメラ情報。COCO だけで 3D 精度は評価できない |
| 04xxx | 局所特徴点の検出・記述 | COCO 画像と既知の幾何変換で再検出性・対応精度を測れる | 実写の視点・照明変化に対する評価画像対と幾何の正解 |
| 05xxx | 特徴点マッチング | 同じ COCO 画像から変換した画像対で対応を評価できる | 実写の画像間対応・カメラ姿勢などの正解 |
| 06xxx | 意味的対応点の推定 | COCO の同名関節の注釈を使った人体間対応の限定的な評価は可能 | 別カテゴリ・別個体間の意味的対応点。局所特徴の幾何変換とは区別する |
| 07xxx | Pose tracking | 手元の人物動画で推論結果を確認できる | フレームごとの関節と対象 ID を組にした正解 |
| 08xxx | 3D point tracking | 手元の動画で入出力・可視化を確認できる | 3D 軌跡・可視性、評価に必要な座標系・カメラ情報 |

データの追加取得は各タスクの着手時に必要な範囲で行う。現段階では追加ダウンロードを行わず、画像・動画を実験ごとに複製しない。
疑似ラベルや幾何変換から作った正解は、その出どころを記録し、人手・実測の正解を使った評価と分ける。

## ベンチマークと評価指標

以下はタスク別の参照用の一覧。未入手のデータも含み、すべてをダウンロードする計画ではない。
配布データの版・分割・利用条件・必要容量は、各タスクの着手時に確認する。

| サブタスク | ベンチマーク・評価実装 | 測るもの・比較条件 |
|---|---|---|
| 2D keypoint detection | [COCO Keypoints](https://cocodataset.org/#keypoints-eval)、[COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) | OKS に基づく AP・AR。正解の枠を与える条件と、検出器込みの条件を分ける |
| Point tracking | [TAP-Vid / TAPNet](https://github.com/google-deepmind/tapnet) | Average Jaccard、位置の閾値別の正解率、Occlusion Accuracy。点の指定方法と座標の正規化は公式評価に合わせる |
| 3D keypoint detection | [Human3.6M](http://vision.imar.ro/human3.6m/description.php) | MPJPE(平均関節位置誤差)と PA-MPJPE(位置合わせ後の誤差)。関節集合・単位・root 相対座標・入力する 2D 座標の出どころを区別する |
| 局所特徴点・マッチング | [HPatches](https://github.com/hpatches/hpatches-benchmark)、[ALIKED](https://github.com/Shiaoming/ALIKED) の画像間マッチング評価 | 再検出性、対応精度、ホモグラフィ推定の誤差。切り出し済みパッチの記述子評価と、全画像での検出・対応評価は区別する |
| 意味的対応点 | [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/index.html) | PCK(閾値以内に対応できた点の割合)。正規化に使う大きさ・閾値・集計方法を記載する |
| Pose tracking | [PoseTrack / poseval](https://github.com/leonid-pishchulin/poseval) | 関節検出の AP と、ID 対応を含む追跡評価。版ごとの公式手順を使い、枠の MOT の指標だけで代用しない |
| 3D point tracking | [TAPIP3D](https://tapip3d.github.io/) の評価設定 | 3D 位置・可視性・軌跡の精度。深度・カメラ情報が正解か予測か、カメラ / 世界座標かを記載する |

MPJPE と PA-MPJPE、PCK の異なる正規化、2D と 3D の追跡精度など、定義が異なる値を同じ列に混ぜない。
指標は公式の評価コードを基準にし、単に同名の自作指標を用意して一致したとみなさない。

## 手元の COCO の確認

### 配置と集計

元データは [datasets/coco/](../../../datasets/coco/) を参照する。
画像の数は注釈 JSON の images、人物数は annotations から集計した。キーポイント付き人物は `num_keypoints > 0` かつ `iscrowd == 0` とする。

| 分割 | 画像 | 人物注釈の総数 | キーポイント付き人物 | その人物を含む画像 |
|---|---:|---:|---:|---:|
| train2017 | 118,287 | 262,465 | 149,813 | 56,599 |
| val2017 | 5,000 | 11,004 | 6,352 | 2,346 |

- 画像: `datasets/coco/train2017/`・`datasets/coco/val2017/`。
- 注釈: `datasets/coco/annotations/person_keypoints_train2017.json`・`person_keypoints_val2017.json`。
- 注釈内の全画像について、対応する画像ファイルの欠損は 0。画像の全件デコードによる破損確認は未実施。
- 全人物注釈の `keypoints` は 51 要素(17 点 × x・y・v)で、長さの不一致は 0。
- カテゴリは `person`(category_id = 1)のみ。物体検出の 80 クラスに点注釈が付いているわけではない。
- 人物の枠・面積・マスクも含まれる。3D 座標、動画の点軌跡、指・詳細な顔の注釈は含まれない。

### 点の定義と可視性

COCO の配列順をそのまま使う。以下の番号は配列の 0 始まりの index。

| index | 点 |
|---|---|
| 0 | nose |
| 1・2 | left_eye・right_eye |
| 3・4 | left_ear・right_ear |
| 5・6 | left_shoulder・right_shoulder |
| 7・8 | left_elbow・right_elbow |
| 9・10 | left_wrist・right_wrist |
| 11・12 | left_hip・right_hip |
| 13・14 | left_knee・right_knee |
| 15・16 | left_ankle・right_ankle |

`v=0` は未注釈、`v=1` は位置が注釈されているが見えない点、`v=2` は見える点。
学習の座標損失では `v=0` を除外し、`v=1` と `v=2` は座標の教師として使う。重みを変える実験ではその変更を明記する。
元注釈の `v` と、モデルが出す確信度・可視性の予測は別の値として保持する。
COCO JSON の skeleton の番号は 1 始まりなので、配列 index との混同を避ける。

### データの分割と小規模実験

| 役 | 元データ | 方針 | 状態 |
|---|---|---|---|
| train | COCO train2017 | 点注釈のある人物を学習に使う。まず少量で学習が成立することを確認する | exp01001 で作成済み |
| val(重み・設定の選択) | train2017 から画像単位で取り分ける | 同じ画像の人物が train と val に分かれないようにする | exp01001 で 500 枚の ID を記録済み |
| test(最終評価) | COCO val2017 全 5,000 枚 | 公式 keypoints 評価を使う。設定の選択には使わない | 評価未実施 |

ここでいう test は手元の最終評価の役であり、COCO 公式 test split ではない。
COCO val2017 での公開値と比べる場合も、画像・重み・検出枠・後処理などの条件を合わせる。
既存の segmentation 用 `datasets/sets/coco_val_dev.json`・`coco_val_test.json` は各 2,500 枚だが、人物キーポイントの注釈としては使わない。
共通の画像 ID を使う場合も、点注釈は元の `person_keypoints_*.json` から作り、分割の役と重複を記録する。

小規模実験の初期データは exp01001 で train 2,000 枚・5,382 人とした。入力解像度・学習時間は未計測。
画像数と切り出した人物数を併記し、他タスクの「2,000 枚」をそのまま同じ学習規模とはみなさない。

## 2D の評価仕様

### 指標

公式の `COCOeval(iouType="keypoints")` を使う。
OKS は点の位置のずれを人物の大きさと点ごとの許容幅で正規化した類似度であり、枠やマスクの IoU とは異なる。
AP は OKS の閾値 0.50〜0.95(0.05 刻み)で平均し、AP50・AP75・AP(M)・AP(L)と AR も記録する。
標準の keypoints 評価では `maxDets=20`。sigma・面積範囲・ignore の処理を自作側で変更せず、公式設定を使う。
元注釈の `area` を保持し、枠の面積で上書きしない。
[公式評価コード](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

評価対象の画像から、点注釈付き人物がいない画像を勝手に除外しない。crowd・未注釈人物に対する扱いも公式の ignore 処理に従う。
学習用の人物抽出条件と、公式評価に渡す正解注釈の条件を区別する。

### 正解の枠と検出器の枠

| 条件 | 入力 | 評価で確認すること |
|---|---|---|
| 正解枠の切り出し | 注釈の人物枠から画像を切り出す | 点推定そのものの比較。人物の検出漏れを含まない条件として明記する |
| 固定した検出器の切り出し | 同じ検出器・重み・閾値の人物枠を全方式に使う | 検出の誤りを含む精度。点推定器の比較中は検出枠を変えない |
| 画像全体から推定 | 画像から人物ごとの点集合を出す | 検出と点推定を含む精度。正解の人物数や枠を入力しない |

正解枠の結果と、人物検出を含む結果は別の表にする。
予測は元画像座標に戻し、`image_id`・`category_id`・17 点の `keypoints`・人物単位の `score` を公式形式で保存する。
人物 score の計算方法、点の confidence の扱い、NMS、flip test の有無も記録する。

## 共通の座標・対応・速度の記録

- **2D**: 元画像座標とモデル入力座標を区別し、resize・padding・切り出しの変換と逆変換を保持する。左右反転時は座標だけでなく左右の点名も入れ替える。
- **動画**: 動画 ID・フレーム index・追跡を始めたフレーム・点 ID を持つ。任意点の ID と対象 ID、関節の種類を同じ ID に混ぜない。
- **3D**: 単位、カメラ / 世界座標、root、位置合わせ、カメラと深度の出どころを記録する。
- **対応**: 元画像対の ID、点の座標、対応の正解の出どころを持つ。ホモグラフィで作った対応と、実写の 3D 幾何・意味的対応を分ける。
- **分割**: 画像対を作る前に元画像を分割する。動画は元動画単位で分け、同じ素材からの変換・切り出しが評価側に漏れないようにする。

速度は前処理・モデル・後処理と、それらを含む時間を分け、warmup 後の中央値・p90 を測る。
GPU は非同期実行の同期を取り、I/O を含むかを記載する。機器・実行環境・batch size・数値精度・解像度を併記する。
Top-down は画像あたりの人物数と人物あたりの時間、追跡は点数・フレーム数・未来フレームの利用と待ち時間も記録する。

## 公開モデルの比較基準

| タスク | 参照実装 | 比較に必要な条件 |
|---|---|---|
| 2D keypoint detection | [MMPose / RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | COCO 17 点の構成、学習データ、入力サイズ、正解枠 / 検出枠、flip test を揃える |
| Point tracking | [TAPNet / TAPIR](https://github.com/google-deepmind/tapnet) | 点の指定方法、入力サイズ、online / offline、動画長と点数 |
| 局所特徴点 | [ALIKED](https://github.com/Shiaoming/ALIKED) | 点数、画像サイズ、記述子、比較に使うマッチング |
| 特徴点マッチング | [LightGlue](https://github.com/cvg/LightGlue) | 対応する特徴点抽出器・重み、点数、画像サイズ、外れ値除去 |
| Pose tracking | [poseval](https://github.com/leonid-pishchulin/poseval) の公式評価 | 評価ツールであり推論モデルではない。対象データの版と比較するモデルは着手時に決める |
| 3D point tracking | [TAPIP3D](https://tapip3d.github.io/) | RGB / RGB-D、深度とカメラの入力条件、座標系 |

3D keypoint detection と意味的対応点の推論モデル、および各タスクの具体的な checkpoint は未選定。
公開値を自作モデルの結果として扱わず、公式値・手元での再計測・スクラッチ実装を区別する。
コード・重み・データの版と利用条件は、実際に利用するものごとに確認・記録する。

## 実装時の確認

| 確認 | 期待する結果 |
|---|---|
| 元画像 → 切り出し → 元画像の座標変換 | 数値誤差の範囲で元の点に戻る |
| 左右反転を 2 回 | 座標と点の意味が元に戻る |
| 未注釈点の座標損失 | `v=0` の座標を変えても学習損失に影響しない |
| 正解注釈を予測形式に変換して評価 | 同じ公式条件で期待する上限を確認する。ignore・maxDets による制約も調べる |
| 点を意図的にずらして評価 | OKS と精度が悪化し、変換ミスを検出できる |
| 同じ予測を公式評価とラッパーで評価 | 指標が一致する |
| 公開モデルの再計測 | 配布元と同じ条件で差を確認し、条件差を説明できる |

exp01002 で正解・座標のずれ・空予測と公式 evaluator との一致を小規模に確認済み。
切り出し・左右反転・学習損失の検証、公開モデルの再計測は未実施。

## 結果

- COCO の人物 17 点の注釈と対応画像を確認し、追加ダウンロードなしで 2D keypoint detection の学習・評価を始められることを確認した。
- COCO の幾何変換対は局所特徴点・マッチングの動作確認に使えるが、実写の視点変化や動画・3D の評価を置き換えるものではない。
- 共通の評価・座標・分割・計測の仕様を整理した。2D の分割と評価の軽量検証は exp01001・exp01002 に記録した。公開モデルの計測結果はまだない。
