# exp03001: 3D keypoint detection のデータ準備

## 目的

03xxx の学習・評価に使う、人物ごとの 3D 関節のデータを共通の形式で作る。
学習は COCO の画像と擬似 3D アノテーション、checkpoint 選択と最終評価は 3DPW の実測の 3D 正解を使う。

## 作ったデータ

| set | 役 | 元データ | 系列 | 画像 | 人 | 状態 |
|---|---|---|---:|---:|---:|---|
| `threedpw_val_every10` | checkpoint 選択 | 3DPW validation、10 フレームに 1 枚 | 11 | 788 | 997 | 作成済み |
| `threedpw_test` | 最終評価 | 3DPW test、全フレーム | 24 | 24,547 | 35,515 | 作成済み |
| `coco_kpt3d_{擬似アノテーション}_2k_v1_train` | 学習 | COCO train2017 の `coco_keypoints_2k_v1` train | — | 2,000 | 5,382 | 作成済み（2 種類） |
| `coco_kpt3d_{擬似アノテーション}_2k_v1_val` | 学習側の確認 | 同 val | — | 500 | 1,302 | 作成済み（2 種類） |

[val の manifest](split_sets/threedpw_val_every10/manifest.json) / [test の manifest](split_sets/threedpw_test/manifest.json)（件数・ファイルのハッシュ）

- 各人物の 3D 関節は SMPL の 24 点、カメラ座標（m）。2D の点は 3D をカメラ内部パラメータで投影したもの。
- COCO の集合には、人体モデルを出力する方式（HMR 2.0 など）の学習用に、SMPL のパラメータ（姿勢 24×3 の回転・体形 10）も入れている。
- 人物の bbox は、投影した 24 点を囲む最小の枠を画像内に切り詰めたもの。COCO・3DPW で同じ定義にして、学習と評価の切り出しの大きさをそろえる。どれだけ余白を足すかは学習の設定で決める。
- 3DPW の validation の `outdoors_crosscountry_00` は除外した（下の確認結果）。
- **COCO の 3D は、股関節の中点を原点にした相対的な姿勢だけを使う。** 擬似アノテーションのカメラは焦点距離が画像の長辺の約 7 倍の仮想的なもので、奥行き（中央値 約 30 m）は実物の距離ではない。評価も相対的な姿勢で測るので影響しない。
- COCO の擬似アノテーションは 2 種類とも、投影した関節が人が付けた 2D の点とよく合う（誤差は人物の高さの 3.5〜3.6%、中央値）。

| 擬似アノテーション | 2D の点との誤差 / 人物の高さ（中央値） | 同（90 パーセンタイル） |
|---|---:|---:|
| NeuralAnnot（元の版） | 0.035 | 0.111 |
| Three Recipes（改良版） | 0.036 | 0.117 |

<details>
<summary>3DPW の確認結果</summary>

- 3D 関節（世界座標）をカメラ姿勢でカメラ座標に変換し投影すると、データに付いている 2D の検出結果との誤差の中央値は系列ごとに 6〜17 px。カメラ姿勢を逆向きに使うと 659 px になり、カメラ姿勢は世界→カメラの変換と確認した。
- `outdoors_crosscountry_00`（validation）だけは、3D 関節・平行移動・カメラ姿勢が全フレームで同じ値のまま、体の姿勢だけ変わっている。骨盤がカメラの 0.37 m 後ろにあり、投影の誤差は約 18,000 px。3D 関節が壊れているので除外した。test の系列にこの問題はない。
- test の骨盤の奥行きは 1.9〜14.0 m（1〜99 パーセンタイル）、中央値 3.9 m。人物の bbox の高さは中央値 739 px。
- 画像の外にある関節は 1.6%。どこかの関節が画像外にある人は 13.6%。画像外の関節も評価に含める。
- カメラ姿勢が画像に合わせられていないフレーム（`campose_valid` が偽）は公式の評価と同じく除く。

</details>

<details>
<summary>COCO の擬似 3D アノテーション</summary>

- NeuralAnnot の COCO 用ファイル 2 種類（元の版と、同じ著者の改良版 Three Recipes）を使える。どちらも COCO train2017 の人物アノテーション ID ごとに、SMPL のパラメータとカメラ内部パラメータを持つ。点のアノテーションがある人物 149,813 人は全員含まれる。
- 3D 関節は、SMPL のパラメータを SMPL の中立の人体モデル（v1.1.0）に通して作る（NeuralAnnot の公式デモと同じ）。人体モデルの出力の先頭 24 点が SMPL の関節。
- 2D の点との比較は、肩・肘・手首・股関節・膝・足首の 12 点で、COCO で付いている点だけを使った。
- 関節を囲む枠の高さは、COCO の元の bbox の高さの 0.85 倍（中央値）。
- 人体モデルの配布ファイルは古いライブラリ（chumpy）の形式を含むので、配列だけの形式に変換して使う（`convert_smpl_model.py`）。
- どちらの擬似アノテーションを使うかの比較は、学習の実験で 1 条件だけ替えて行う。

</details>

## 再作成

リポジトリ直下から実行する。

```bash
E=keypoint_detection/03_3d_keypoint_detection/exp03001_dataset_preparation
.venv/bin/python $E/prepare_3dpw.py
.venv/bin/python $E/convert_smpl_model.py SMPL_python_v.1.1.0.zip  # SMPL の公式サイトで登録して入手
.venv/bin/python $E/prepare_coco_pseudo.py --source three_recipes
.venv/bin/python $E/prepare_coco_pseudo.py --source neuralannot
```

[03: 3D keypoint detection](../README.md)
