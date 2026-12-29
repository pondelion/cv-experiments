# exp05001: 特徴点マッチングのデータ準備

## 目的

05xxx の学習・val・test のデータを決める。04xxx と同じデータをそのまま使い、新しいダウンロードはしない。04xxx と 05xxx で同じ画像対を使うので、特徴点の方式とマッチングの方式の効果を同じ土台で比べられる。

## 作ったデータ

| 集合 | 役 | 中身 | 件数 | 04xxx との一致 |
|---|---|---|---|---|
| `coco_homography_train_20k_v1` | 学習 | COCO train2017 の画像。2 つのランダムなホモグラフィをかけて画像対と正解の対応を作る | 20,000 枚 | ファイルのハッシュが一致 |
| `coco_homography_val_500_v1` | val（checkpoint 選択） | COCO val2017 の画像に固定したホモグラフィをかけた画像対 | 500 対 | ファイルのハッシュが一致 |
| HPatches | test | 平面の実写の画像列。評価は 108 列・540 対（照明変化 52 列・視点変化 56 列） | 116 列 | 列の数・ファイルがそろっていることを再確認 |
| MegaDepth-1500 | test | 名所の写真の画像対と、カメラ内部パラメータ・相対姿勢 | 1,500 対・806 枚 | 画像・カメラの情報がすべてそろっていることを再確認 |

[split_sets/reuse_check.json](split_sets/reuse_check.json)（確認の結果）

- 学習は 04xxx と同じく、ホモグラフィで作る画像対だけで行う。LightGlue などは公式には MegaDepth の深度・姿勢でも学習するが、ここではホモグラフィの画像対だけを使う。立体物の視点変化に効くかは MegaDepth-1500 の test で測る。
- 05xxx の方式は画像対を入力にとるので、学習の画像対はその場で作る（04xxx と同じ作り方）。val・test の画像対はファイルに固定したものを毎回使う。

<details>
<summary>追加しなかったデータ</summary>

- ScanNet-1500（屋内の画像対の test、1.09 GB）は、LoFTR・LightGlue の論文が使う。屋内の場面を比べたくなったら追加する。
- データの作り方・ダウンロード元・サイズは [exp04001](../../04_local_feature_detection/exp04001_dataset_preparation/README.md) にある。

</details>

## 再作成

```bash
# リポジトリのルートで（04xxx のデータと同じか確かめる）
.venv/bin/python keypoint_detection/05_feature_matching/exp05001_dataset_preparation/check_sets.py
```
