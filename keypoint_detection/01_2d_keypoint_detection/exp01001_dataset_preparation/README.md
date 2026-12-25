# exp01001: 2D keypoint detection のデータ準備

## 目的

対象に依存しない 2D keypoint detection の手法を評価する最初のデータとして、既存 COCO の人体 17 点を準備する。
タスクは人体専用ではなく、ここで作る分割・点順・可視性は COCO というデータの仕様とする。
既存画像とアノテーションを流用し、画像 ID・元アノテーションのハッシュ・分割の役を記録する。

## 元データ

| 分割 | 全画像 | キーポイント付き画像 | キーポイント付き人物 | 配置 |
|---|---:|---:|---:|---|
| train2017 | 118,287 | 56,599 | 149,813 | `datasets/coco/train2017/` |
| val2017 | 5,000 | 2,346 | 6,352 | `datasets/coco/val2017/` |

元アノテーションは `datasets/coco/annotations/person_keypoints_{train2017,val2017}.json`。
キーポイント付き人物は `num_keypoints > 0` かつ `iscrowd == 0` で数える。
対象は `person` 1 クラス。点順・可視性・既存データの確認結果は [exp00001](../../00_common/exp00001_data_and_eval/README.md#手元の-coco-の確認) を参照。

## 共通 split set

01xxx の初期比較には `coco_keypoints_2k_v1` を使用する。

| split | 画像 | 全人物アノテーション | キーポイント付き人物 | 元の集合・役 |
|---|---:|---:|---:|---|
| train | 2,000 | 8,307 | 5,382 | COCO train2017。学習 |
| val | 500 | 2,046 | 1,302 | COCO train2017。設定・checkpoint 選択 |
| test | 5,000 | 11,004 | 6,352 | COCO val2017 全画像。最終評価 |

[manifest](split_sets/coco_keypoints_2k_v1/manifest.json)、[train ID](split_sets/coco_keypoints_2k_v1/train_image_ids.json)・[val ID](split_sets/coco_keypoints_2k_v1/val_image_ids.json)・[test ID](split_sets/coco_keypoints_2k_v1/test_image_ids.json) を版管理する。

### 選択と保存

- train2017 から、キーポイント付き人物を 1 人以上含む画像を抽出する。
- 各 image ID の `sha256(keypoints:42:{image_id})` を昇順に並べ、先頭 500 枚を val、次の 2,000 枚を train にする。予測・精度による選別はしない。
- test は val2017 全 5,000 枚を保持する。人物の点アノテーションがある 2,346 枚だけに限定しない。
- 選んだ画像の人物アノテーションは crowd・`num_keypoints=0` を含めて保持する。学習で使う人物の抽出と、評価の ignore 処理は別に扱う。
- `area`・`bbox`・`keypoints`・`num_keypoints`・`iscrowd` と category の点順を保持する。
- 画像 ID の split 間交差は 0。ファイルの存在を確認したが、画像の全件デコードは行っていない。

生成する COCO 形式 JSON は `datasets/sets/keypoint_detection/coco_keypoints_2k_v1_{train,val,test}.json`。
`file_name` は `datasets/` からの相対パス(`coco/train2017/...jpg` など)で、画像をコピーしない。
manifest に元 JSON・生成 JSON・ID ファイルの SHA-256 と件数を保存する。

### 初期規模とデータ量比較

学習 2,000 画像は、既存タスクと同様に少量の実データで構成比較を始めるための初期規模とする。
1 画像に複数人物がいるため、top-down の学習例は 5,382 人分になる。1 epoch の更新数・学習時間を画像数だけで見積もらない。
この規模で十分な精度が出ることや、1 回の学習にかかる時間は未確認。
以降のデータ量比較では val/test を変えず、同じ hash 順で train を拡張した別 set を作る。

## 公開モデルとの比較と重複

COCO train2017 全体で学習済みの公開 pose checkpoint は、この set の train だけでなく val も見ている。
その val 精度を、自作モデルの未学習画像に対する汎化精度と同列に扱わない。
公開モデルの参照評価は、学習履歴を確認したうえで COCO val2017(test の役)で行い、2k 学習の自作方式と学習量・既存学習を区別する。
ImageNet・MAE などの backbone 事前学習と、完成 pose モデルの COCO 教師あり学習も分けて記録する。

既存の captioning 用 Karpathy split、segmentation 用 8 クラス set は流用しない。
外部の人物検出器を使う場合は、その学習データと評価画像の重複も記録する。

## 再作成

リポジトリ直下から実行する。標準ライブラリのみを使い、ダウンロード・GPU・画像デコードは行わない。

```bash
.venv/bin/python keypoint_detection/01_2d_keypoint_detection/exp01001_dataset_preparation/prepare_dataset.py
```

同じ内容の既存ファイルは変更しない。異なる内容の既存出力は上書きせずエラーにする。
データ定義の変更時は別 version にし、元の比較集合を上書きしない。

## 結果

共通分割と JSON を作成済み。画像 ID の交差・選択画像のファイル欠損は 0。
モデルの学習・推論、画像の全件デコード、データ拡張・loader の実装は未実施。
