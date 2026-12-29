# exp04001: 局所特徴点の評価データと学習用の画像対の準備

## 目的

04xxx の学習・val・test のデータを用意する。学習は COCO の画像だけでアノテーションを使わずに行い、test は実写の公開ベンチマーク 2 つで行う。

## 作ったデータ

| 集合 | 役 | 中身 | 件数 | 状態 |
|---|---|---|---|---|
| `coco_homography_train_2k_v1` | 学習（方式の比較で使う） | 下の 20,000 枚からランダムに選んだ画像（seed 3） | 2,000 枚 | 作成済み |
| `coco_homography_train_20k_v1` | 学習（データを増やすときの元） | COCO train2017 からランダムに選んだ画像（seed 0） | 20,000 枚 | 作成済み |
| `coco_homography_val_500_v1` | val | COCO val2017 の画像 500 枚それぞれに、固定した 2 つのホモグラフィで作る 640×480 の画像 2 枚 | 500 対 | 作成済み |
| HPatches（画像列の版） | test | 116 列（照明変化 57・視点変化 59）。評価では大きな画像の 8 列を除く 108 列・540 対 | 116 列 | ダウンロード・確認済み |
| MegaDepth-1500 | test | LoFTR の test の 1,500 対（シーン 0015・0022）。画像・カメラ内部パラメータ・姿勢 | 1,500 対 | ダウンロード・確認済み |

[split_sets/](split_sets/)（集合ごとの件数・ファイルのハッシュ。split 定義ファイルは `datasets/sets/local_features/`）

- 方式の比較の学習は 2,000 枚で行う。最も遅い方式（P5 RDD の 1 段目、1 サンプル 0.85 秒）でも 100 エポックが約 47 時間で収まり、全方式を収束まで学習できる量にした。20,000 枚では遅い方式が収束前に打ち切りになり、収束の速さの違いが比較に混ざる。
- 20,000 枚は XFeat が COCO から使う規模。データを増やす効果を見る実験で使う。
- val の画像対のホモグラフィは、glue-factory で LightGlue をホモグラフィで事前学習するときの設定（ずらしの大きさ 0.7、回転 ±45 度の範囲）で作り、ファイルに保存して毎回同じ対を使う。val の画像には明るさなどの変化はかけない。
- COCO val2017 は他の系列では test に使うが、04xxx の test は HPatches と MegaDepth-1500 なので、ここでは val に使う。

<details>
<summary>ダウンロード元とサイズ</summary>

- HPatches: Hugging Face の `vbalnt/hpatches`（1.28 GB）。公式のサーバーは応答がなかった。glue-factory もこの配布元から取得している。
- MegaDepth-1500: ETH の配布サーバー（cvg-data.inf.ethz.ch、1.43 GB）。glue-factory と同じ配布元。
- HPatches の各列は画像 6 枚と、1 枚目から 2〜6 枚目へのホモグラフィ 5 個からなる。全 116 列でそろっていることを確認した。
- MegaDepth-1500 は 806 枚の画像を使う。1,500 対のすべての画像とカメラの情報がそろっていることを確認した。画像の長い辺は 1,600 px 以下で、806 枚のうち 597 枚は 1,600 px より短い。評価では長い辺を 1,600 px にそろえる（拡大を含む）。

</details>

## 再作成

```bash
# リポジトリのルートで
.venv/bin/python keypoint_detection/04_local_feature_detection/exp04001_dataset_preparation/prepare_benchmarks.py
.venv/bin/python keypoint_detection/04_local_feature_detection/exp04001_dataset_preparation/prepare_coco_homography.py
```
