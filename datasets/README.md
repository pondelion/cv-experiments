# datasets

CV の実験で使うデータセットの置き場。データは git の対象外(`.gitignore`)で、この README だけを git で管理する。

| ディレクトリ | データセット | 中身 | 置き方 |
|---|---|---|---|
| `coco/` | COCO 2017 | `train2017/`(118,287 枚)・`val2017/`(5,000 枚)・`annotations/`(instances・person_keypoints・captions) | 公式の zip を展開 |
| `coco_caption_karpathy/` | COCO Captions・Karpathy split | train 113,287 枚、val / test 各 5,000 枚。split 別 caption JSON と著者公開の画像 ID 一覧 | `coco/` の画像を相対パスで参照。[配置・出典](coco_caption_karpathy/README.md) |
| `voc/VOCdevkit/VOC2012/` | Pascal VOC 2012 trainval | 画像 17,125 枚。インスタンスのマスク(`SegmentationObject`)は train 1,464 枚・val 1,449 枚 | 配布の tar を展開(ミラー pjreddie.com から取得し、MD5 が公式の値と一致することを確認) |
| `sets/` | 上のデータを、実験のクラス(VOC の 20 クラス)にそろえた COCO 形式の JSON | 評価のセット・実データの学習のセット | `lib_common/datasets.py` で作る |
| `vipseg/VIPSeg/` | VIPSeg(動画のパノプティックセグメンテーション) | `imgs/{動画}/`(フレーム)・`panomasks/{動画}/`(16 ビットの PNG。物体は「クラス × 100 + 物体の番号」、クラスの値は 1 始まりで 0 は VOID)・`train.txt`(2,806 本)・`val.txt`(343 本)・`test.txt`(387 本、正解なし)・`VIPSeg_720P/panoVIPSeg_categories.json`(124 クラス、id は 0 始まり) | 公式の Google Drive の `VIPSeg.tar` を展開 |
| `lvvis/` | LV-VIS(オープンボキャブラリーの動画インスタンスセグメンテーション) | `train/JPEGImages/`(3,076 本)・`val/JPEGImages/`(837 本)・`train_instances.json`・`val_instances.json`・`val_instances_oracle.json`(YouTube-VIS 2019 と同じ形式) | 公式の Google Drive の zip を展開 |
| `kinetics400/` | Kinetics-400 の train の一部(動画の自己教師ありの学習用。ラベルは使わない) | `train/{YouTube の ID}_{開始秒}_{終了秒}.mp4`(36,991 本・54GB。約 10 秒のクリップ)・`train.csv`(公式のアノテーション)・`k400_train_path.txt`(公式の 242 個の分割の URL)・`selected_parts.txt`(使った 37 個) | CVDF の配布元の分割から seed 0 で 37 個を選んで展開。VIPSeg と YouTube の ID が重なるクリップ(この 37 個の中では 2 本)と、大きさ 0 の壊れたファイル 7 本を消した。400 クラスが全部入り、1 クラスあたり最小 23・中央値 89.5・最大 171 本 |
| `lvis/` | LVIS v1(1,203 クラスのインスタンスセグメンテーション。画像は `coco/` を使う) | `lvis_v1_train.json`(100,170 枚)・`lvis_v1_val.json`(19,809 枚) | 公式(dl.fbaipublicfiles.com/LVIS)のアノテーションの zip を展開 |
| `refcoco/` | RefCOCO・RefCOCO+・RefCOCOg(UMD)(文で指した物体。画像は `coco/train2017/`、マスクは `grefcoco/instances.json`) | `refcoco/`・`refcocoplus/`・`refcocog/` に split ごとの parquet(test = testA) | 元の配布元(UNC)に接続できないため、Hugging Face の jxu124/refcoco・refcocoplus・refcocog から取得。split ごとの数は公式の値と一致 |
| `grefcoco/` | gRefCOCO(文が指す物体が 0 個・複数のこともある) | `grefs(unc).json`・`instances.json`(COCO 2014 の物体のアノテーション。RefCOCO 系のマスクにも使う) | Hugging Face の FudanCVL/gRefCOCO から取得 |
| `seginw/` | SegInW(分野の違う 25 種のインスタンスセグメンテーションの評価) | `seginw/{データ}/valid/`(画像と 2 種類のアノテーション `_annotations.coco.json`・`_annotations_min1cat.coco.json`。どちらを使うかは評価を作るときに公式のコードで確かめる) | Hugging Face の sam-hq-team/SegInW の zip を展開 |
| `reasonseg/` | ReasonSeg(推論が要る文で指した物体) | `ReasonSeg/{train,val,test}/`(239 / 200 / 779 組。画像と JSON)・`explanatory/` | Hugging Face の LXT/LISA の zip を展開 |
| `3dpw/` | 3DPW(屋外の動画と、モーションキャプチャ由来の人物の 3D 正解) | `sequenceFiles/{train,validation,test}/*.pkl`(24 / 12 / 24 系列。SMPL のパラメータ・関節 24 点の 3D 座標・カメラ姿勢と内部パラメータ)・`imageFiles/{系列}/`(フレーム画像) | 公式の zip を展開 |
| `coco_3d_pseudo/` | COCO train2017 の人物の擬似 3D アノテーション(画像は `coco/` を使う) | `neuralannot_MSCOCO_train_SMPL.json`(NeuralAnnot)・`three_recipes_MSCOCO_train_SMPL.json`(同じ著者の改良版)。人物アノテーション ID ごとの SMPL のパラメータとカメラ内部パラメータ。262,461 人 | 著者の GitHub にある Google Drive のファイル |
| `body_models/smpl/` | SMPL の人体モデル(中立、v1.1.0) | `SMPL_NEUTRAL.pkl`(配布ファイルの古い形式を配列だけに変換したもの) | 公式サイトで登録して入手した zip を `keypoint_detection/03_3d_keypoint_detection/exp03001_dataset_preparation/convert_smpl_model.py` で変換 |

## 出典・利用条件

- COCO: https://cocodataset.org/ 。ラベルは CC BY 4.0、画像は Flickr の各画像の利用条件に従う
- Pascal VOC 2012: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/ 。画像は Flickr の各画像の利用条件に従う
- VIPSeg: https://github.com/VIPSeg-Dataset/VIPSeg-Dataset 。非商用の研究に限る
- LV-VIS: https://github.com/haochenheheda/LVVIS 。CC BY-NC-SA 4.0(非商用の研究に限る)
- 3DPW: https://virtualhumans.mpi-inf.mpg.de/3DPW/ 。非商用の研究に限る。再配布は不可
- NeuralAnnot: https://github.com/mks0601/NeuralAnnot_RELEASE 。ページに利用条件の記載はない。3D の関節座標を作るには SMPL の人体モデル(https://smpl.is.tue.mpg.de/ 、登録が必要・非商用)が要る
