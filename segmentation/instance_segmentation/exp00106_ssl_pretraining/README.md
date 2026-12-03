# exp00106: 自己教師ありの事前学習

## 目的

backbone をラベルのない画像で自己教師ありで事前学習し、その後の少ない正解での学習(`coco_train_cls8_2k`)を助けるかを確かめる。
backbone は ViT(timm の、全部の層が同じ解像度のもの)。動画の自己教師ありの事前学習は [exp00507](../exp00507_video_ssl_pretraining/README.md)。

## 画像

### 条件

| 番号 | 条件 | 初期の重み | 事前学習に使う画像 | 事前学習の手法 | 事前学習 |
|---|---|---|---|---|---|
| 1 | (参考)事前学習の重みのまま | ImageNet の学習済み・DINOv3 の学習済み | なし | なし | ImageNet-1K・DINOv3 の重みを、追加の学習なしで使う |
| 2 | 事前学習なし | スクラッチ | なし | なし | ランダムな初期値から、いつもの学習だけ |
| 3 | 生成画像だけで一から | スクラッチ | 生成画像 | DINOv3(自己教師あり) | DINOv3 の自己教師ありの学習を、生成画像だけで一から |
| 4 | ImageNet の学習済みから追加 | ImageNet の学習済み | 生成画像 | DINOv3(自己教師あり) | ImageNet-1K の重みから、生成画像で DINOv3 の学習を続ける |
| 5 | DINOv3 の学習済みから追加 | DINOv3 の学習済み | 生成画像 | DINOv3(自己教師あり) | DINOv3 の ViT の重みから、生成画像で DINOv3 の学習を続ける |
| 6 | ImageNet の学習済みから COCO(2k)で追加 | ImageNet の学習済み | COCO(2k) | DINOv3(自己教師あり) | ImageNet-1K の重みから、COCO の画像で DINOv3 の学習を続ける。生成画像の代わりに、下流と同じ領域の実画像を使ったときとの比較 |
| 7 | DINOv3 の学習済みから COCO(2k)で追加 | DINOv3 の学習済み | COCO(2k) | DINOv3(自己教師あり) | DINOv3 の ViT の重みから、COCO の画像で DINOv3 の学習を続ける(同上) |
| 8 | DINOv3 の学習済みから COCO(全部)で追加 | DINOv3 の学習済み | COCO(全部) | DINOv3(自己教師あり) | DINOv3 の ViT の重みから、COCO の train2017 の全部の画像(約 11.8 万枚。正解は使わない)で DINOv3 の学習を続ける。正解があるのは一部(下流の 2k 枚)だけで、大半の画像には正解がない、という実際によくある状況を想定した条件 |
| 9 | DINOv3 の学習済みから生成画像でセグメンテーションを事前学習 | DINOv3 の学習済み | 生成画像 | セグメンテーション(自己教師ありではない) | DINOv3 の ViT の重みから、生成画像とその正解のマスク(exp002xx の生成の手順で作ったもの)で、下流と同じ画像セグメンテーションモデルを学習し、その重みから COCO で下流の学習をする。画像は条件 3〜5 と同じ `voc20_v1` の 23,000 枚(VOC の 20 クラス、物体 61,992 個。`make_synthetic_set.py`)。構成は下流と同じ GTR 系(入力 512)で、時間を自己教師ありの条件 1 つ分(約 5.7 時間)に合わせて 17 エポック。最良の重みは毎エポックの voc_val(500 枚)の mask AP で選ぶ。下流には backbone の重みだけを渡す(ほかの条件とそろえる)。backbone の事前学習が目的なので、クラスは生成画像の正解のままの 20 クラスにした(8 クラスで比べる exp00202 の合成データの学習とは別の、この exp 専用の学習) |

COCO(2k)は、下流のセグメンテーションの学習に使う `coco_train_cls8_2k` の 2,000 枚だけに絞る(正解は使わない)。下流の学習で見る
画像と同じ画像だけを使い、COCO のほかの画像を足して有利にならないようにするため。COCO(全部)は train2017 の全部の画像で、評価に使う
val の画像は含まない。

- 使う ViT(timm。どれも ViT-B/16、Eva 系の作りで RoPE・LayerScale あり・qkv の bias なし):

  | 初期の重み | timm のモデル | 学習の重み | 先頭のトークン | 位置の埋め込み |
  |---|---|---|---|---|
  | スクラッチ | `vit_base_patch16_dinov3`(pretrained=False) | なし | CLS + register 4 | DINOv3 の RoPE |
  | ImageNet の学習済み | `vit_base_patch16_rope_reg1_gap_256.sbb_in1k` | ImageNet-1K | register 1(平均で集約) | RoPE(timm の連結式) |
  | DINOv3 の学習済み | `vit_base_patch16_dinov3.lvd1689m` | DINOv3(LVD-1689M) | CLS + register 4 | DINOv3 の RoPE |

  DINOv3 の ViT-B と同じ作りで ImageNet-1K で学習した重みは、timm にない(timm 1.0.31 の学習済みの一覧で確認)。ImageNet の学習済みは、
  作りが一番近いもの(違いは register の数と RoPE の式。パラメータは 86.4M と 85.6M)。スクラッチは、事前学習の手法(DINOv3)と DINOv3 の
  学習済みに合わせて DINOv3 の作りにする。そのため ImageNet の学習済みとの比べには、作りの違いも少し入る。どちらの作りも、GTR 系の
  ViT の adapter(`lib_common/backbones/vit_adapter.py`。3 段の特徴にする)に通ることを確かめた
- 事前学習に使う画像: exp002xx の生成画像(`datasets/synthetic/`)。「COCO(2k)で追加」の 2 つの条件は `coco_train_cls8_2k` の 2,000 枚を、「COCO(全部)で追加」は train2017 の全部の画像を、正解なしで使う。
  どの条件も、評価に使う COCO の val の画像は使わない(リークを防ぐ)
- 生成画像は `voc20_v1` の 23,000 枚: 10,000 場面の貼り付けの版とインペイントの版(各 10,000 枚)と、物体の切り抜き 3,000 枚。
  学習の長さは step の数で決めているので、枚数は学習の時間に影響しない
- 事前学習の後の画像セグメンテーションモデル: GTR 系の、後段を大きくする前の基準の大きさの構成にそろえる(後段を大きくした構成は
  学習に時間がかかりすぎるため)。exp00105 の `gtr_vitb_dinov3_cls8_2k_ep100` と同じ構成で、backbone だけを上の 3 つの初期の重み
  (と事前学習した重み)に替える:

  | 項目 | 値 |
  |---|---|
  | モデル | GTR 系(`arch gtr_seg`)。ViT は adapter で 3 段の特徴にする |
  | 後段 | 基準の大きさ: encoder は hybrid、自己注意は sdpa、次元 256・decoder 4 層(GTRSeg の既定) |
  | 入力 | 512 |
  | マスクの損失 | points |
  | 学習 | `coco_train_cls8_2k`、100 エポック、lr 5e-4、backbone × 0.03、batch 16(exp00105 と同じ) |
  | 評価 | exp00105 と同じ |

### 手法

DINOv3 の公式の自己教師ありの学習(facebookresearch/dinov3、`vitl_im1k_lin834.yaml` の設定)を、`lib_common/ssl/dinov3/` に自作した
もので行う(公式の機能をそろえ、重複する処理をまとめた)。

| 部品 | 中身 |
|---|---|
| データ拡張 | global crop 2 枚 + local crop 8 枚(大きさは下の段階ごと)、color jitter・blur・solarize |
| 損失 | DINO(画像全体の特徴([CLS] の出力)を、crop どうしで合わせる)、iBOT(隠したパッチの特徴を当てる)、KoLeo(特徴を散らす)、Gram anchoring(パッチどうしの似かたの表を、前の時点の先生に合わせる。任意) |
| 先生 | 学生の EMA。先生の出力は Sinkhorn-Knopp で、prototype に均等に割り当てた確率にする |
| 学習率などの変化 | 公式の 3 段階の設定(warmup の後は一定。段階 3 は lr を cosine で上げる)。層ごとの学習率の減衰 |

公式から入れていないもの: 複数の GPU の分散・FSDP、複数の学生を同時に蒸留する機能。

学習は公式の 3 段階(`dinov3_vit7b16_{pretrain,gram_anchor,high_res_adapt}.yaml`)に従う。下流の入力(512)より小さい解像度だけで
学習しないよう、最後に大きい解像度に慣らす。各段階の値は公式のまま。段階 3 は公式と同じ step の数にした。全体の step の数が公式より
はるかに少ないので、3 段階を同じ比で縮めると段階 3 が 2,000 step 足らず(見る画像は生成画像の 0.16 周)になり、大きい解像度に慣れる
前に終わるため。時間は段階 1・2 を縮めて作った(1 エポックを公式の 1,000 step から 45 step に。エポックで書かれた値は同じ比で縮む)。
1 条件は約 6.3 時間。

| 段階 | 公式のエポック | 1 エポックの step | step | 切り抜き(大 / 小) | batch | 中身 |
|---|---|---|---|---|---|---|
| 1 事前学習 | 1,000 | 45 | 45,000 | 256 / 112 | 16 | DINO・iBOT・KoLeo |
| 2 Gram anchoring | 200(続きの 1,000〜1,200) | 45 | 9,000 | 256 / 112(Gram の先生は 512) | 16 | 段階 1 の状態をそのまま続け、段階 1 の最後の先生を Gram の先生にする |
| 3 大きい解像度に慣らす | 30 | 1,000(公式と同じ) | 30,000 | 512・768 / 112〜336 の 5 組(Gram の先生は 768・1,152) | 2 | 段階 2 の先生から始める |

公式から変えたところ(公式の設定は 7B のモデル用で、ViT-B 用の設定はないため):

- モデルの大きさで決まる値(head の大きさ・drop path・層ごとの lr の減衰・勾配のクリップ・lr)は ViT-L の設定(`vitl_im1k_lin834.yaml`)の値にした。
  段階 2・3 の lr は、公式の段階 1 との比(3/5・1/4)で決めた
- 段階 3 の batch は 2(公式は段階 1 の半分の 8)。768 画素の切り抜きでは、batch 4 以上だと GPU のメモリ(15 GB)に収まらなかったため

### 事前学習の効果の可視化(事前学習の後に行う)

下流の学習の精度とは別に、自己教師ありの学習で backbone の特徴そのものがどう変わったかを、論文でよく使う可視化で見る。
同じサンプルの画像に対して、条件(初期の重み・事前学習の画像)ごとの結果を横に並べ、README にまとめる。

| 可視化 | 中身 | 何がわかるか |
|---|---|---|
| パッチの特徴の主成分(PCA)の色 | 最後の層のパッチの特徴を主成分分析し、上位 3 成分を RGB にして画像に重ねる(DINOv2・DINOv3 の論文の図) | 同じ物体・同じ部分のパッチが同じ色にまとまるか(物体ごと・部分ごとの意味のまとまり) |
| CLS のトークンの注意のヒートマップ | 最後の層の、CLS のトークンからパッチへの注意の重みを、注意の頭ごとに画像に重ねる(DINO の論文の図) | 画像の中の物体に注意が集まるか(物体を見つける力) |
| 選んだパッチとの類似度のヒートマップ | 物体の上の 1 つのパッチの特徴と、ほかの全部のパッチの特徴の cos の類似度を画像に重ねる | 同じ物体の別の部分、同じクラスの別の物体のパッチが近くなるか |

- サンプルの画像: 生成画像・COCO の val の画像から、8 クラスがそろうように数枚を決めて固定する(全部の条件で同じ画像)。可視化は
  学習・重みの選択に使わないので、COCO の val の画像を使ってもリークにならない
- 並べる条件: 上の条件の表の全部の行(事前学習なし(ランダムな初期値)、生成画像だけで一から、ImageNet の学習済みから追加、
  DINOv3 の学習済みから追加、ImageNet の学習済みから COCO(2k)で追加、DINOv3 の学習済みから COCO(2k)で追加、DINOv3 の学習済みから COCO(全部)で追加、(参考)事前学習の重みのまま(ImageNet・DINOv3))。自己教師ありの
  学習をした条件は、その学習の後の重みで描く
- 置き場所: `results/ssl_vis/`(条件ごとの JPEG と、並べた図)。ImageNet の学習済みの作りは CLS のトークンを持たない(register 1 を
  平均で集約)ので、注意のヒートマップは register のトークンからの注意で描く

### 可視化の結果: 条件 1〜9

列は左から、元の画像(赤い枠は類似度の起点にした物体)、条件 1 の DINOv3 の学習済み(`DINOv3 (LVD-1689M)`)、条件 1 の ImageNet の
学習済み(`Supervised (ImageNet-1K)`)、条件 2 のスクラッチ(`Scratch (no data)`。ランダムな初期値)、条件 3 の生成画像だけで一から
(`DINOv3 (Synthetic)`)、条件 4 の ImageNet の学習済みから追加(`Supervised (ImageNet-1K) -> DINOv3 (Synthetic)`)、条件 5 の
DINOv3 の学習済みから追加(`DINOv3 (LVD-1689M -> Synthetic)`)、条件 6 の ImageNet の学習済みから COCO(2k)で追加
(`Supervised (ImageNet-1K) -> DINOv3 (COCO 2k)`)、条件 7 の DINOv3 の学習済みから COCO(2k)で追加(`DINOv3 (LVD-1689M -> COCO 2k)`)、
条件 8 の DINOv3 の学習済みから COCO(全部)で追加(`DINOv3 (LVD-1689M -> COCO all)`)、条件 9 の DINOv3 の学習済みから生成画像で
セグメンテーションを事前学習(`DINOv3 (LVD-1689M) -> Seg (Synthetic)`。付録の 2 エポックの重みの backbone)。列の名前は「学習の手法 (学習に使ったデータ)」で、
追加で学習した条件は、学習した順に ` -> ` でつなぐ。条件 3〜8 は 3 段階の自己教師ありの学習の後(段階 3 の最後)の先生の重み。行は test の役のセット(`coco_val_test_cls8`)から選んだ 7 枚(person・bicycle・car・cat・dog・chair・tv。bottle は、
物体が画像の 15〜50% を占める画像がなかった)。作り方は `visualize_features.py`、選んだ画像は `results/ssl_vis/samples.json`。

パッチの特徴の主成分の色:

![](results/ssl_vis/pca.jpg)

先頭のトークンからパッチへの注意:

![](results/ssl_vis/attn.jpg)

赤い枠の中心のパッチ(黒い縁のマゼンタの丸と十字の点)との類似度:

![](results/ssl_vis/sim.jpg)

## 動画

動画の自己教師ありの事前学習は [exp00507](../exp00507_video_ssl_pretraining/README.md) に移した。

## 付録

<details>
<summary>条件 9 の事前学習(生成画像でのセグメンテーション)の精度と推移</summary>

`segpre_synth_dinov3_vitb_gtr_ep17`: 生成画像 23,000 枚(VOC の 20 クラス)で、DINOv3 の ViT-B/16 から GTR 系を学習。毎エポック
voc_val(実画像、先頭 500 枚、20 クラス)で評価。17 エポックの予定だったが、2 エポックで最良になり、その後 4 回続けて最良を
下回って下がり気味だったので 6 エポックで止めた(early stop)。下流には 2 エポックの重みの backbone だけを渡す
(`runs/segpre_synth_dinov3_vitb_gtr_ep17/backbone.pt`)。

| エポック | mask AP | AP50 | AP75 | APs | APm | APl | box AP |
|---|---|---|---|---|---|---|---|
| 1 | 28.9 | 47.9 | 30.0 | 5.1 | 19.6 | 42.7 | 33.7 |
| **2(最良)** | **30.4** | **48.7** | **31.9** | 7.8 | 20.0 | **45.0** | **37.7** |
| 3 | 27.9 | 44.3 | 28.9 | 8.4 | 20.1 | 39.9 | 36.1 |
| 4 | 28.3 | 45.2 | 30.0 | 7.3 | 19.8 | 40.6 | 37.1 |
| 5 | 28.0 | 45.0 | 29.9 | 8.4 | 20.9 | 39.8 | 36.3 |
| 6 | 27.0 | 43.0 | 28.4 | 8.3 | 19.5 | 38.6 | 36.0 |

<img src="results/curves/segpre_synth_voc_val.png" width="100%">

最良の 2 エポックの重みで、voc_val の全部(1,449 枚)を測り直した値(`results/segpre_synth_dinov3_vitb_gtr_ep17.json`):
mask AP 28.5(AP50 48.0・AP75 29.5、APs 3.9・APm 20.0・APl 40.4)、box AP 37.2、PQ 45.2。クラスごとの mask AP は cat 64.4・bus 51.4・
dog 49.8 などが高く、dining table 1.5・bicycle 2.3・chair 5.5 が低い。

予測の見本(最良の重み、voc_val の見本の画像、確信度 0.65 以上。左から元の画像・正解・予測。exp00101 と同じ形)。6 枚全部は
`results/samples/segpre_synth_dinov3_vitb_gtr_ep17/voc_val/`、学習中の各エポックの見本は同じ場所の `epoch{001〜006}/`:

<img src="results/samples/segpre_synth_dinov3_vitb_gtr_ep17/voc_val/83.jpg" width="100%">
<img src="results/samples/segpre_synth_dinov3_vitb_gtr_ep17/voc_val/531.jpg" width="100%">
<img src="results/samples/segpre_synth_dinov3_vitb_gtr_ep17/voc_val/789.jpg" width="100%">

- 生成画像だけの学習でも、実画像の voc_val で mask AP 30.4 まで出た
- 2 エポックの後は、大きい物体(APl)が 45.0 → 38.6 と下がり、小さい物体(APs)は 7.8〜8.4 でほぼ変わらない(生成画像への
  過学習と考えられるが、確かめてはいない)

</details>
