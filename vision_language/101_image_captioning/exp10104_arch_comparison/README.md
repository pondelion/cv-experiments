# exp10104: Image captioning のアーキテクチャ比較

## 目的

画像全体から英語の短い説明文を生成するモデルを実装・学習し、同じ COCO Captions・Karpathy split と評価コードで精度を比較する。[exp10103](../exp10103_methods_survey/README.md) で選定した自作 caption decoder と、小型の事前学習済み LM に自作 projector を接続する方式を中心に、接続方法・言語事前学習・自己修正・retrieval・query 圧縮・対照学習・視覚 token 圧縮・拡散生成による違いを調べる。

**同じ exp 内で、①スクラッチ独自実装＋スクラッチ学習、②既存学習済みモデルの zero-shot 評価、③既存学習済みモデルの fine-tuning の 3 区分を比較する。** 実施順序も①→②→③とし、自作方式を先に進める。

## 比較する 3 区分

| 区分 | モデルの作り方・初期値 | 本実験で行う学習 | 比較の目的 |
|---|---|---|---|
| ① スクラッチ独自実装＋スクラッチ学習 | caption decoder・接続部・学習処理を自作。新設部分はランダム初期化。backbone・既存 LM の利用範囲は方式ごとに明記 | COCO Karpathy train で captioning を学習 | 自作アーキテクチャ間の精度差と学習特性を比較 |
| ② 既存学習済みモデル＋zero-shot | 公開 VLM の checkpoint・標準実装を使用 | 追加学習なし。prompt に正解 caption の例を入れない | 公開 checkpoint をそのまま使った場合の参照値を得る |
| ③ 既存学習済みモデル＋fine-tuning | ②と同一 revision の checkpoint から開始 | COCO Karpathy train で追加学習。全体更新・部分更新・LoRA などの更新範囲を記録 | 同じ初期モデルに対する、追加学習前後の精度差を比較 |

①の「スクラッチ学習」は自作 captioning 部分の学習を指す。既定方針どおり timm・Transformers の標準モデルと学習済み重みは利用可能であり、全重みのランダム初期化とは区別する。A・H・I は自作 decoder をランダム初期化し、B・C・E は学習済み OPT、D0・D は CLIP・GPT-2 を利用するため、結果にはそれぞれの初期値を明示する。

②の zero-shot は**本実験での追加学習・正解 caption の例示なし**という運用条件であり、評価データが過去の学習に含まれないことを保証しない。配布元による既存 fine-tuning と、本実験の③による追加 fine-tuning は別々に記録する。

## 比較対象と実施順序

候補 ID は exp10103 と共通。自作方式の比較を先に進め、その後に公開 VLM の zero-shot と fine-tuning を実施する。

論文に基づく自作方式を比較の主対象とする。標準ライブラリの backbone・LM を利用し、論文の新規部分を自作できる方式は、巨大モデル全体の事前学習を再現できないことだけを理由に除外しない。必要に応じてモデルを小型化し、学習データ・構成・損失・学習段階の変更を明記した派生実装として比較する。公開コードがない場合も論文から実装し、設定の不明点と独自に決めた値を記録する。

| 順序 | 区分・ID | 方式・モデル | 実装・学習する部分 | 比較する内容 |
|---|---|---|---|---|
| 1 | ①・A | ViT + 自作 Transformer decoder | decoder・画像 cross-attention・学習・生成を自作 | 特定論文の再現ではない共通基準。COCO固定単語語彙と、CLIP凍結＋CLIP BPE全語彙を別条件で比較 |
| 2 | ①・B | MM-SeR の軽量 captioner を参考にした小型 LM + projector | MLP projector・visual prefix・loss mask を自作し、標準 OPT-125M と接続 | A に対する接続構造と言語事前学習を含む差 |
| 3 | ①・C | MM-SeR 系 multimodal self-refinement | B に SeR-Connector・複数層の画像特徴・修正学習を追加 | B に対する画像を再参照する修正の効果 |
| 4 | ①・D0 | SmallCap 系 retrieval-augmented captioner | train-only retrieval・prompt 構築・縮小 cross-attention を自作。CLIP・GPT-2 は標準モデルを利用 | 検索なし条件との比較、D の共通基準 |
| 5 | ①・D | ViPCap 系 visual prompt | D0 に分布パラメータを予測する MLP・Gaussian sampling・patch との照合・fusion を自作して追加 | 同じ検索結果・encoder・LM に対する ViP module の効果 |
| 6 | ①・E | BLIP-2 を参考にした小型 query-based connector | learnable query・self/cross-attention・LM への projection を自作 | B の全 patch prefix に対する query による画像 token 圧縮・接続の差 |
| 7 | ①・F | CoCa を参考にした captioning + contrastive learning | text-only / multimodal decoder・画像/text pooling・対照損失を自作 | 同一構造の caption loss のみと、caption + contrastive loss の比較 |
| 8 | ①・G | RFI 系 visual token refinement | A の画像 encoder 内に token Reduction・Fusion・Insertion を自作して追加 | A に対する視覚 token 圧縮の精度・速度の差。独立 captioner ではなく追加モジュール比較 |
| 9 | ①・H | DiffCapを参考にした連続拡散captioner | token embedding・画像条件付きdenoiser・timestep条件・拡散loss・samplingを自作 | Aと同じ画像encoderを用い、自己回帰生成と連続拡散生成の精度・生成step数を比較 |
| 10 | ①・I | LaViDaを参考にした小型masked diffusion captioner | 双方向text attention・画像条件・mask schedule・masked-token loss・反復unmaskingを自作 | Hに対する連続／離散拡散の差と、Aに対する自己回帰／非自己回帰の差 |
| 11 | ②・R1 | Florence-2-base-ft | 公開 checkpoint で推論し、入力・出力変換と共通評価への接続を実装 | 追加学習なしの参照値。既存学習と重複判定を注記 |
| 12 | ②・R2 | Qwen3.5-2B | 公開 checkpoint・processor で短文 caption を生成 | 汎用 VLM の追加学習なしの参照値 |
| 13 | ③・R1-FT | Florence-2-base-ft + fine-tuning | R1 と同一 checkpoint から Karpathy train で追加学習 | R1 の追加学習前後の差 |
| 14 | ③・R2-FT | Qwen3.5-2B + fine-tuning | R2 と同一 checkpoint から Karpathy train で追加学習 | R2 の追加学習前後の差 |

SmolVLM-500M-Instruct は R2 の代替候補とする。各方式の詳細は以下に示す。

### 論文に基づく自作範囲と変更条件

| ID | 参考論文・一次資料 | 自作する中心部分 | 利用する既存部分 | 原論文からの変更・比較条件 |
|---|---|---|---|---|
| B・C | [MM-SeR（CVPR 2026）](https://june-page.github.io/mmser/)・[論文](https://arxiv.org/abs/2508.21451) | 小型 captioner の接続部、SeR-Connector、初期 caption と画像特徴を使う修正学習 | timm の画像 encoder、Transformers の OPT-125M | ViT-B と COCO-only 学習による縮小条件。原論文の外部 alignment・LLM による pseudo-initial caption 生成を省略・変更する場合は別条件として明記。C は実装対象に採用し、修正データ・更新範囲を実装前に確定する |
| D0 | [SmallCap（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/html/Ramos_SmallCap_Lightweight_Image_Captioning_Prompted_With_Retrieval_Augmentation_CVPR_2023_paper.html)・[著者実装](https://github.com/RitaRamo/smallcap) | 類似画像・caption の検索、prompt、縮小 cross-attention、学習処理 | CLIP の画像/text encoder、GPT-2 | 最新手法 D の比較基準として採用。独自の小型化・encoder 変更は記録する。検索なし条件も同じ構造で比較 |
| D | [ViPCap（AAAI 2025）](https://arxiv.org/html/2412.19289v3)・[著者リポジトリ](https://github.com/taewhankim/VIPCAP) | 検索 caption の特徴から平均・標準偏差を予測する MLP、sampling、画像 patch との照合・fusion | D0 と同一の CLIP・GPT-2・検索索引 | D0 と D の間では検索件数・prompt・encoder・LM を固定し ViP の有無を比較。著者リポジトリはコード公開予定のため論文から自作する。未公開だけを理由に保留しない |
| E | [BLIP-2（ICML 2023）](https://arxiv.org/abs/2301.12597) | query-based connector と小型 LM への接続。query 数・全 patch 入力の対照条件 | B と同じ画像 encoder・OPT-125M | 原 BLIP-2 の Q-Former・二段階事前学習全体を再現する条件ではない。COCO 上で query connector を学習する縮小派生モデルとして報告し、B と画像・LM・更新範囲を合わせる |
| F | [CoCa（2022）](https://arxiv.org/abs/2205.01917) | text-only decoder と画像条件付き decoder、pooling、caption loss と画像/text contrastive loss | A と同じ画像 encoder。caption decoder はランダム初期化 | web-scale pretraining を COCO train 上の学習に変更。構造・画像 encoder の更新範囲を固定した caption loss のみの対照条件も設け、構造変更と損失追加の効果を混同しない |
| G | [RFI: Refining visual token sequence for efficient image captioning（Neural Networks 2025）](https://doi.org/10.1016/j.neunet.2025.107759) | token 重要度推定・Reduction、破棄 token の Fusion、学習可能 token の Insertion | A と同じ画像 encoder の各 block と caption decoder | encoder 内の追加モジュールとして採用。caption 精度と処理量を比較し、A と decoder の構成・学習条件をそろえる。重要度推定器の弱教師あり事前学習・挿入位置・保持率の詳細は本文を確認して設定し、変更条件を明記。encoder 末尾で token を間引くだけの処理を RFI 再現とは呼ばない |
| H | [DiffCap（2023）](https://arxiv.org/abs/2305.12144)・[著者リポジトリ](https://github.com/arealgoodname/DiffCap) | 連続token表現の拡散・画像特徴との融合・denoiser・離散tokenへの復元 | Aと同じtimm画像encoder | 原論文の構造を参考に、共通20k train・画像encoder・語彙・モデル規模に合わせた派生実装。原論文との違いとdenoising step数を明記。論文に非自己回帰captioningのCOCO評価があり、巨大LMを前提としないため採用 |
| I | [LaViDa（NeurIPS 2025）](https://arxiv.org/abs/2505.16839)・[著者実装](https://github.com/jacklishufan/LaViDa) | masked-token復元・画像条件付きの双方向decoder・反復unmasking | Aと同じtimm画像encoder。自作decoderはランダム初期化 | 原論文の大規模事前学習済み拡散LMとmultimodal instruction tuning全体の再現ではない。離散拡散の生成方式を参考にした小型captionerとしてCOCOで学習。mask率、lossのtimestep重み、生成長・EOS/PAD処理、step数を記録し、原LaViDaの精度・速度を引き継ぐとは解釈しない |

H・Iも①の実装候補に含め、Gの後・公開VLMの前に進める。DiffCapは連続拡散、Iは離散masked diffusionを比較するために採用する。両者とも全位置を1回で確定する方式ではなく、反復denoisingが必要となる。sampling方式・seed・step数はvalで決定し、testで選ばない。モデル規模・画像encoder・語彙が異なる場合は、精度差を生成方式だけの効果と解釈しない。軽量モデルの構成比較は別実験の[exp10105](../exp10105_lightweight_models/README.md)で扱う。

E・F は最新論文としてではなく、構造と学習目的の異なる論文ベースの比較対象として採用する。G はアーキテクチャ全体の別方式とは区別する。論文の概念を借りた縮小モデルには「〜を参考にした派生実装」と記載し、原論文の事前学習と同等の性能を保証しない。

D0・D の検索索引は Karpathy train のみから作り、学習時には同じ image ID の全 caption を検索候補から除外する。検索条件・索引の容量・検索時間を記録する。C の teacher・修正用テキストにも val / test を混ぜない。

## データセット

| データセット | split | 画像数 | caption 数 | 用途 |
|---|---|---:|---:|---|
| [COCO Captions・Karpathy split](../../../datasets/coco_caption_karpathy/README.md) | train | 20,000 | 100,054 | ①の自作方式の学習と③の fine-tuning。動作確認にも train 内の画像を使用 |
| 同上 | val | 1,000 | 5,004 | checkpoint・学習設定・生成設定の選択 |
| 同上 | test | 5,000 | 25,010 | 条件を固定した後の最終比較 |

共通setは `coco_caption_karpathy_20k_v1`。[exp10101](../exp10101_dataset_preparation/README.md#image-captioning-共通-split-set) に規模選定・固定ID・学習量を定義する。全方式で同じ集合・全参照captionを使用し、実行時の個別抽出は行わない。

## 評価指標

| 用途 | 指標 | 比較で見るもの |
|---|---|---|
| 主要指標 | CIDEr-D | 複数参照 caption との TF-IDF n-gram 類似度 |
| 併記する文章指標 | BLEU-4、METEOR、ROUGE-L、SPICE | n-gram、単語・句の対応、LCS、semantic tuple に基づく生成文と参照文の一致 |
| object hallucination の補助評価 | CHAIR_i、CHAIR_s | 誤った物体言及の割合と、それを含む生成文の割合。低い方がよい |

指標の定義・前処理・集計・表示倍率は [exp10102](../exp10102_evaluation/README.md) に従う。速度・メモリも測定し、二段階生成の C は初期生成と修正の合計時間を記録する。

## 比較条件

| 項目 | 条件 |
|---|---|
| A・B の画像 encoder | 初期候補は `timm/vit_base_patch16_clip_224.openai`。同じcheckpoint・384解像度・画像変換を使用。AはCLIP・ImageNet-1kと凍結・非凍結を区別 |
| B の LM | 初期候補は `facebook/opt-125m`。既存 LM・tokenizer を使用し、凍結範囲と学習対象を記録する |
| 自作方式の学習 | 自己回帰型のA〜Gはcross-entropyによる次トークン予測を基本とする。Hは連続表現のdenoising loss、Iはmask位置のtoken復元lossを用いる。captionのshiftは自己回帰型に適用し、全方式でEOS / PADと画像・prompt部分のloss対象を確認する。SCST などの追加学習は基準条件と分ける |
| 学習量 | 共通trainを最大100 epochs、実効batch 32。val CIDEr-Dのearly stopping（patience 20、min_delta 0.005）。micro-batchは勾配蓄積で揃える。実測時間・更新範囲・事前学習を併記 |
| checkpoint 選択 | 共通val 1,000画像を毎epoch評価し、CIDEr-D最大のcheckpointを選ぶ。testは5 epochsごとに現時点のモデルを評価し、収束後はval最良checkpointで全指標を評価 |
| 生成 | 英語の短文を生成する。生成長・greedy / beam / sampling・EOS・繰り返し抑制を記録する。VLM の task token・chat template・prompt・出力抽出規則も固定する |
| 最終評価 | 全モデルに同じ test 画像・参照文・評価コードを使用する。test の参照文を使って設定を調整しない |
| 公開 VLM | ②と③を対にして表示する。共通の初期 checkpoint・processor の revision、既存学習履歴、本実験の追加学習条件を記録する |
| 速度・メモリ | 同じ機器・dtype・batch size で前処理、encoder、TTFT、全文生成時間、最大メモリを記録する。入力仕様が異なるモデルは解像度・画像 token 数も併記する |

A と B は decoder の構造と初期値の両方が異なるため、精度差を言語事前学習だけの効果と解釈しない。公開 VLM との比較も、同じ学習データ量でのアーキテクチャ単独の比較にはならない。

<!-- CAPTION_RESULTS_START -->
## 結果

### ① test セットの精度

全指標は raw 値の100倍。CHAIR は低い方がよい。

| モデル・run | 条件 | 学習epoch | 選択epoch | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | SPICE | CHAIR_i | CHAIR_s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A / a_384_backbone_frozen | CLIPの画像特徴＋COCOで学習した固定語彙captioner（ViT-B/16、backbone凍結、384×384） | 32 | 12 | 28.88 | 25.50 | 53.02 | 96.80 | 18.96 | 8.01 | 11.80 |
| A / a_384_backbone_trainable | CLIPの画像特徴＋COCOで学習した固定語彙captioner（ViT-B/16、backbone非凍結、384×384） | 100 | 5 | 31.38 | 26.05 | 54.46 | 102.56 | 19.62 | 5.93 | 8.60 |

### ② val 精度の epoch 推移

![val CIDEr-D](results/curves/validation_cider_d.png)

![val BLEU-4](results/curves/validation_bleu4.png)

黒い星はval CIDEr-Dで選択したcheckpointのepochを示す。破線は学習中の条件。

### ③ 結果の考察

<!-- CAPTION_DISCUSSION_START -->
- **非凍結条件の方がtest精度は高い。** 同じtest全5,000画像で、非凍結はCIDEr-D 102.56・BLEU-4 31.38、凍結は96.80・28.88となり、非凍結がそれぞれ5.76・2.50上回った。METEOR・ROUGE-L・SPICEも非凍結が高い。val最良CIDEr-Dの差は0.66にとどまるが、testでは同等の精度とはならなかった。
- **凍結条件は物体のhallucinationも多い。** CHAIR_iは凍結8.01%に対して非凍結5.93%、CHAIR_sは11.80%に対して8.60%。誤物体言及は凍結647 / 8,080件、非凍結464 / 7,830件で、誤物体言及を含む文は590 / 5,000件と430 / 5,000件だった。CHAIRは個数・動作・関係の誤りすべてを測る指標ではない。
- **両条件とも最良checkpointは早期に得られ、その後は過学習の傾向がある。** 非凍結はepoch 5のval CIDEr-D 105.24からepoch 100で88.70へ、凍結はepoch 12の104.58からepoch 32で94.27へ低下した。凍結は20 epochs改善せずearly stoppingした。test表は両条件ともval最良checkpointを使うが、非凍結100 epochs・凍結32 epochsと学習量・停止規則は異なる。
- **固定6例の優劣は画像によって異なる。** 520482では凍結が複数の鳥とcageを記述し、非凍結の単数の鳥・fenceという誤りを改善した。一方、142346では凍結が子供への言及を落としている。249131では両条件とも機内の食事トレーを正しく説明できず、凍結はperson・laptopも生成した。少数例だけで全体の誤り率は判断しない。
- **Web画像でも説明の誤りが残る。** 自転車の画像は両条件とも場面を捉える一方、猫の画像では凍結が写っていないcouchを言及した。COCOの80物体クラス外のキノコ画像では、非凍結が`a small white <unk> ...`、凍結が`a black and white photo of a person in a <unk>.`と生成し、いずれも主体を適切に説明できなかった。`<unk>`は学習時の語彙外単語の置換tokenであり、未知物体の検出や不確かさの校正を意味しない。
<!-- CAPTION_DISCUSSION_END -->

### ④ test 画像と各モデルの予測文

#### image_id=520482

![test image 520482](results/samples/520482.jpg)

参照文の例: Two birds who are looking out of the cage they are in.

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_frozen | a couple of birds are standing in a cage |
| A / a_384_backbone_trainable | a bird that is standing in a fence. |

#### image_id=68864

![test image 68864](results/samples/68864.jpg)

参照文の例: A group of people sitting next to each other in front of a TV.

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_frozen | a classroom with students and kids watching tv |
| A / a_384_backbone_trainable | a group of people sitting in front of a tv. |

#### image_id=308894

![test image 308894](results/samples/308894.jpg)

参照文の例: A large long train on a steel track.

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_frozen | a yellow and blue train is coming down the tracks. |
| A / a_384_backbone_trainable | a yellow and black train is coming down the tracks. |

#### image_id=142346

![test image 142346](results/samples/142346.jpg)

参照文の例: An adult skier towing a small child by a ski pole.

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_frozen | a man skiing down a snow covered ski slope. |
| A / a_384_backbone_trainable | a man and child are skiing down a snowy slope. |

#### image_id=321195

![test image 321195](results/samples/321195.jpg)

参照文の例: A car parked in a metered parking spot.

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_frozen | a car is parked in front of a parking lot. |
| A / a_384_backbone_trainable | a car is parked in front of a parking lot. |

#### image_id=249131

![test image 249131](results/samples/249131.jpg)

参照文の例: A tray with two beverages, food and jam and/or jelly. 

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_frozen | a person sitting at a table next to a laptop. |
| A / a_384_backbone_trainable | a couple of food sitting on a train. |

#### Web画像の予測例（参照文なし）

COCO・Flickr30kの公開後に撮影されたCC0写真。全ベンチマークでの未収録は未確認。 参照文・精度指標は付けず、生成文のみを掲載する。

##### Web画像1

![Web画像1](results/web_samples/cat_2025.jpg)

[出典](https://commons.wikimedia.org/wiki/File:Domesticated_indoor_cat_outside.jpg)：Davixonavis、2025-08-21撮影、[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。配布元の縮小画像を使用。

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_trainable | a cat standing on the floor in a house. |
| A / a_384_backbone_frozen | a cat sitting on a couch next to a door. |

##### Web画像2

![Web画像2](results/web_samples/bicycle_2024.jpg)

[出典](https://commons.wikimedia.org/wiki/File:Lonely_man_on_a_bicycle.jpg)：Altitonantis、2024-11-16撮影、[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。配布元の縮小画像を使用。

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_trainable | a man riding a bike down a street. |
| A / a_384_backbone_frozen | a man riding a bike down a road with trees in the background. |

##### Web画像3：COCOの80物体クラス外の被写体

![Web画像3：COCOの80物体クラス外の被写体](results/web_samples/mushroom_2025.jpg)

[出典](https://commons.wikimedia.org/wiki/File:Fresh_shielding_mushroom.jpg)：R-paths、2025-06-17撮影、[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。配布元の縮小画像を使用。

主体のキノコはCOCOの80物体クラスに含まれず、目視では対象クラスの物体も見当たらない。物体クラス外であることは、caption中の単語や事前学習でも未知であることを意味しない。

| モデル・run | 予測文 |
|---|---|
| A / a_384_backbone_trainable | a small white &lt;unk&gt; is in the middle of a field. |
| A / a_384_backbone_frozen | a black and white photo of a person in a &lt;unk&gt;. |
<!-- CAPTION_RESULTS_END -->

## 付録

<details>
<summary>A: backbone比較条件</summary>

入力は **384×384に統一**し、CLIPとImageNet-1kの事前学習済みViT-B/16を、非凍結・凍結の各条件で比較する。decoder blockの層数・幅、共通split、seed 42、実効batch 32、学習率・学習量・評価間隔を揃える。

| 順序 | run | 事前学習backbone | caption語彙 | 更新範囲 | 学習率（decoder / backbone） |
|---|---|---|---|---|---|
| 1 | `a_384_backbone_trainable` | CLIP ViT-B/16 | COCO train固定単語語彙 | encoder・decoder | 3e-4 / 1e-5 |
| 2 | `a_384_backbone_frozen` | CLIP ViT-B/16 | COCO train固定単語語彙 | decoderのみ | 3e-4 / 更新なし |
| 3 | `a_384_imagenet1k_backbone_trainable` | ImageNet-1k ViT-B/16 | COCO train固定単語語彙 | encoder・decoder | 3e-4 / 1e-5 |
| 4 | `a_384_imagenet1k_backbone_frozen` | ImageNet-1k ViT-B/16 | COCO train固定単語語彙 | decoderのみ | 3e-4 / 更新なし |
| 低優先・自動実行対象外 | `a_384_backbone_frozen_clip_bpe` | CLIP ViT-B/16 | CLIP標準BPEの全49,408語彙＋専用PAD | decoderのみ | 3e-4 / 更新なし |

CLIP BPE条件は[標準tokenizer](https://huggingface.co/openai/clip-vit-base-patch16)を使い、出現頻度・語彙数による絞り込みを行わない。標準のtoken IDを維持し、EOSとPADを区別するため専用PADを1つ追加する（BOS=49,406、EOS=49,407、PAD=49,408）。通常tokenのID 0も学習対象とし、PADだけをlossから除外する。

BPE条件の最大長は標準CLIPに合わせてBOS/EOS込み77 tokens、従来の単語語彙条件は40 tokens。decoderの幅・層数は同じだが、語彙拡大によりembedding・出力headのparameter数が増え、position embeddingの長さも変わる（decoder全体は約6.87M→29.78M）。単純にtokenizerだけを入れ替えてparameter数を固定した比較とはしない。

BPE条件は語彙制限の影響を見る補助比較として低優先で残し、`compare`の自動実行対象から外す。tokenizerの流用だけでは、画像特徴と未知語の意味の対応は学習済みにならない。

CLIPから流用するのは画像encoderとtokenizerで、text encoderの重み・学習済み言語モデルは使わない。BPE条件でもcaption decoderはランダム初期化してCOCO trainで学習するため、全語彙を出力可能であることと、CLIPの知識を任意の単語へ変換できることは区別する。

| 比較項目 | CLIP | ImageNet-1k |
|---|---|---|
| timm model | `vit_base_patch16_clip_224.openai` | `vit_base_patch16_224.augreg_in1k` |
| 事前学習 | Web画像・文章の対照学習 | ImageNet-1kの画像分類。ImageNet-21kを使用するvariantとは区別 |
| encoder構造 | 12層、幅768、12 heads、patch 16 | 同左 |
| 分類head除去後のparameter数 | 85,799,424 | 85,798,656 |
| native / 下流入力 | 224 / 384 | 224 / 384 |
| 下流の画像token | 576 × 768 | 同左 |
| 入力LayerNorm / 最終LayerNorm eps | あり / 1e-5 | なし / 1e-6 |
| patch projectionのbias | なし | あり |
| RGB正規化 mean / std | CLIP指定値 | (0.5, 0.5, 0.5) / (0.5, 0.5, 0.5) |
| resize / crop | bicubic、crop_pct=0.9、center crop | 同左 |

ImageNet条件は[公式モデルカード](https://huggingface.co/timm/vit_base_patch16_224.augreg_in1k)でImageNet-1k学習を確認したAugReg版を使用する。両backboneとも224の位置embeddingを384へ補間し、checkpoint指定の正規化を適用する。encoderの規模はほぼ同じだが、入力LayerNorm・patch bias・LayerNorm eps・正規化・事前学習手順には差があるため、事前学習データだけの効果を厳密に分離した比較とはしない。

全条件で最大100 epochs・val CIDEr-Dのearly stopping（patience 20、raw min_delta 0.005）を適用し、valは毎epoch、定期testは5 epochsごとに評価する。最終testはval最良checkpointを用いる。VRAM上限は各runで明示し、同時実行中の別実験がある凍結条件は4 GiBを上限として順次実行する。条件の定義は [conditions.json](conditions.json)。

</details>



<details>
<summary>実装範囲</summary>

### 実装範囲

共通の caption 読み込み・評価は `vision_language/101_image_captioning/lib_common/captioning/` を利用する。新しい処理も、複数の実験で共用するものは関連する `lib_common/` 配下、この比較だけの設定・処理は本ディレクトリ配下に置く。関数・クラスには Google style の docstring と、必要な処理説明のコメントを記載する。

captioning の新規部分を論文から自作し、公開実装の利用が必要な場合は該当範囲・理由・出典・ライセンスを記録する。

最初の実装対象は A。少数の train 画像で loss の低下、caption の生成、画像を交換したときの出力の変化、評価コードへの接続を確認してから、学習と方式比較を進める。

</details>

<details>
<summary>A の実装構成</summary>

### A の実装構成

#### モデル構成

| 部分 | 実装・条件 |
|---|---|
| 画像 encoder | timmのCLIP / ImageNet-1k事前学習済みViT-B/16。384入力で、それぞれ凍結・非凍結を比較 |
| 画像入力 | 384×384。timmのbicubic resizeとcheckpoint指定の bicubic resize・center crop・CLIP 正規化を train / val 共通で使用。初期比較ではランダム拡張なし |
| 画像特徴 | CLS tokenを除いた576 patch tokens × 768次元。ViT 内の位置情報を保持 |
| caption decoder | 自作 pre-norm Transformer、4 層・幅 256・4 heads・FFN 幅 1,024。causal self-attention → image cross-attention → FFN。PyTorch SDPA を演算に利用 |
| 画像接続部 | LayerNorm → Linear（768→256）→ LayerNorm |
| 語彙 | 共通train 100,054 captions のみから作る最大10,000語（現setでは4,769語）。最低出現数 5、同頻度は辞書順。PAD / BOS / EOS / UNK = 0 / 1 / 2 / 3 |
| 文章入力 | 英語を小文字化して単語・数値・句読点に分割。BOS/EOS を含め最大 40 tokens。学習 tokenizer と評価用 PTBTokenizer は別 |
| 初期値 | caption embedding・位置 embedding・decoder・出力 head はランダム初期化。事前学習済み LM は使用しない |
| 学習対象 | 学習対象数は語彙・構成とともにrun設定へ記録。AdamW、lr=3e-4、weight decay=0.01、20 更新の linear warmup、その後一定、gradient norm 上限 1.0 |
| 損失 | teacher forcing の次トークン cross-entropy。入力と正解を 1 token ずらし、PAD は除外、EOS は対象に含める |
| 生成 | greedy。BOS/PAD は生成候補から除外し、EOS で終了。先に終了した文は PAD で埋める |
| 精度 | CUDA は BF16 autocast、モデル・optimizer の基本パラメータは FP32。CPU は FP32 |

学習は `train()` のepochループと `train_one_epoch()` のDataLoaderループで実行する。DataLoaderの標準RandomSamplerがepochごとのshuffleを担当し、各captionを1回ずつ使用する。入力は4 workersで先読みし、pinned memoryから `non_blocking=True` でGPUへ転送する。BF16 AMPとfused AdamWを使用し、lossのCPU取得はログ出力時に限る。先読み導入時の同一caption列・384入力・batch 32を使った60更新の計測では、141.3 → 333.8 caption pairs/秒（2.36倍）、最大予約VRAMは8.24 GiBだった。[処理速度の測定値](results/diagnostics/input_pipeline_throughput.json)を参照。この測定値は精度比較の結果には含めない。

全val 1,000画像の生成・BLEU / ROUGE-L / CIDEr-D算出はepoch 1のcheckpointで6.59秒だった。最適化後の学習は約300秒/epochに相当し、val評価の割合は約2.2%なので、**valは毎epoch**とする。学習後半に生成文が長くなる場合も、各評価の所要時間をログへ記録する。checkpointも毎epoch保存する。test全5,000画像は5 epochsごとに、その時点のモデルでBLEU・ROUGE-L・CIDEr-Dを評価する。最終testは学習収束後のval最良checkpointでMETEOR・SPICE・CHAIRを含む全指標を計算する。testはcheckpoint選択・学習率調整には使用しない。


encoder の配布元は [timm のモデルカード](https://huggingface.co/timm/vit_base_patch16_clip_224.openai)。既存CLIP実験で使用したcheckpointは598,594,981 bytes、revision `977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d`、SHA-256 `53b401837e5baa82115d3b6db60c6fff43cfd1a6412e48ed0193d54a69d2f993`だった。以後の重み取得・cache管理はtimmの標準動作に従う。選定した timm variant は GELU を使用する。元の OpenAI CLIP の QuickGELU variant と同一の活性化関数とはしない。

CLIP の事前学習には Web 上の画像・文章が使われ、[公開モデルカード](https://huggingface.co/timm/vit_base_patch16_clip_224.openai#data)では学習データ全体は公開されていない。Karpathy val / test との画像重複は未確認として記録する。学習用語彙の構築に val / test は使用しない。

#### コードの配置

```text
models/
├── base.py                         # 完成モデルの共通I/F
├── transformer_captioner.py        # TransformerCaptioner: 画像→captionの全体モデル
└── blocks/
    ├── backbone/
    │   └── timm_backbone.py        # timm名からbackboneを構築、空間特徴を出力
    ├── encoder/visual_projection.py
    ├── decoder/transformer.py
    └── attention/multi_head.py
```

`TransformerCaptioner`がbackboneとdecoderを組み立て、`forward(images, tokens)`・`forward_train(batch)`・`generate(images)`を提供する。trainerは全体モデルへ画像batchを渡し、内部のbackboneやdecoderを直接呼び出さない。追加の方式も、完成モデルのファイルとクラスを`models/`直下へ置き、同じI/Fで登録する。

`--model transformer_captioner`で完成モデルを選択し、`--backbone TIMM_MODEL_NAME`でtimm名を指定する。`A`は同じモデルの実験上の別名。`--backbone-options`でtimmの追加kwargs、`--model-options`でモデルの構築設定をJSON指定できる。事前学習重みの取得・cache管理はtimmの標準動作に従う。`--no-pretrained-backbone`ではランダム初期化する。

`--tokenizer clip --tokenizer-name openai/clip-vit-base-patch16 --max-length 77`でBPE全語彙条件を指定する。既定の`--tokenizer word`は従来のCOCO train固定単語語彙を使う。tokenizer設定・特殊token ID・語彙・モデル設定はcheckpointに保存し、評価時にも同じ設定を復元する。


| 配置 | 役割 |
|---|---|
| [run.py](run.py) | 実験ディレクトリを指定し、共通CLIを呼び出す |
| [captioning/cli.py](../lib_common/captioning/cli.py) | 引数の検証、コマンドの振り分け、条件の順次実行 |
| [captioning/data/](../lib_common/captioning/data/) | 注釈・固定split・語彙、PyTorch Datasetとcollate処理 |
| [transformer_captioner.py](../lib_common/captioning/models/transformer_captioner.py) | 完成した画像captionモデル。backboneとdecoderの接続、学習forward・生成 |
| [models/blocks/](../lib_common/captioning/models/blocks/) | 種類別のbackbone・encoder・decoder・attention部品 |
| [captioning/losses/](../lib_common/captioning/losses/) | 損失の共通I/F、cross-entropy wrapper、損失の選択・設定 |
| [captioning/engine/](../lib_common/captioning/engine/) | 共通学習・予測・評価の実行、checkpoint保存・再開 |
| [captioning/evaluation/](../lib_common/captioning/evaluation/) | 保存済み予測の入力検証、公式文章指標・CHAIRの計算 |
| [captioning/reporting.py](../lib_common/captioning/reporting.py) | 共通test表・val曲線・固定画像プレビューの作成 |
| [lib_common/runtime.py](../../lib_common/runtime.py) | vision-language共通のVRAM上限、AMP、資源設定、ログ出力 |
| [tests/test_captioner_a.py](tests/test_captioner_a.py) | モデル、勾配、データ分離、再開、入力順序の検証 |

実験のCLIは `run.py` 1本とし、処理本体はタスク共通ライブラリへ置く。モデルの構築は `lib_common/captioning/models/` の共通 factory を通し、候補追加時もモデル別の train / predict スクリプトを作らない。checkpoint 保存・復元、backbone の検証・読込、VRAM 設定は共通処理として再利用する。実装済みの方式は `transformer_captioner`（実験上の別名 `A`）。

#### モデル・損失の拡張I/F

モデルは `CaptionModel` を実装し、設定の構築、`forward_train(batch)`、自己回帰 `generate()` を担当する。学習時の出力は名前付きTensorの辞書とし、Aでは `logits`・shift済みの `targets`・PAD maskを返す。trainerにTransformerの構成や次トークンのshift処理は置かない。

損失は `losses/CaptionLoss` を継承し、`forward(outputs, batch)` と `normalizer(batch)` を実装する。前者はスカラーの平均損失、後者はその平均の分母を返す。cross-entropyでは有効な正解token数、caption単位の損失ではcaption数とし、勾配蓄積の重みもこの分母に従う。新しいクラスはモデル・lossそれぞれのregistryへ登録し、trainerの損失計算には分岐を追加しない。

損失は `--loss` とJSON形式の `--loss-options` で選択する。Aの既定は `cross_entropy`、`ignore_index=0`、`label_smoothing=0.0`。損失名・引数はcheckpointへ保存し、再開時の変更を拒否する。損失が学習可能なparameterやbufferを持つ場合も、optimizer・checkpointの対象に含める。旧checkpointで省略されていた損失設定は、当時と同じ既定cross-entropyとしてのみ読み込む。

学習中はbest/lastの2checkpointだけを保持し、再開用にoptimizer・scheduler・RNGも保存する。非凍結では更新したbackbone重みも含める。収束後のbestは推論に必要な重み・設定へ縮小し、最終test成功後にlastと不要な中間出力を削除する。共通の事前学習重みは複製しない。

</details>

<details>
<summary>VRAM 制限</summary>

### VRAM 制限

学習・生成 CLI は、モデルや画像を CUDA に移す前に `torch.cuda.set_per_process_memory_fraction` を必ず設定する。`--max-vram-gib` は既定15 GiB。`上限 bytes / GPU 総メモリ bytes` を fraction とし、現在の空き容量に対する比率にはしない。上限を超えた場合は `torch.OutOfMemoryError` で停止し、制限解除や上限引き上げによる自動再試行は行わない。

開始時には上限に加えて `--reserve-free-gib`（既定 2 GiB）の空きがあることを要求する。さらに、上限を超える tensor の要求が実際に allocator で拒否されることを確認してから学習・生成を開始する。この例外は上限確認のための想定内の例外として記録する。

この上限の対象は **PyTorch caching allocator**。CUDA context など allocator 外の領域まで含むプロセス全体の VRAM 上限ではない。結果には allocator の最大 allocated / reserved bytes を記録する。[PyTorch API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)を参照。

</details>

<details>
<summary>実行方法</summary>

### 実行方法・学習ログ

リポジトリのルートから、共通CLIで登録済み条件を順次実行する。完了した条件は再実行せず、中断した条件はcheckpointから再開する。いずれかが失敗した場合は停止し、設定を勝手に縮小して再試行しない。

```bash
.venv/bin/python -u vision_language/101_image_captioning/exp10104_arch_comparison/run.py compare \
  --max-vram-gib 15 --image-workers 4
```

| ファイル | 内容 |
|---|---|
| `runs/a_384_backbone_trainable/training.log` | 非凍結条件の標準出力・標準エラー |
| `runs/a_384_backbone_frozen/training.log` | 凍結条件の標準出力・標準エラー（開始後に作成） |
| `runs/comparison_progress.json` | 現在の条件・PID・完了/失敗状態・実行コマンド |

ログにはJST時刻、5分間隔（`--log-interval-seconds 300`）およびepoch末のstep・epoch・loss・学習率・速度・VRAM使用量、各epochのval精度・評価所要時間とcheckpoint保存、5 epochsごとのtest精度・評価所要時間、完了・例外を残す。
定期testの指標推移は各runの `test_history.json` に記録し、`periodic_test.predictions.json` と `periodic_test.metrics.json` は最新評価で上書きする。最終testの出力とは分離し、定期test用のモデル重みは追加保存しない。


```bash
tail -F vision_language/101_image_captioning/exp10104_arch_comparison/runs/a_384_backbone_trainable/training.log
```

凍結・非凍結の両条件でPyTorchのDatasetとDataLoaderを直接使用し、画像読み込みを4 workersで並列化する。凍結はencoderの勾配を無効にし、非凍結ではbackboneも更新する。独自の入力pipeline・特徴cacheは使用しない。

個別の実行・再評価も同じ `run.py` の `train` / `evaluate` / `report` で行う。`--final-test` は学習収束後に最良checkpointでtest全5,000画像を評価し、精度サマリ・val曲線・固定画像とモデル別予測表を更新する。

</details>

<details>
<summary>動作・学習の検証</summary>

### 動作・学習の検証

| 条件 | 学習画像・caption | 更新数 | 固定学習サンプルの loss（開始→終了） | 最大 allocated / reserved VRAM |
|---|---|---:|---|---|
| 少数画像の記憶確認 | 8 画像・8 captions | 200 | 9.2917 → 0.0125 | 0.521 / 0.578 GiB |
| 通常の全参照 caption を使う小規模学習 | 128 画像・640 captions | 500 | 9.3043 → 2.7484 | 0.534 / 0.619 GiB |

少数画像の確認は各画像の先頭 caption のみ・dropout=0。通常の小規模学習は全 caption・dropout=0.1 とし、同一条件の方式比較としては扱わない。語彙は両条件とも Karpathy train 全件から構築する。

![A の学習 loss](results/diagnostics/a_training_loss.png)

この図は旧動作確認の記録であり、正式なval精度のepoch曲線には含めない。8 画像の確認では、例えば image ID 16831 の生成文 `a skier holds a ski pole in each hand.` が学習文を再現した。画像を入れ替えたときに logits が変化することも確認した。

#### 旧128画像条件での動作確認（正式比較の対象外）

A の実装・小規模学習・val 評価まで実施した。**以下は train 128 画像・val 32 画像の初期結果で、COCO 全件のベンチマーク値ではない。** B 以降の自作方式、既存モデルの zero-shot / fine-tuning の精度比較は未実施。

##### 生成・評価接続の確認

train 128 画像・640 captions、batch size=8、500 更新（6.25 epochs 相当）。val は train と別の 32 画像を固定し、250 / 500 更新時に評価した。最良 checkpoint は 500 更新時。生成条件は greedy、最大 40 tokens。

| 指標 | raw 値 | 100 倍表示 |
|---|---:|---:|
| BLEU_4 | 0.1546 | 15.46 |
| METEOR | 0.1561 | 15.61 |
| ROUGE_L | 0.4286 | 42.86 |
| CIDEr_D | 0.4646 | 46.46 |
| SPICE | 0.0888 | 8.88 |
| CHAIR_i | 0.3684 | 36.84 |
| CHAIR_s | 0.4688 | 46.88 |

CIDEr-D の文書頻度もこの 32 画像から計算するため、COCO 全件の論文値とは比較しない。val の生成には `a small small small table`、`a bathroom with a toilet and a toilet.` のような反復が残り、CHAIR でも誤った物体言及が確認される。全件学習・生成条件の調整前の初期結果である。


</details>

<details>
<summary>検証と保存先</summary>

### 検証と保存先

- CPUの自動テストを通過。causal mask、画像への依存、PAD を除外した shift loss、EOS、語彙・state dict、subset、VRAM 設定順序、少数例のloss低下、backbone更新、推論重みの保存・不要状態削除を確認。
- 実 CUDA 上で 4 GiB を超える要求が `torch.OutOfMemoryError` になることを確認。学習・独立した生成 CLI の両方で同じ上限を設定。
- 保存した最良 checkpoint を共通 CLI の `predict` で再読込し、val 32 画像すべての生成文が学習時の評価出力と一致。
- 共通 CLI の `train` で既存 checkpoint から学習を再開し、optimizer・RNG・更新数の復元と追加更新を確認。
- 旧動作確認のJSON（`runs/diagnostics/`）に設定・学習履歴・選択 ID・指標・VRAM の実測値を保存。
- 重み、optimizer、途中の予測は `runs/`、共有 backbone は `vision_language/.cache/backbones/` に保存し、Git の対象外とする。公開する JSON に環境固有の絶対パスは保存しない。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover \
  -s vision_language/101_image_captioning/exp10104_arch_comparison/tests -v
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py report
```

</details>


<details>
<summary>データリークの確認と結果への注記</summary>

## データリークの確認と結果への注記

### 初期スコアと学習・評価データの分離

BLEU-4は高い方がよい。生成文と参照文の1〜4-gramの修正適合率を幾何平均し、短すぎる生成文にbrevity penaltyを適用する指標で、文章の正解率ではない。[BLEU原論文](https://aclanthology.org/P02-1040.pdf)を参照。

| 完了epoch | 非凍結val BLEU-4 ×100 | 非凍結val CIDEr-D ×100 |
|---:|---:|---:|
| 1 | 28.23 | 93.06 |
| 5 | 31.62 | 105.24 |
| 100 | 24.86 | 88.70 |

図の最初の点は学習前ではない。1 epochは100,054 caption組・3,127 optimizer更新・1,231,818正解tokenの学習に相当する。画像encoderには画像・テキストで事前学習したCLIPを使用し、約687万parameterのcaption decoderをランダム初期化している。事前学習済みの画像特徴と、短いcaptionの多数の教師あり例が初期の立ち上がりに寄与していると考えられるが、初期スコアだけではリークの有無を判断できない。掲載した6画像の文はepoch 5の出力である。

| 確認項目 | 結果・範囲 |
|---|---|
| train / val / testの画像ID・解決後ファイルパス | 各組合せで重複0。run設定のIDと固定manifestの一致も確認 |
| 語彙 | 選択trainのみから再生成した4,769語とrun設定が一致 |
| 正解captionの生成処理への流入 | 推論の入力は画像特徴と自己回帰prefixのみ。正解tokenを不正なIDへ変更しても生成結果が同一となるCPUテストを通過 |
| スコアの再計算 | pycocotoolsによる読込とpycocoevalcapで別経路から計算し、最終test BLEU-4・CIDEr-Dが一致 |
| 画像と予測文の対応の検証 | 全5,000文を別画像へ循環移動すると、BLEU-4は31.38→3.36、CIDEr-Dは102.56→3.81へ低下 |
| 未確認の範囲 | 画像内容のhashによる別ID画像の重複、CLIP事前学習データと評価画像の重複。epoch 0は未評価、epoch 1の重みは未保持のため、その時点の再生成は未確認 |

この範囲では学習・評価コードからの直接的なリークは見つかっていない。CLIPの事前学習データは非公開のため、評価画像との重複がないことまでは保証しない。[検証結果](results/diagnostics/leakage_checks.json)に集計値と確認範囲を記録する。


COCO train を学習に使うこと自体は、評価データのリークではない。**Karpathy val / test の画像・caption が事前学習、instruction tuning、別タスクの学習、合成データ生成などに含まれていないか**を確認する。caption が異なっていても、同じ画像を検出・VQA・referring expression などで学習している場合は画像の重複として記録する。

### 学習済みモデルの確認状況

| モデル | 一次資料で確認した学習履歴 | Karpathy val / test との重複の判定 | 結果に付ける注記 |
|---|---|---|---|
| Florence-2-base-ft（R1 / R1-FT の初期値） | FLD-5B での事前学習に加え、複数の下流タスクで fine-tuning 済み。[公式モデルカード](https://huggingface.co/microsoft/Florence-2-base-ft)・[原論文](https://openaccess.thecvf.com/content/CVPR2024/papers/Xiao_Florence-2_Advancing_a_Unified_Representation_for_a_Variety_of_Vision_CVPR_2024_paper.pdf)は COCO Caption・検出・RefCOCO などの下流評価を報告 | 既存の下流タスク学習は確認済み。各学習画像の ID と Karpathy val / test の照合は未実施であり、評価画像の重複有無は未確認。下流評価の報告だけで評価画像の学習利用を断定しない | 「既存の下流タスク fine-tuning あり・評価画像の重複未確認」。②でも「COCO 未学習」と表記しない |
| Qwen3.5-2B（R2 / R2-FT の初期値） | [公式モデルカード](https://huggingface.co/Qwen/Qwen3.5-2B)で multimodal pre-training・post-training 済みと確認。確認したカードには COCO の使用 split と画像 ID の記載がない | COCO 使用の有無・評価画像の重複とも不明。記載がないことを、重複がない根拠にはしない | 「既存学習における COCO 使用・評価画像の重複不明」 |
| A の CLIP ViT-B/16 | [モデルカード](https://huggingface.co/timm/vit_base_patch16_clip_224.openai#data)で Web 画像・文章による事前学習を確認。全学習データは非公開 | 評価画像の重複は不明。取得した revision と SHA-256 は下記に記録 | 「学習済み CLIP 使用・評価画像の重複未確認」 |
| B 以降で利用する CLIP・OPT・GPT-2 | 使用 revision のモデルカード・論文から学習データと除外方針を記録する | 個別確認前。自作モデルであることを理由に評価画像の非重複を保証しない | 利用部品と確認範囲・重複判定を併記 |

### 確認・報告の規則

- checkpoint の revision、元モデル、各学習段階のデータセット・split・除外方針と出典を保存する。取得できる画像 ID・ファイル名・ハッシュを Karpathy val / test と照合する。画像 ID の一致は重複の証拠になるが、Web 経由の再配布・加工画像まで除外できたことにはならない。
- 判定は「評価画像・caption の重複確認済み」「公開情報では不明」「確認したデータの範囲では重複なし」を区別し、確認範囲を明示する。重複が分かった場合は段階・タスク・split・件数・出典を記載する。
- 重複が確認された checkpoint の値は、重複ありの参照値として別表示する。未知の評価画像への汎化性能や、非重複のモデルより優れている根拠にはしない。重複不明の値にもその旨を付け、非重複と同列の順位だけを示さない。
- ③の fine-tuning は Karpathy train の画像 ID に限定する。val / test の caption を学習例・retrieval 索引・teacher の入力・修正用データ生成へ混ぜない。COCO 2017 train と Karpathy train は同じ集合ではないため、保存先の train2017 ディレクトリ単位で学習対象を決めない。
- val は設定・checkpoint の選択に使用し、testは5 epochsごとの経過確認と最終評価に使用し、checkpoint選択・学習率調整には使用しない。③で train を限定しても、初期 checkpoint に既に含まれる重複は解消しない。
- 結果表には区分、初期 checkpoint、自作部分の初期値、本実験の学習データ・更新範囲、既存の COCO 学習、評価画像の重複判定と注記を付ける。②と③は同じ初期 checkpoint の対として比較する。


</details>
