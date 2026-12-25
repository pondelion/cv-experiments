# exp10104: Image captioning のアーキテクチャ比較

## 目的

画像全体から英語の短い説明文を生成するモデルを実装・学習し、同じ COCO Captions・Karpathy split と評価コードで精度を比較する。[exp10103](../exp10103_methods_survey/README.md) で選定した自作 caption decoder と、小型のランダム初期化LMに自作projectorを接続する方式を中心に、接続方法・自己修正・retrieval・query 圧縮・対照学習・視覚 token 圧縮・拡散生成による違いを調べる。

**同じ exp 内で、①スクラッチ独自実装＋スクラッチ学習、②既存学習済みモデルの zero-shot 評価、③既存学習済みモデルの fine-tuning の 3 区分を比較する。** 実施順序も①→②→③とし、自作方式を先に進める。

## 比較する 3 区分

| 区分 | モデルの作り方・初期値 | 本実験で行う学習 | 比較の目的 |
|---|---|---|---|
| ① スクラッチ独自実装＋スクラッチ学習 | caption decoder・接続部・学習処理を自作。事前学習重みは画像backboneのみ使用可能。言語decoder・LM・接続部はランダム初期化 | COCO Karpathy train で captioning を学習 | 自作アーキテクチャ間の精度差と学習特性を比較 |
| ② 既存学習済みモデル＋zero-shot | 公開 VLM の checkpoint・標準実装を使用 | 追加学習なし。prompt に正解 caption の例を入れない | 公開 checkpoint をそのまま使った場合の参照値を得る |
| ③ 既存学習済みモデル＋fine-tuning | ②と同一 revision の checkpoint から開始 | COCO Karpathy train で追加学習。全体更新・部分更新・LoRA などの更新範囲を記録 | 同じ初期モデルに対する、追加学習前後の精度差を比較 |

**①で使用できる事前学習重みは画像backboneのみ。** 言語decoder・LM・projectorなど、それ以外の学習部分はランダム初期化する。timm・Transformersなどの標準ライブラリで構造を利用することと、事前学習重みを利用することは区別する。BはOPT-125Mの構造・tokenizerのみを利用し、LMとprojectorをCOCO上でスクラッチ学習する。C・D0・D・Eも①として実施する際はこの初期化条件に合わせる。言語側の事前学習重みを利用する条件は①に含めず、②・③として区別する。

②の zero-shot は**本実験での追加学習・正解 caption の例示なし**という運用条件であり、評価データが過去の学習に含まれないことを保証しない。配布元による既存 fine-tuning と、本実験の③による追加 fine-tuning は別々に記録する。

## 比較対象と実施順序

候補 ID は exp10103 と共通。自作方式の比較を先に進め、その後に公開 VLM の zero-shot と fine-tuning を実施する。

論文に基づく自作方式を比較の主対象とする。標準ライブラリの backbone・LM を利用し、論文の新規部分を自作できる方式は、巨大モデル全体の事前学習を再現できないことだけを理由に除外しない。必要に応じてモデルを小型化し、学習データ・構成・損失・学習段階の変更を明記した派生実装として比較する。公開コードがない場合も論文から実装し、設定の不明点と独自に決めた値を記録する。

パラメータ数は凍結部分を含む総数（M＝100万）。Visionは画像backbone／encoder本体、projector・query connector・LM等は「その他」。共有重みは一度だけ数え、バッファは除外する。

| 順序 | 区分・ID | 方式・モデル | 総パラメータ数(M) | Vision backbone / encoder(M) | その他(M) | 実装・学習する部分 | 比較する内容 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | ①・A | ViT + 自作 Transformer decoder | 92.67 | 85.80 | 6.87 | decoder・画像 cross-attention・学習・生成を自作 | 特定論文の再現ではない共通基準。COCO固定単語語彙と、CLIP凍結＋CLIP BPE全語彙を別条件で比較 |
| 2 | ①・B | MM-SeR の軽量 captioner を参考にした小型 LM + projector | 213.40 | 85.80 | 127.60 | MLP projector・visual prefix・loss maskを自作し、ランダム初期化した標準OPT-125Mと接続 | Aに対する接続構造・decoder構造と語彙の違い（BのLMはランダム初期化） |
| 3 | ①・C | MM-SeR 系 multimodal self-refinement | 232.55 | 85.80 | 146.75 | BにSeR-Connector・複数層の画像特徴・修正学習を追加 | B に対する画像を再参照する修正の効果 |
| 4 | ①・D0 | SmallCap 系 retrieval-augmented captioner | 219.40 | 87.85 | 131.55 | train画像検索・prompt構築・縮小cross-attentionを自作。CLIP画像encoderのみ事前学習済み、GPT-2はランダム初期化 | 検索なし条件との比較、D の共通基準 |
| 5 | ①・D | ViPCap 系 visual prompt | 229.45 | 87.85 | 141.60 | D0に検索文のembedding集約・射影、分布MLP・Gaussian sampling・patch照合・fusionを自作して追加 | 同じ検索結果・encoder・LM に対する ViP module の効果 |
| 6 | ①・E | BLIP-2 を参考にした小型 query-based connector | 215.65 | 85.80 | 129.85 | learnable query・self/cross-attention・LMへのprojectionを自作 | B の全 patch prefix に対する query による画像 token 圧縮・接続の差 |
| 7 | ①・F | CoCa を参考にした captioning + contrastive learning | 92.81 | 85.80 | 7.01 | text-only / multimodal decoder・画像/text pooling・対照損失を自作 | 同一構造の caption loss のみと、caption + contrastive loss の比較 |
| 8 | ①・G | RFI 系 visual token refinement | 93.27 | 86.40 | 6.87 | A の画像 encoder 内に token Reduction・Fusion・Insertion を自作して追加 | A に対する視覚 token 圧縮の精度・速度の差。独立 captioner ではなく追加モジュール比較 |
| 9 | ①・H | DiffCapを参考にした連続拡散captioner | 91.05 | 85.80 | 5.25 | token embedding・画像条件付きdenoiser・timestep条件・拡散loss・samplingを自作 | Aと同じ画像encoderを用い、自己回帰生成と連続拡散生成の精度・生成step数を比較 |
| 10 | ①・I | LaViDaを参考にした小型masked diffusion captioner | 90.46 | 85.80 | 4.66 | 双方向text attention・画像条件・mask schedule・masked-token loss・反復unmaskingを自作 | Hに対する連続／離散拡散の差と、Aに対する自己回帰／非自己回帰の差 |
| 11 | ②・R1 | Florence-2-base-ft | 231.41 | 90.37 | 141.05 | 公開 checkpoint で推論し、入力・出力変換と共通評価への接続を実装 | 追加学習なしの参照値。既存学習と重複判定を注記 |
| 12 | ②・R2 | Qwen3.5-2B | 2,213.24 | 306.24 | 1,907.00 | 公開 checkpoint・processor で短文 caption を生成 | 汎用 VLM の追加学習なしの参照値 |
| 13 | ③・R1-FT | Florence-2-base-ft + fine-tuning | 231.41 | 90.37 | 141.05 | R1 と同一 checkpoint から Karpathy train で追加学習 | R1 の追加学習前後の差 |
| 14 | ③・R2-FT | Qwen3.5-2B + fine-tuning | 2,213.24 | 306.24 | 1,907.00 | R2 と同一 checkpoint から Karpathy train で追加学習 | R2 の追加学習前後の差 |

<details>
<summary>パラメータ数の集計条件・出典</summary>

- **A〜E**：保存済みrunの構成を基準に集計。AはCLIP ViT-B/16＋COCO固定語彙4,769語の基準条件（ImageNet条件も表示桁では同じ）。B・C・EはOPT-125M、D0・DはGPT-2を使用。Cの固定projectorも総数・「その他」に含める。
- **F〜I**：実装済みモデルを既定構成で組み立て、重みを確保しないmetaモデルの`parameters()`から集計。Aと同じ画像encoder・語彙・幅256・全4層・最大40 tokensを使用。Fはtext-only 2層＋multimodal 2層、pooling 32 queries。GはRFIの3段階`[2, 5, 8]`・scorer幅128で、画像encoder内部のRFI moduleもVisionに含める。H・Iは共通decoder規模の拡散方式で、未学習時点の構成値。
- **R1／R1-FT**：[Florence-2-base-ftの配布checkpoint](https://huggingface.co/microsoft/Florence-2-base-ft/blob/f6c1a25888ffc1d945ee8a1a77ac833c7303d46e/model.safetensors)のテンソル形状と[公式実装](https://huggingface.co/microsoft/Florence-2-base-ft/blob/f6c1a25888ffc1d945ee8a1a77ac833c7303d46e/modeling_florence2.py)から集計。Visionは`vision_tower`、画像投影・追加位置embedding・言語encoder/decoderは「その他」。固定の時間位置埋め込みと`final_logits_bias`はバッファとして除外。
- **R2／R2-FT**：[Qwen3.5-2Bの配布checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/model.safetensors)のテンソル形状を集計。Visionは画像encoder本体で、画像からLMへのmerger約25.17Mは「その他」。[Transformersの通常推論実装](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)がロード対象から除くMTP補助重み約60.83Mは総数に含めない（配布ファイル内の全テンソルは約2,274.07M）。
- **fine-tuning候補**は追加adapterなしの元モデルの総数。LoRA等を追加する場合はその構成で再集計する。小数点以下2桁への丸めにより、表示上の内訳と総数が0.01Mずれる場合がある。

</details>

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
| B の LM | `facebook/opt-125m`の構造・tokenizerを使用。LM重みはランダム初期化し、projectorとともに学習する |
| 自作方式の学習 | 自己回帰型のA〜Gはcross-entropyによる次トークン予測を基本とする。Hは連続表現のdenoising loss、Iはmask位置のtoken復元lossを用いる。captionのshiftは自己回帰型に適用し、全方式でEOS / PADと画像・prompt部分のloss対象を確認する。SCST などの追加学習は基準条件と分ける |
| 学習量 | 共通trainを最大100 epochs、実効batch 32。val CIDEr-Dのearly stopping（毎epoch評価では原則patience 5、min_delta 0.005）。micro-batchは勾配蓄積で揃える。実測時間・更新範囲・事前学習を併記 |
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
| A / a 384 clip backbone frozen | CLIPの画像特徴＋COCOで学習した固定語彙captioner（ViT-B/16、backbone凍結、384×384） | 32 | 12 | 28.88 | 25.50 | 53.02 | 96.80 | 18.96 | 8.01 | 11.80 |
| A / a 384 clip backbone trainable | CLIPの画像特徴＋COCOで学習した固定語彙captioner（ViT-B/16、backbone非凍結、384×384） | 100 | 5 | 31.38 | 26.05 | 54.46 | 102.56 | 19.62 | 5.93 | 8.60 |
| A / a 384 imagenet1k backbone frozen | ImageNet-1k事前学習の画像特徴＋COCOで学習した固定語彙captioner（ViT-B/16、backbone凍結、384×384） | 30 | 10 | 25.76 | 23.46 | 50.29 | 83.37 | 16.52 | 13.23 | 18.54 |
| A / a 384 imagenet1k backbone trainable | ImageNet-1k事前学習の画像特徴＋COCOで学習した固定語彙captioner（ViT-B/16、backbone非凍結、384×384） | 25 | 5 | 27.78 | 24.44 | 51.90 | 90.01 | 17.77 | 9.32 | 13.34 |
| B / b 384 clip backbone frozen opt125m scratch trainable | CLIP画像encoder凍結＋ランダム初期化OPT-125M・自作MLP（384px、事前学習LM不使用） | 11 | 8 | 26.61 | 24.08 | 51.26 | 88.18 | 17.12 | 11.69 | 16.80 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | CLIP画像encoder凍結＋Bのepoch 8から追加学習したOPT-125M・SeR-Connector（384px、2段階生成、外部の事前学習済みLM不使用） | 16 | 11 | 22.35 | 21.86 | 48.03 | 74.00 | 15.11 | 16.98 | 22.26 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | CLIP ViT-B/32画像encoder凍結＋ランダム初期化GPT-2・縮小cross-attention（384px、train画像検索k=4） | 8 | 6 | 26.90 | 24.41 | 51.26 | 89.51 | 17.98 | 9.40 | 13.68 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | CLIP ViT-B/32画像encoder凍結＋ランダム初期化GPT-2・ViP（検索文はスクラッチembedding、k=4、384px） | 13 | 8 | 27.35 | 24.91 | 52.06 | 90.23 | 18.15 | 8.96 | 13.14 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | CLIP ViT-B/16画像encoder凍結＋ランダム初期化OPT-125M・query connector（32 queries、384px、事前学習LM不使用） | 15 | 10 | 27.13 | 24.26 | 51.61 | 86.65 | 17.33 | 12.81 | 18.06 |
| F / f 384 clip backbone frozen coca caption contrastive | CLIP ViT-B/16画像encoder凍結＋自作CoCa decoder（2＋2層、caption CE×2＋対照損失、384px・COCO固定語彙） | 15 | 15 | 29.14 | 25.18 | 53.03 | 96.22 | 18.52 | 9.09 | 13.34 |
| F / f 384 clip backbone frozen coca caption only | CLIP ViT-B/16画像encoder凍結＋自作CoCa decoder（2＋2層、caption CE×2のみ、384px・COCO固定語彙） | 17 | 12 | 28.44 | 25.22 | 52.74 | 94.10 | 18.42 | 9.00 | 13.24 |
| G / g 384 clip backbone frozen rfi keep070 trainable | CLIP ViT-B/16画像encoder凍結＋RFI系refinement学習＋A decoder（保持率0.7×3段、384px・COCO固定語彙） | 19 | 14 | 28.08 | 24.88 | 52.36 | 93.15 | 18.10 | 10.64 | 15.56 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | CLIP ViT-B/16画像encoder凍結＋自作連続拡散decoder（384px、COCO固定語彙、DDIM100、中間token投影なし、LR減衰patience 5） | 7 | 2 | 0.42 | 9.40 | 15.57 | 16.51 | 6.48 | 26.64 | 38.50 |
| H / h 384 clip backbone frozen diffusion head ddim100 | CLIP ViT-B/16画像encoder凍結＋自作連続拡散decoder（384px、COCO固定語彙、DDIM100、各stepでhead投影、LR減衰patience 5） | 21 | 19 | 11.00 | 17.53 | 42.43 | 46.35 | 11.19 | 14.72 | 20.86 |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | CLIP ViT-B/16画像encoder凍結＋自作連続拡散decoder（384px、COCO固定語彙、DDIM100、各stepでhead投影、LR減衰patience 2） | 25 | 25 | 14.63 | 18.92 | 45.14 | 53.76 | 12.56 | 10.68 | 14.40 |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | CLIP ViT-B/16画像encoder凍結＋自作masked diffusion decoder（384px、COCO固定語彙、16 passes、shift 1/3、LR減衰patience 2） | 27 | 27 | 24.81 | 22.06 | 50.53 | 79.13 | 15.74 | 12.23 | 16.46 |

### ② val 精度の epoch 推移

![val CIDEr-D](results/curves/validation_cider_d.png)

![val BLEU-4](results/curves/validation_bleu4.png)

黒い星はval CIDEr-Dで選択したcheckpointのepochを示す。破線は学習中の条件。

### ③ 結果の考察

<!-- CAPTION_DISCUSSION_START -->
- 最高CIDEr-DはAのCLIP非凍結102.56。CLIP凍結ではA 96.80、F対照損失あり96.22／なし94.10、G 93.15、D 90.23、D0 89.51、B 88.18、E 86.65、I 79.13、C 74.00、H 53.76（D・D0は別の画像backbone）。
- Fは対照損失追加でCIDEr-Dが2.12上昇。GはAより3.65低く、token削減と精度低下の両方を確認した。DはD0を小幅に改善。EはBよりCIDEr-Dが低い一方、BLEU-4・SPICEは小幅に高く、指標によって優劣が異なる。
- IはHよりCIDEr-Dが25.37高く、固定サンプルの構文も改善したが、誤物体言及はHより多い。Web画像では各方式に主体の誤認があり、文法〇でも内容が正しいとは限らない。

<details>
<summary>詳細考察：Aの事前学習・凍結条件の比較</summary>

- **CLIPでは非凍結条件の方がtest精度は高い。** 同じtest全5,000画像で、非凍結はCIDEr-D 102.56・BLEU-4 31.38、凍結は96.80・28.88となり、非凍結がそれぞれ5.76・2.50上回った。METEOR・ROUGE-L・SPICEも非凍結が高い。val最良CIDEr-Dの差は0.66にとどまるが、testでは同等の精度とはならなかった。
- **CLIPの凍結条件は物体のhallucinationも多い。** CHAIR_iは凍結8.01%に対して非凍結5.93%、CHAIR_sは11.80%に対して8.60%。誤物体言及は凍結647 / 8,080件、非凍結464 / 7,830件で、誤物体言及を含む文は590 / 5,000件と430 / 5,000件だった。CHAIRは個数・動作・関係の誤りすべてを測る指標ではない。
- **CLIPの両条件とも最良checkpointは早期に得られ、その後は過学習の傾向がある。** 非凍結はepoch 5のval CIDEr-D 105.24からepoch 100で88.70へ、凍結はepoch 12の104.58からepoch 32で94.27へ低下した。凍結は20 epochs改善せずearly stoppingした。test表は両条件ともval最良checkpointを使うが、非凍結100 epochs・凍結32 epochsと学習量・停止規則は異なる。
- **CLIPの固定6例の優劣は画像によって異なる。** 520482では凍結が複数の鳥とcageを記述し、非凍結の単数の鳥・fenceという誤りを改善した。一方、142346では凍結が子供への言及を落としている。249131では両条件とも機内の食事トレーを正しく説明できず、凍結はperson・laptopも生成した。少数例だけで全体の誤り率は判断しない。
- **CLIPのWeb画像でも説明の誤りが残る。** 自転車の画像は両条件とも場面を捉える一方、猫の画像では凍結が写っていないcouchを言及した。COCOの80物体クラス外のキノコ画像では、非凍結が`a small white <unk> ...`、凍結が`a black and white photo of a person in a <unk>.`と生成し、いずれも主体を適切に説明できなかった。`<unk>`は学習時の語彙外単語の置換tokenであり、未知物体の検出や不確かさの校正を意味しない。
- **凍結ViT-B/16ではCLIP事前学習がImageNet-1k事前学習を上回った。** ImageNet凍結のtestはCIDEr-D 83.37・BLEU-4 25.76で、CLIP凍結の96.80・28.88より13.43・3.13低い。CHAIR_iも13.23%対8.01%、CHAIR_sも18.54%対11.80%と誤物体言及が増えた。共通split・同じdecoder・実効batch 32で比較しているが、入力LayerNorm・patch projection bias・RGB正規化、micro-batch（ImageNet 4／CLIP 32）や最適化過程も異なるため、差のすべてを事前学習データだけへ帰属させない。
- **ImageNet凍結でも初期から一定のcaption精度が得られる。** val CIDEr-Dはepoch 1で74.96、最良のepoch 10で89.60、終了epoch 30で80.21。CLIP凍結のepoch 1は87.84だった。ImageNet特徴からもCOCOの画像・文対応を学習できているが、この結果だけで事前学習・split・実装に関するすべてのデータリークを否定することはできない。ImageNet条件もpatience 20でearly stoppingし、最終比較にはepoch 10を使う。
- **ImageNet凍結条件の予測には、場面・主体の取り違えがある。** 固定testの321195ではparking meterを捉える一方、68864ではテレビを見る集団をwoman・child on her lapと誤記述した。Webの自転車は説明できるが、猫では写っていないchairを言及し、キノコはwhite and blue birdと誤認した。ImageNet事前学習への置換でも、COCO固定語彙captionerの未知主体への一般化が保証されるわけではない。
- **ImageNetでも非凍結で精度が改善した。** 凍結に対してtest CIDEr-Dは83.37から90.01（+6.64）、BLEU-4は25.76から27.78（+2.03）、SPICEは16.52から17.77へ改善した。CHAIR_iは13.23%から9.32%、CHAIR_sは18.54%から13.34%へ低下した。ただしCLIP非凍結のCIDEr-D 102.56には届かず、backboneの更新だけで事前学習条件の差は解消していない。
- **ImageNet非凍結も早期のcheckpointが最良だった。** val CIDEr-Dはepoch 5で93.28、終了epoch 25で75.93。20 epochs改善せず停止したため、test・サンプル予測にはepoch 5を使用する。固定testでは列車の場面を記述できる一方、321195のparking meterへの言及が失われるなど、非凍結がすべての画像で優れるわけではない。Webの猫はfloorと説明できたが、キノコは複数の`<unk>`を含む文となり、固定語彙captionerの未知主体への限界は残る。

</details>

<details>
<summary>詳細考察：Bのスクラッチ学習とAとの比較</summary>

- **CLIP凍結を共通にしても、BはAを上回らなかった。** test CIDEr-DはB 88.18／A 96.80、BLEU-4は26.61／28.88。CHAIR_iは11.69%／8.01%、CHAIR_sは16.80%／11.80%で、Bの誤物体言及が多い。BはOPT-125Mの構造をランダム初期化しており、事前学習済み言語モデルの効果を測った結果ではない。学習parameter数（B約127.6M／A約6.9M）、tokenizer、生成上限（77／40）、停止規則も異なり、接続方式だけの比較とはしない。
- **Bのvalは改善後に横ばいとなり、語彙拡張だけでは未知主体を説明できなかった。** val CIDEr-Dはepoch 1の77.28からepoch 6の93.16へ改善し、最良epoch 8は93.35、終了epoch 11は93.27。min_delta 0.005を超える改善が5 epochsなく停止した。固定testでは集団・列車の場面を記述する一方、249131をlaptopと誤認した。Web画像でも猫の背景に別の猫を追加し、キノコをfire hydrantと誤認している。固定語彙の`<unk>`が出ないことは、未知物体を正しく認識・命名できることを意味しない。

</details>

<details>
<summary>詳細考察：Cの修正学習とBとの比較</summary>

- **今回のCはBより精度が低く、誤物体言及も増えた。** test CIDEr-Dは88.18→74.00（約14.2低下）、BLEU-4は26.61→22.35、SPICEは17.12→15.11。CHAIR_iは11.69%→16.98%、CHAIR_sは16.80%→22.26%。初期文生成と修正でLMを共有して更新する構成であり、Cを学習する間に初期文生成側のLMも変わる。原論文のteacherによる参照文改変ではなく、Bのtrain内予測を修正用初期文に使ったCOCO-only条件なので、原手法一般の優劣とは解釈しない。
- **Bの重みを引き継いでも、同等以上の精度には回復しなかった。** Cのval CIDEr-Dは追加epoch 1で45.75、最良の11で79.50、終了16で76.39。初期値はBのepoch 8（val 93.35）で、新設SeR-Connectorと共有LMを学習した。表のCの学習epoch 16はStage 2の追加分であり、Bの学習やtrain初期文生成の計算量は含まない。固定testでは249131でfoodへ言及した一方、存在しないlaptopも残り、68864でもlaptopを追加した。Webの猫には写っていないchair・mirrorを追加し、キノコはBと同様にfire hydrantと誤認した。文章が具体的になることと、視覚的に正確になることは同じではない。

</details>

<details>
<summary>詳細考察：D0の画像検索とBとの比較</summary>

- **D0はBを小幅に上回り、誤物体言及が減った。** test CIDEr-DはB 88.18／D0 89.51、BLEU-4は26.61／26.90、SPICEは17.12／17.98。CHAIR_iは11.69%／9.40%、CHAIR_sは16.80%／13.68%。ただしD0はCLIP ViT-B/32＋GPT-2＋縮小cross-attention、BはCLIP ViT-B/16＋OPT＋visual prefixで、画像encoder・decoder・接続方式も異なる。検索なしの同一構造との対照は未実施のため、検索自体の改善量は未確定。
- **文脈を捉えた例がある一方、主体の誤認や反復が残る。** 固定test 68864ではprojection screenを見る集団を記述したが、249131ではman・computerを追加し、308894ではgrassを反復した。Webの猫・自転車は場面に沿う文を生成した一方、キノコはelephantと誤認した。train画像に似た例のcaptionを参照できても、未知主体を正しく命名できるとは限らない。
- **最良checkpointとearly stoppingの改善判定は区別する。** val CIDEr-Dの厳密な最大はepoch 6の93.96。min_delta 0.005（表示値で0.5点）を超える改善はepoch 3の93.73が最後で、epoch 8にpatience 5で停止した。testとサンプルは最大値を記録したepoch 6を使用する。

</details>

<details>
<summary>詳細考察：DのViP追加とD0との比較</summary>

- **今回のDはD0を小幅に上回った。** test CIDEr-DはD0 89.51／D 90.23、BLEU-4は26.90／27.35、SPICEは17.98／18.15。CHAIR_iは9.40%／8.96%、CHAIR_sは13.68%／13.14%。画像encoder・検索索引・decoder構造・初期seedは共通で、Dには検索文のembedding平均・学習可能な射影とViPを追加した。原ViPCapの事前学習済みCLIP text特徴は使用しない。D0は8 epochs中の6、Dは13 epochs中の8を選択しており、学習量は同一ではない。単一seedの小差なので、安定した優位性はまだ確認できていない。
- **指標の改善は、未知主体への頑健性や文法を保証しない。** val CIDEr-Dはepoch 1で88.83、最良8で95.71、終了13で88.65。固定test 249131ではD0のcomputerからfoodへの記述に変わったが、他の画像でも正解するとは限らない。Webの自転車は場面を記述する一方、猫にはmirrorを追加した。キノコでは形容詞や不完全な語を反復し、完成した英語表現にならなかったため文法×と判定した。

</details>

<details>
<summary>詳細考察：Eのquery圧縮とBとの比較</summary>

- **32 queriesへの圧縮で、指標ごとの優劣が分かれた。** test CIDEr-DはB 88.18／E 86.65、BLEU-4は26.61／27.13、SPICEは17.12／17.33。CHAIR_iは11.69%／12.81%、CHAIR_sは16.80%／18.06%で、Eの誤物体言及が多い。画像encoder・OPT・語彙・実効batch 32は共通だが、Bは576 patch tokens＋MLP、Eは32 queries＋4層query connector。学習parameter数も約127.60M／129.85Mで異なるため、圧縮率だけの効果とはしない。
- **短いprefixで学習を実行できたが、自然な文章や正しい主体記述は保証されない。** Eのval CIDEr-Dはepoch 1で73.98、最良10で91.30、終了15で87.98。学習1 epochは約11.6〜12.7分（評価時間を除く）で、micro-batch 16を使用した。Bとはmicro-batchと並行処理の状況も異なるため、速度差をquery圧縮だけへ帰属させない。固定test 142346ではhillが反復し、249131はlaptopと記述した。Webの自転車はmotorcycle、キノコはbreadと誤認した。文法〇は名詞句としての構文成立を示し、反復の自然さや画像内容との一致を保証しない。

</details>
<details>
<summary>詳細考察：FのCoCa系decoderと対照損失</summary>

- **FはAのCLIP凍結と近いCIDEr-Dとなった。** test CIDEr-DはF 96.22／A 96.80、BLEU-4は29.14／28.88、SPICEは18.52／18.96。CHAIR_iは9.09%／8.01%、CHAIR_sは13.34%／11.80%で、Fの誤物体言及がやや多い。decoderの分割・pooling・損失が同時に異なるため、Aとの差を対照損失だけの効果とは解釈しない。同一構造のcaption-only条件はCIDEr-D 94.10・BLEU-4 28.44・SPICE 18.42で、対照損失併用はそれぞれ+2.12・+0.69・+0.10。ただしCHAIR_iは9.00%→9.09%、CHAIR_sは13.24%→13.34%と改善しておらず、単一seedでの結果である。
- **最終比較には対照損失ありはepoch 15、caption-onlyはepoch 12を使用する。** caption-onlyは17 epochsで停止した。 val CIDEr-Dの最大はepoch 15の101.76。early stoppingでmin_delta 0.005を超える改善を記録した最後のepochは10（101.46）であり、その後5 epochs改善せず停止した。停止判定とは別に、厳密なval最大のcheckpointを選択している。
- **場面を捉えても、主体・物体の誤認が残る。** 固定testでは鳥・列車・スキーの場面を記述する一方、249131にcomputerを追加した。Webの自転車は記述できたが、キノコはhatをかぶったmanと誤認した。9例の文法判定はすべて〇だが、内容の正しさを示すものではない。

</details>
<details>
<summary>詳細考察：Gのvisual token refinement</summary>

- **token数を削減できたが、Aより精度が低下した。** Aと同じ凍結CLIP ViT-B/16・caption decoderを使い、画像encoder内の3段階のrefinementでtoken列を577→407→288→205へ短縮した。test CIDEr-DはA 96.80／G 93.15（−3.65）、BLEU-4は28.88／28.08、SPICEは18.96／18.10。CHAIR_iは8.01%／10.64%、CHAIR_sは11.80%／15.56%で、Gの誤物体言及が多かった。重要度推定器の弱教師あり事前学習を省いた派生実装であり、原論文の性能を否定する結果ではない。
- **val最良はepoch 14、停止は19。** val CIDEr-D 99.83のcheckpointをtest・サンプル予測に使用する。token数は減る一方、refinementへの勾配を伝えるため凍結ViTの後続blockでも逆伝播が必要となる。Aと同条件の速度計測は未実施で、token削減のみから学習・生成の高速化を結論づけない。
- **文法が成立しても、誤認と反復が残る。** 固定testでは列車・テレビの場面を捉えるが、249131はman・chairと誤認しcoffee cupを反復した。Webの猫にはbackpackを追加し、キノコはperson holding a plantと誤認した。文法判定〇は主体や関係の正しさを保証しない。

</details>
<details>
<summary>詳細考察：Hの連続拡散と学習率減衰</summary>

- **Hの採用結果はhead投影＋LR減衰patience 2。** test全5,000画像のCIDEr-Dは53.76・BLEU-4 14.63・SPICE 12.56。head投影・減衰patience 5の46.35・11.00・11.19より改善し、CHAIR_iも14.72%→10.68%、CHAIR_sも20.86%→14.40%へ低下した。ただしAのCLIP凍結（CIDEr-D 96.80）など既存方式との差は大きい。
- **減衰後にもval精度が改善した。** 基準条件とepoch 10までのvalは一致し、その後に学習率が分かれた。比較条件はepoch 10・14・19・23で学習率が半減し、val CIDEr-Dはepoch 10の47.81から25の56.37へ改善した。25 epochsで停止し、valの厳密な最大を記録したepoch 25をtest・サンプルに使用する。改善判定の閾値0.5点に対し、epoch 20→25の差は約0.44点で停止したが、この事実だけでは学習延長による大幅改善を予測できない。
- **指標の改善後も文章生成の問題は残る。** 固定testでは冠詞・前置詞の重複、trainやcarの反復、不完全な構文が見られる。Webの自転車にはbike・roadと言及するが、猫の説明は未完成、キノコはhorseと誤認する。許容したcaptionの名詞句に対する文法〇も、反復の自然さ・画像内容の正しさを保証しない。これは原DiffCapの完全再現ではなく、小型COCO-only派生実装の結果である。

</details>
<details>
<summary>詳細考察：Iのmasked diffusionとHとの比較</summary>

- **IはHより文章指標が改善したが、誤物体言及は減っていない。** test全5,000画像でCIDEr-DはH最良53.76→I 79.13（+25.37）、BLEU-4は14.63→24.81（+10.17）、SPICEは12.56→15.74。一方、CHAIR_iは10.68%→12.23%、CHAIR_sは14.40%→16.46%に上昇した。AのCLIP凍結（CIDEr-D 96.80）には届いていない。画像encoder・split・語彙・学習率設定はH最良条件と共通だが、loss・attention mask・timestep入力・parameter数も異なるため、差を連続／離散表現だけの効果とはしない。
- **27 epochsで終了し、epoch 27を最終評価に使用した。** val CIDEr-Dはepoch 1の20.15から22の82.64へ改善し、厳密な最大は27の82.66。epoch 22からの改善は約0.02点で、停止判定の閾値0.5点には届かずpatience 5で停止した。epoch 25の評価後に学習率が3e-4→1.5e-4へ減衰し、26〜27は低い学習率で更新している。16 passesという設定だけを根拠に他方式より高速とは判断せず、同条件の生成速度比較は未実施とする。
- **固定testの英文構造は改善したが、内容の誤り・反復は残る。** 6例はいずれもcaptionとして文法〇。列車・スキーを記述する一方、テレビを見る集団をテーブルにつく人々と記述し、249131ではlaptopを誤って言及・反復した。Webの自転車はbike・roadと記述できるが、キノコはcowと誤認し、猫の文ではlaying／lyingの誤用がある。これは大規模な事前学習済みLaViDaを使った結果ではなく、画像encoder以外をスクラッチ学習した小型派生実装の結果である。

</details>
<!-- CAPTION_DISCUSSION_END -->

### ④ test 画像と各モデルの予測文

文法正誤は生成文ごとの定性判定で、画像との一致・意味の妥当性は評価しない。captionの名詞句・分詞句は許容し、文頭の大文字・終止符の有無は問わない。明確な文法誤りや`<unk>`を含む未完成の英語表現を×とする。〇は表現の自然さを保証しない。

#### image_id=520482

![test image 520482](results/samples/520482.jpg)

参照文の例: Two birds who are looking out of the cage they are in.

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone frozen | a couple of birds are standing in a cage | 〇 |
| A / a 384 clip backbone trainable | a bird that is standing in a fence. | 〇 |
| A / a 384 imagenet1k backbone frozen | a bird is standing on a fence near a fence. | 〇 |
| A / a 384 imagenet1k backbone trainable | a bird standing on top of a fence. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A group of birds standing on top of a fence. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | Two large black and white birds standing next to each other. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A bird standing on top of a wire fence. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A bird standing in front of a wire fence. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A crane standing on a fence with birds nearby. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a couple of birds standing next to each other. | 〇 |
| F / f 384 clip backbone frozen coca caption only | two birds are standing behind a wire fence. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a bird standing on a wire fence next to a cage. | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | three graze the pen that are hay pen tree | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a view of a a person a a tree. | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a couple of of a of a feeder. | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a bird standing on top of a fence. | 〇 |

#### image_id=68864

![test image 68864](results/samples/68864.jpg)

参照文の例: A group of people sitting next to each other in front of a TV.

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone frozen | a classroom with students and kids watching tv | 〇 |
| A / a 384 clip backbone trainable | a group of people sitting in front of a tv. | 〇 |
| A / a 384 imagenet1k backbone frozen | a woman sitting at a table with a child on her lap. | 〇 |
| A / a 384 imagenet1k backbone trainable | a woman is sitting in front of a woman in a room. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A group of children watching a video game system. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A group of children sitting around a table with a laptop. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A group of people sitting in a room watching a projection screen. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A group of people watching a projection screen tv. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A group of children are sitting in front of a TV. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a group of children playing a video game. | 〇 |
| F / f 384 clip backbone frozen coca caption only | a group of children watching a television screen. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a group of children watching a tv screen. | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | four people two people hold wii phones glasses phones other | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a group of people at a a video a. | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a group of people in a a wooden room. | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a group of people sitting at a table. | 〇 |

#### image_id=308894

![test image 308894](results/samples/308894.jpg)

参照文の例: A large long train on a steel track.

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone frozen | a yellow and blue train is coming down the tracks. | 〇 |
| A / a 384 clip backbone trainable | a yellow and black train is coming down the tracks. | 〇 |
| A / a 384 imagenet1k backbone frozen | a train is traveling down the tracks near a building. | 〇 |
| A / a 384 imagenet1k backbone trainable | a train traveling down a track next to a platform. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A train on a track near a train station. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A train traveling down tracks near a train track. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A yellow train traveling down train tracks next to a grass covered in grass. | × |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A yellow train is parked on the tracks. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A train traveling down a track next to a lush green forest. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a train is coming down the tracks near a grassy field. | 〇 |
| F / f 384 clip backbone frozen coca caption only | a train is stopped at a train station. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a train traveling down tracks next to a loading platform. | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | two are that there line traveling passengers bright town | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a large train down train train tracks tracks | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a train train train train down a track | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a train that is sitting on the tracks. | 〇 |

#### image_id=142346

![test image 142346](results/samples/142346.jpg)

参照文の例: An adult skier towing a small child by a ski pole.

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone frozen | a man skiing down a snow covered ski slope. | 〇 |
| A / a 384 clip backbone trainable | a man and child are skiing down a snowy slope. | 〇 |
| A / a 384 imagenet1k backbone frozen | a man on skis in the snow on a sunny day. | 〇 |
| A / a 384 imagenet1k backbone trainable | a group of people skiing down a slope. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A group of people on a snow covered slope. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A group of people on skis in the snow. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A group of people on skis on a snowy day. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A group of people riding skis down a snow covered slope. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | Three people are skiing down a hill covered hill. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a couple of people riding skis down a snow covered slope. | 〇 |
| F / f 384 clip backbone frozen coca caption only | two people skiing down a snow covered slope. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a man riding skis down a snow covered slope. | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | three skiers people flying skis skiers skies while run run sky other | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a couple of is standing on ski skis. | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a couple of is down a ski hill. | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | three people on skis on a snowy surface. | 〇 |

#### image_id=321195

![test image 321195](results/samples/321195.jpg)

参照文の例: A car parked in a metered parking spot.

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone frozen | a car is parked in front of a parking lot. | 〇 |
| A / a 384 clip backbone trainable | a car is parked in front of a parking lot. | 〇 |
| A / a 384 imagenet1k backbone frozen | a car parked in front of a parking meter. | 〇 |
| A / a 384 imagenet1k backbone trainable | a car parked in front of a car parked in front of a tree. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A car parked next to a parking lot. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A car is parked in front of a building. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A car is parked at the curb near a fence. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A car parked on the side of a road. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A row of cars parked in front of a building. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a car parked on the side of the road. | 〇 |
| F / f 384 clip backbone frozen coca caption only | a black car parked in a parking lot. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a car with a car parked in front of it | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | graffiti pedestrians trucks vehicles vehicles parked moving red vehicles. | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a red blue car parked across a road. a | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a large car car parked on a red lot. | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a police car parked next to a car. | 〇 |

#### image_id=249131

![test image 249131](results/samples/249131.jpg)

参照文の例: A tray with two beverages, food and jam and/or jelly. 

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone frozen | a person sitting at a table next to a laptop. | 〇 |
| A / a 384 clip backbone trainable | a couple of food sitting on a train. | × |
| A / a 384 imagenet1k backbone frozen | a coffee mug sitting on a counter top. | 〇 |
| A / a 384 imagenet1k backbone trainable | a person sitting in front of a laptop computer. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A laptop computer sitting on top of a table. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A table with a laptop computer and a plate of food. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A man holding a cup of coffee and a computer. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A person sitting at a counter with a plate of food. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A laptop computer sitting on top of a counter. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a computer sitting on a desk with a plate of food and a cup of coffee. | 〇 |
| F / f 384 clip backbone frozen coca caption only | a person sitting in a chair in a room. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a man sitting in a chair with a coffee cup and a coffee cup. | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | someone is that are at plates at table there plates computers table | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a view of a laptop a table a a | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a person of a laptop a table on a laptop computer. | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a laptop sitting on a table with a laptop. | 〇 |

#### Web画像の予測例（参照文なし）

COCO・Flickr30kの公開後に撮影されたCC0写真。全ベンチマークでの未収録は未確認。 参照文や画像内容との一致を測る指標は付けず、生成文と文法判定を掲載する。

##### Web画像1

![Web画像1](results/web_samples/cat_2025.jpg)

[出典](https://commons.wikimedia.org/wiki/File:Domesticated_indoor_cat_outside.jpg)：Davixonavis、2025-08-21撮影、[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。配布元の縮小画像を使用。

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone trainable | a cat standing on the floor in a house. | 〇 |
| A / a 384 clip backbone frozen | a cat sitting on a couch next to a door. | 〇 |
| A / a 384 imagenet1k backbone frozen | a cat is standing on a chair in the sun | 〇 |
| A / a 384 imagenet1k backbone trainable | a cat is sitting on the floor in a house. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A cat is standing on the sidewalk with a cat in the background. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A cat sitting on a chair in front of a mirror. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A cat standing on a floor next to a door. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A cat standing on the floor in front of a mirror. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A cat sitting on top of a rug next to a window. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a cat is standing on a rug by a sign. | 〇 |
| F / f 384 clip backbone frozen coca caption only | a cat standing on a floor next to a building. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a cat with a backpack on its back and sitting on a carpet. | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | grey cat its eyes silver cat cat looks one | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a cat cat is on standing on a sidewalk. | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a cat cat on on top of a | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a cat laying on top of a bench. | × |

##### Web画像2

![Web画像2](results/web_samples/bicycle_2024.jpg)

[出典](https://commons.wikimedia.org/wiki/File:Lonely_man_on_a_bicycle.jpg)：Altitonantis、2024-11-16撮影、[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。配布元の縮小画像を使用。

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone trainable | a man riding a bike down a street. | 〇 |
| A / a 384 clip backbone frozen | a man riding a bike down a road with trees in the background. | 〇 |
| A / a 384 imagenet1k backbone frozen | a man riding a bike down a road. | 〇 |
| A / a 384 imagenet1k backbone trainable | a man riding a bike down a road. | 〇 |
| B / b 384 clip backbone frozen opt125m scratch trainable | A man riding a bike down a road. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A man riding a bike on the back of a road. | 〇 |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A man riding a bike down a street. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A man riding a bike down a street. | 〇 |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A man riding a motorcycle down a road next to trees. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a man riding a bike down a street. | 〇 |
| F / f 384 clip backbone frozen coca caption only | a man riding a bike down a road next to trees. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a man riding a bike down a street. | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | someone man riding through motor motor road night light blue | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a man riding down on sidewalk on street down a | × |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a man riding down a bike on a road. | 〇 |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a man riding a bike going down the road. | 〇 |

##### Web画像3：COCOの80物体クラス外の被写体

![Web画像3：COCOの80物体クラス外の被写体](results/web_samples/mushroom_2025.jpg)

[出典](https://commons.wikimedia.org/wiki/File:Fresh_shielding_mushroom.jpg)：R-paths、2025-06-17撮影、[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。配布元の縮小画像を使用。

主体のキノコはCOCOの80物体クラスに含まれず、目視では対象クラスの物体も見当たらない。物体クラス外であることは、caption中の単語や事前学習でも未知であることを意味しない。

| モデル・run | 予測文 | 文法正誤 |
|---|---|:---:|
| A / a 384 clip backbone trainable | a small white &lt;unk&gt; is in the middle of a field. | × |
| A / a 384 clip backbone frozen | a black and white photo of a person in a &lt;unk&gt;. | × |
| A / a 384 imagenet1k backbone frozen | a white and blue bird is in the middle of a patch of dirt. | 〇 |
| A / a 384 imagenet1k backbone trainable | a &lt;unk&gt; &lt;unk&gt; &lt;unk&gt; with a &lt;unk&gt; in the background. | × |
| B / b 384 clip backbone frozen opt125m scratch trainable | A yellow and white fire hydrant sitting on a lush green field. | 〇 |
| C / c 384 clip backbone frozen opt125m scratch ser trainable | A a red and white fire hydrant with a black and red ribbon on top. | × |
| D0 / d0 384 clip backbone frozen gpt2 scratch retrieval trainable | A lone elephant stands in the grass near the bushes. | 〇 |
| D / d 384 clip backbone frozen gpt2 scratch vip trainable | A small, old looking down at a small, old, old, old, old, old, old, brownish and whiteish brownish brownish brownish brownish brownish brownish brownish brownish brownish brownish brownish brownish, whiteish brownishapeish brownish, white, white and whiteish brown. | × |
| E / e 384 clip backbone frozen opt125m scratch query32 trainable | A large piece of bread sitting on top of a dirt field. | 〇 |
| F / f 384 clip backbone frozen coca caption contrastive | a man in a hat is kneeling down in the field. | 〇 |
| F / f 384 clip backbone frozen coca caption only | a man is standing in the grass with a large tree. | 〇 |
| G / g 384 clip backbone frozen rfi keep070 trainable | a close up of a person holding a plant | 〇 |
| H / h 384 clip backbone frozen continuous diffusion ddim100 | there are playing branches rocks field field colored one | × |
| H / h 384 clip backbone frozen diffusion head ddim100 | a dog growing with a pile of a field. | 〇 |
| H / h 384 clip backbone frozen diffusion head ddim100 lrplateau p2 | a horse up in a field of a. | × |
| I / i 384 clip backbone frozen masked diffusion16 shift0333 lrplateau p2 | a small cow standing in a grassy field. | 〇 |
<!-- CAPTION_RESULTS_END -->

## 付録

<details>
<summary>B: 小型LM＋visual prefixの実装</summary>

画像patch特徴を4層MLP＋GELUでLMの入力embedding次元へ変換し、`[visual prefix, BOS, caption]`としてdecoder-only LMへ渡す。[参考論文のAppendix I.1](https://arxiv.org/html/2508.21451v2)は4層MLP、接続部のみの事前学習、その後の接続部＋LMのfine-tuningを記載する。本実装は構造を参考にしたCOCO用の派生実装であり、外部alignmentデータによる事前学習やCのself-refinementは含めない。

| 部分 | 実装・設定 |
|---|---|
| 完成モデル | [VisualPrefixCaptioner](../lib_common/captioning/models/visual_prefix_captioner.py)。`--model B`または`--model visual_prefix_captioner` |
| 画像encoder | 既存のtimm backbone blockを共用。初期候補はAと同じCLIP ViT-B/16・384入力。凍結／非凍結を選択可能 |
| Projector | [MLPProjector](../lib_common/captioning/models/blocks/encoder/mlp_projector.py)。層数・中間幅を指定可能。既定は4層、GELU、LM入力幅と同じ中間幅 |
| LM | `AutoModelForCausalLM`で指定名を構築。`facebook/opt-125m`の構造をランダム初期化し、重みは取得しない（`--no-pretrained-lm`）。個別学習率を指定可能 |
| Tokenizer | LMと同じ標準tokenizerを使用し、COCO語彙の頻度制限をしない。OPTのBOSとEOSが同じIDでも、captionの末尾EOSを学習・復元する |
| Loss | 共通cross-entropy wrapperを使用。visual prefixとBOSを教師対象にせず、captionの次tokenとEOSを学習。paddingはtokenizerのPAD IDで除外 |
| 生成 | 画像prefixとBOSだけから標準LMの`generate`を呼び、greedy・KV cacheで生成する。参照captionは渡さない |
| 学習・保存 | Aと同じDataset／DataLoader・trainer・評価・checkpoint処理を使用。凍結済みの再構築可能な事前学習重みは保存を重複させず、random初期化や追加tokenの重みは保持する |

LMとprojectorをともにランダム初期化し、CLIPの画像特徴からcaption生成を学習する。原論文の事前学習済みLMを使う条件とは異なる。今回の比較条件はCLIP画像encoder凍結・384px、OPT-125Mと4層projectorを学習する。OPTのtokenizer全語彙を利用し、最大77 tokens、実効batch 32（micro-batch 4）、projector／LMとも学習率3e-4。FP32重み・AdamW状態を保持してBF16 autocastで演算し、val CIDEr-Dのearly stoppingはpatience 5・min_delta 0.005とする。小さなrandom OPTによるCPUテストでは、prefixのloss除外、凍結LMを通したprojectorへの勾配、標準生成、共通epoch処理とcheckpoint復元を確認した。

実行例（共通CLI）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model B --name b_384_clip_backbone_frozen_opt125m_scratch_trainable \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone \
  --lm-name facebook/opt-125m --no-pretrained-lm --train-lm --lm-lr 3e-4 \
  --tokenizer hf --tokenizer-name facebook/opt-125m \
  --image-size 384 --max-length 77 --projector-depth 4 --final-test
```

LMも固定する場合は`--freeze-lm`。その場合もprojectorは学習する。実行時のVRAM上限・batch・worker数は使用可能なリソースに合わせて明示する。学習の開始条件・段階数は着手時に決める。

</details>

<details>
<summary>C: Multimodal self-refinementの実装</summary>

[MM-SeRの§4・§5.1とFigure 5](https://arxiv.org/html/2508.21451)を参考に、Bと同じ画像encoder・LMを共有する2段階captionerを実装した。初期captionで示された対象を手掛かりに、多層の画像特徴をSeR-Connectorで結合して修正文を生成する。

| 部分 | 実装・設定 |
|---|---|
| 完成モデル | [SelfRefiningCaptioner](../lib_common/captioning/models/self_refining_captioner.py)。`--model C`または`--model self_refining_captioner` |
| 多層特徴 | 既存timm backbone blockの`forward_multilevel`を使用。1回のencoder実行から、B用の最終層特徴と修正用の中間層特徴を取得 |
| SeR-Connector | [SeRConnector](../lib_common/captioning/models/blocks/encoder/ser_connector.py)。同じpatch位置の多層特徴をchannel方向に連結し、MLP・位置embedding・初期captionのLM embeddingと双方向self-attentionで結合。画像位置の出力をLM次元へ射影 |
| 学習時の系列 | `[修正用visual prefix, pseudo-initial caption, BOS, 正解caption]`。画像・初期文・BOS・PADはloss対象から除外し、正解captionの次tokenとEOSだけを共通lossで学習 |
| 推論時の系列 | Bのprojectorと共有LMで初期文を生成し、その初期文と多層特徴から修正文を生成。val/testの参照文や外部の正解初期文は入力しない。両生成passで標準LMのKV cacheを使用 |
| Stage 2の初期値 | `--init-checkpoint`で互換なB checkpointのencoder・初期projector・LMを復元。optimizerとepochは引き継がない。学習再開はC checkpointへの`--resume`で区別 |
| 更新範囲 | 初期projectorは固定。SeR-Connectorと、更新を指定したLM・画像encoderを学習。Bで適応したLMは凍結時もCのcheckpointに保持し、元のpretrained LMへの置換を防ぐ |

本実装はViT-B用の派生構成。既定の画像層はzero-based `[5, 8, 11]`、connectorは幅768・2層・8 headsで、層番号・幅・深さ・head数を変更できる。原論文のViT-Lの層選択・モデル規模と同一条件とはしない。基本のLM・tokenizer・学習／評価基盤はBと共用する。今回の初期値はBのCOCO学習済み重みであり、公開の事前学習済みLMは使用しない。画像encoderと初期projectorを固定し、新設SeR-Connector（学習率3e-4）と共有LM（3e-5）を更新する。実効batch 32、384px、最大77 tokens、FP32重み＋BF16演算、毎epoch val評価・patience 5、testは5 epochsごととする。

**修正用の学習データ**はtrainの各caption annotationに対応する初期文をJSONで与える。原論文はGPT-4o-miniで物体・属性・関係に小さな変更を加える。teacherや規則による生成方法は`source`に記録し、原条件との差分として扱う。今回のCは、COCOでスクラッチ学習したBのepoch 8 checkpointで共通train 20,000画像から生成した初期文を使用する。同じ画像の全caption annotationへ初期文を対応付け、100,054ペアを作る。B自身のtrain内予測であることを記録し、GPTによる参照文の改変は行わない。モデル内で正解captionを自動的に初期文へ流用するfallbackは設けない。

| JSONのfield | 内容・検証 |
|---|---|
| `schema_version` | `1` |
| `split_set` | exp10101の共通set identity。モデルmetadataと同じ`name`・`manifest_sha256`・train/val/testの`image_ids_sha256`を記載 |
| `source` | `method`必須。teacherを使う場合はモデル名・prompt条件など、初期文の生成元を記載 |
| `pairs` | `annotation_id`、`image_id`、`initial_caption`を持つ配列。共通train全100,054 caption分を1対1で指定 |

重複・不足・余分なannotation、異なる画像との対応、val/test画像の混入、空の初期文を拒否する。ペアファイルのSHA-256と生成元、B初期化checkpointのSHA-256はCのmetadataに保存する。val/test Datasetにはこのペアを渡さない。

実行例（初期文生成後にCを学習）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py prepare-refinement-pairs \
  --checkpoint vision_language/101_image_captioning/exp10104_arch_comparison/runs/b_384_clip_backbone_frozen_opt125m_scratch_trainable/best.pt \
  --output vision_language/101_image_captioning/exp10104_arch_comparison/runs/c_384_clip_backbone_frozen_opt125m_scratch_ser_trainable/refinement_pairs.json \
  --batch-size 4 --max-vram-gib 5 --cpu-threads 2 --image-workers 1

.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model C --name c_384_clip_backbone_frozen_opt125m_scratch_ser_trainable \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone \
  --lm-name facebook/opt-125m --no-pretrained-lm --train-lm --lm-lr 3e-5 --max-length 77 \
  --feature-layers 5 8 11 --connector-dim 768 --connector-heads 8 --connector-layers 2 \
  --init-checkpoint vision_language/101_image_captioning/exp10104_arch_comparison/runs/b_384_clip_backbone_frozen_opt125m_scratch_trainable/best.pt \
  --refinement-pairs vision_language/101_image_captioning/exp10104_arch_comparison/runs/c_384_clip_backbone_frozen_opt125m_scratch_ser_trainable/refinement_pairs.json \
  --batch-size 4 --max-vram-gib 5 --cpu-threads 2 --image-workers 1 \
  --early-stopping-patience 5 --test-every-epochs 5 --final-test
```

初期文は画像だけを入力して生成し、正解参照文を初期文として流用しない。val/testでは画像から2段階とも生成し、学習用ペアや参照文を入力しない。

</details>

<details>
<summary>D0: SmallCap系retrieval-augmented captionerの実装</summary>

[SmallCap（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/html/Ramos_SmallCap_Lightweight_Image_Captioning_Prompted_With_Retrieval_Augmentation_CVPR_2023_paper.html)・[著者実装](https://github.com/RitaRamo/smallcap)を参考に、検索・prompt・縮小cross-attentionを自作した。完成モデルは[RetrievalCaptioner](../lib_common/captioning/models/retrieval_captioner.py)。共通のDataset・Trainer・loss・評価処理を使用する。

| 項目 | 設定・動作 |
|---|---|
| 標準モデル | CLIP ViT-B/32の画像encoderのみ事前学習済み・凍結。GPT-2の構造・tokenizerを利用し、LM重みはランダム初期化。decoder全体と追加cross-attention・LayerNormを学習。CLIPテキストencoderは不使用 |
| 視覚特徴 | 1回のCLIP画像encoder実行からCLS/patch特徴と検索用のprojected image embeddingを取得。入力384×384、CLIPの位置embeddingを補間 |
| 検索 | 共通train 20,000画像のCLIP画像特徴を索引化し、cosine類似度で上位4画像を検索。各画像の最初のannotationのcaptionを1文ずつ採用。100,054 captionとの対応を保存し、学習時は同一image IDを検索対象から除外。val/testの画像・参照文は索引に含めない |
| Prompt | `Similar images show:`に検索captionを連結し、`This image shows `に続けて生成。各検索captionはGPT-2 tokenizerで最大25 token。`--retrieval-k 0`で検索なしの対照条件に切り替え |
| Cross-attention | GPT-2各層に画像特徴へのattentionを追加。query/key/valueの内部幅を元のhidden幅の1/4に縮小。標準GPT-2のself-attention・MLP・単語embeddingもスクラッチ学習 |
| 学習・生成 | native tokenizerの全語彙を使用。lossは正解captionの次tokenとEOSのみで計算し、検索prompt・PADは除外。生成は標準GPT-2のself-attention KV cacheを利用し、promptを除いたcaptionを返す |
| 索引の検証 | 共通split identity・annotation ID・image ID・captionの完全一致、CLIP/tokenizerの一致を確認。学習時は選択したsplit setとの一致も確認し、checkpointには索引pathとSHA-256を保存 |
| 保存容量 | 索引は複数runで共有し、checkpointへ複製しない。凍結したCLIP画像encoderのみcheckpointから省き、学習したGPT-2と新設層は保持。画像ごとに1本だけ保存する512次元FP16特徴は約19.5 MiBで、caption・token ID等のmetadataは別途加算 |

原論文の完全再現ではなく、画像backbone以外をスクラッチ学習する派生条件。画像間検索で類似train画像のcaptionを参照し、外部の事前学習済みLM・テキストencoderは使わない。共通20k split・384入力・最大77 tokens・greedy生成、実効batch 32（micro-batch 4）、学習率3e-4、FP32重み＋BF16演算、val毎epoch・patience 5、testは5 epochsごとで比較する。

実行例（索引を作成してから学習）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py build-retrieval-index \
  --embedding-modality image --image-size 384 --clip-name openai/clip-vit-base-patch32 --lm-name gpt2 \
  --output vision_language/101_image_captioning/exp10104_arch_comparison/runs/d0_384_clip_backbone_frozen_gpt2_scratch_retrieval_trainable/train_image_index.pt \
  --batch-size 32 --max-vram-gib 5 --cpu-threads 2 --image-workers 1

.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model D0 --name d0_384_clip_backbone_frozen_gpt2_scratch_retrieval_trainable \
  --clip-name openai/clip-vit-base-patch32 --freeze-backbone \
  --lm-name gpt2 --no-pretrained-lm --train-lm --image-size 384 --max-length 77 \
  --retrieval-index vision_language/101_image_captioning/exp10104_arch_comparison/runs/d0_384_clip_backbone_frozen_gpt2_scratch_retrieval_trainable/train_image_index.pt \
  --retrieval-k 4 --cross-attention-reduction 4 \
  --batch-size 4 --max-vram-gib 5 --cpu-threads 2 --image-workers 1 \
  --early-stopping-patience 5 --test-every-epochs 5 --final-test
```

検索なし条件は別run名で`--retrieval-k 0`を指定する（索引指定不要）。共通の学習上限・early stopping・val/test評価間隔・VRAM上限はA〜Cと同じ。索引作成も共通のVRAM上限設定を適用する。

</details>

<details>
<summary>D: ViPCap系visual promptの実装</summary>

[ViPCap（AAAI 2025）、§3・式(1)〜(3)](https://arxiv.org/html/2412.19289v3)に基づく派生実装。[VisualPromptCaptioner](../lib_common/captioning/models/visual_prompt_captioner.py)がD0を継承し、追加処理を[VisualPrompt](../lib_common/captioning/models/blocks/encoder/visual_prompt.py)に分離した。学習・loss・生成・checkpoint・評価は共通処理を使用する。

| 項目 | 実装・比較条件 |
|---|---|
| D0との共通条件 | 同じCLIP ViT-B/32・GPT-2・train索引・検索k=4・テキストprompt・入力384・共通splitを使用。1回の検索結果を、LMへのpromptとViPへの入力の両方で使用 |
| テキスト特徴 | 今回の①ではCLIP text encoderを使わない。D0と同じ検索captionを各25 tokensまで採用し、スクラッチ学習するGPT-2のtoken embeddingをPAD除外で平均し、学習可能なLinearで512次元へ射影。ViPとLMへ勾配を流す |
| Gaussian sampling | 2つの2層GELU MLPから`μ = Hμ(text) + αω`、`σ = softplus(Hσ(text)) + 1e-6`を計算。`ω`は学習するゼロ初期化vector、α=5。`g = μ + σε`（εは標準正規乱数）をM=200個生成 |
| Patch retrieval | 各画像patchと候補gのcosine類似度を計算し、最大の候補を1つ選択。選択された候補への勾配を保持し、分布MLPもcaption lossで学習 |
| Fusion | 1 blockのself-attention・縮小cross-attention・feed-forwardを使用。画像patchをquery、選択したsemantic特徴をkey/valueとして融合し、`V′ = V + Z`をGPT-2へ渡す。CLS tokenはD0のまま保持 |
| 学習対象 | GPT-2全体・新設cross-attention／LayerNorm・検索文の射影・ViP。CLIP画像encoderだけを事前学習済み・凍結とし、その他はランダム初期化。D0の学習済み重みは引き継がない。検索prompt・PADはloss対象外で、正解captionとEOSを学習 |
| 評価時の乱数 | 学習中は画像ごとに再sample。評価中はseed=42から生成した共通の正規乱数を固定し、batch分割や評価順序によるsamplingの差を除く。特徴の生成は生成tokenごとではなく画像ごとに1回 |
| 保存 | D0の画像検索索引をそのまま共有し、複製しない。学習するGPT-2・cross-attention・検索文の射影・ViPをcheckpointへ保存。外部の事前学習済みLM・text encoderは不使用 |

**原条件との差分・互換性**：画像backbone以外をスクラッチ学習するため、原ViPCapの事前学習済みCLIP text特徴を、GPT-2のtoken embedding平均＋学習可能な射影に置き換える。原論文の意味空間や精度を再現する条件ではない。D0と同じ画像encoder・画像検索索引・k=4・GPT-2・語彙・prompt・384入力・最大77 tokens・seed 42で比較し、新設ViP側の幅768・12 heads・内部幅1/4・feed-forward幅3072・dropout 0.1・M=200・α=5を使用する。実効batch 32（micro-batch 4）、学習率3e-4、FP32重み＋BF16演算、val毎epoch・patience 5・min_delta 0.005、testは5 epochsごと。旧CLIP text encoder方式は`text_feature_source`指定のない既存checkpoint用に保持し、今回の設定は`lm_embeddings`として区別する。

実行例（D0の既存索引を共有）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model D --name d_384_clip_backbone_frozen_gpt2_scratch_vip_trainable \
  --clip-name openai/clip-vit-base-patch32 --freeze-backbone \
  --lm-name gpt2 --no-pretrained-lm --train-lm --image-size 384 --max-length 77 \
  --retrieval-index vision_language/101_image_captioning/exp10104_arch_comparison/runs/d0_384_clip_backbone_frozen_gpt2_scratch_retrieval_trainable/train_image_index.pt \
  --retrieval-k 4 --vip-text-feature-source lm_embeddings --vip-samples 200 --vip-alpha 5 --vip-heads 12 \
  --cross-attention-reduction 4 --batch-size 4 --max-vram-gib 5 --cpu-threads 2 --image-workers 1 \
  --early-stopping-patience 5 --test-every-epochs 5 --final-test
```

旧方式と今回の方式は設定・checkpointで区別し、既存runの保存済み構成を新しいデフォルトで置き換えない。

</details>

<details>
<summary>E: 小型query-based connectorの実装</summary>

[BLIP-2（ICML 2023）](https://arxiv.org/abs/2301.12597)・[著者のOPT接続実装](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2_opt.py)を参考に、画像を固定数のlearnable queryで要約する[QueryConnector](../lib_common/captioning/models/blocks/encoder/query_connector.py)を自作した。完成モデルは[QueryCaptioner](../lib_common/captioning/models/query_captioner.py)。BのMLP接続をquery接続に置き換え、共通の学習・loss・生成・checkpoint・評価処理を使う。

| 項目 | 実装・比較条件 |
|---|---|
| 画像encoder・LM | Bと同じCLIP ViT-B/16を事前学習済み・凍結で使用。OPT-125Mは構造とtokenizerのみ利用し、重みはランダム初期化して学習。Bの学習済み重みや公開LM・Q-Formerの重みは使用しない |
| Query connector | ランダム初期化した32 queries・幅256・4層・8 heads。各層でquery間の双方向self-attention、全画像patchへのcross-attention、幅1024のfeed-forwardを実行。pre-norm、GELU、dropout 0.1 |
| 画像入力 | encoder出力をLayerNorm・Linearでqueryの幅へ射影。位置情報は画像encoderが埋め込んだ特徴を使用し、captionはconnectorへ入力しない |
| LM接続 | query出力をLinearでLM embedding次元に射影し、`[32 visual queries, BOS, caption]`として処理。画像patch数が変わってもLMへ渡す画像token数は固定 |
| Loss・生成 | Bと同じ次token予測。query位置・BOS・PADを教師対象から除外し、captionとEOSを学習。生成はLMの標準KV cacheを使用し、参照文を入力しない |
| 保存・比較 | query・connector・LM射影はcheckpointに保存。凍結pretrained部分の省略方針はBと共通。Q・幅・層数・更新範囲とparameter数をmetadataに記録 |

**原BLIP-2との差分**：原著のBERT初期化Q-Former、text branch、ITC/ITM等の第1段階事前学習、外部画像・文章による第2段階事前学習は使用しない。本実装はCOCO captionのNTPのみで学習する小型派生構成で、cross-attentionを全4層へ置く。原BLIP-2の再現精度や公開checkpointの性能とは区別する。Bとの差にはquery圧縮だけでなくconnectorのattention構造とparameter数も含まれる。今回の条件は384px・最大77 tokens・32 queries・幅256・4層・8 heads、connector／LMとも学習率3e-4。実効batch 32（micro-batch 16）、FP32重み＋BF16演算、最大100 epochs、val毎epoch・patience 5・min_delta 0.005、testは5 epochsごと。

実行例（repository rootから。Bと同じbackbone・入力・LM・凍結条件で比較）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model E --name e_384_clip_backbone_frozen_opt125m_scratch_query32_trainable \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone \
  --lm-name facebook/opt-125m --no-pretrained-lm --train-lm --lm-lr 3e-4 --max-length 77 \
  --num-queries 32 --query-dim 256 --query-heads 8 --query-layers 4 \
  --batch-size 16 --max-vram-gib 5 --cpu-threads 2 --image-workers 1 \
  --early-stopping-patience 5 --test-every-epochs 5 --final-test
```

prefix短縮による精度・速度の違いは、共通splitの実測結果で比較する。事前学習の利用は画像encoderのみで、言語decoder・connectorはスクラッチ学習する。

</details>

<details>
<summary>F: CoCa系captioning＋contrastive learningの実装</summary>

[CoCa、§3.2・§4.3](https://arxiv.org/html/2205.01917v2)を参考に、[CoCaCaptioner](../lib_common/captioning/models/coca_captioner.py)・[CoCaDecoder](../lib_common/captioning/models/blocks/decoder/coca.py)・[CoCaLoss](../lib_common/captioning/losses/coca.py)を実装した。captionのみ／対照損失併用の条件は**同じモデル**で損失の重みだけを変更する。

| 項目 | 設定・動作 |
|---|---|
| 共通条件 | Aと同じtimm画像encoder・384入力・共通split・学習語彙・実効batch 32。caption decoder、pooler、対照学習用projectionはランダム初期化し、学習済みLMは使用しない |
| Decoder | 既定は幅256・4 heads・text-only 2層＋multimodal 2層。`--layers`は合計層数、`--unimodal-layers`は前段の層数。前段には画像cross-attentionを置かず、後段だけが画像を参照 |
| 画像pooling | learned queryによるcaption用pooler（32 queries）の後に対照学習用pooler（1 query）を置くcascade構成。生成では画像encoder・画像poolingを画像ごとに1回実行 |
| Text pooling | full caption末尾に学習するCLSを追加し、前段decoderのCLS出力をglobal text特徴に使用。PADをattentionから除外。causal maskによりcaption予測位置は未来のtoken・末尾CLSを参照できない |
| Caption loss | 後段decoderから次tokenとEOSを予測し、PADを除くtoken平均cross-entropyを計算。前段text計算を対照損失と共有する |
| Contrastive loss | image/text特徴を256次元へ射影してL2正規化。画像→text・text→画像の対称softmax loss。温度は0.07で初期化して学習し、logit scaleの上限は100 |
| COCOの複数参照文 | 同一image IDの全組を正例とし、その正例に一様なtarget分布を置くmulti-positive loss。別captionの同一画像を負例にしない。全image IDが異なる場合は通常の対角正例のCLIP lossと一致 |
| Lossの切替 | contrastive lossは画像→textとtext→画像のCEの平均として定義。既定の`--loss coca`は`2 × caption CE + 1 × contrastive loss`。比較条件では`contrastive_weight=0`とし、caption側の係数2は固定。モデル構造・入力・更新範囲は変えない |
| Batch・保存 | 対照損失は同時に処理する32組の中で計算し、batchをmicrobatchへ分割しない。分割指定はエラーにする。異なる画像が最低2枚必要。captionのみなら通常のtoken重み付き勾配蓄積が可能。温度・pooler・対照headも共通checkpointで保存・復元 |

**原論文との差分**：web-scale・全体スクラッチ事前学習を、事前学習済み画像encoderとCOCO 20kでの小型decoder学習へ変更。原著のcaption用256 queriesは32、global batch 65,536は単一processの32組とする。同一画像の複数captionに対するmulti-positive化と、2方向の対照lossの平均（原著式(2)は和）も本実装の定義として区別する。分散all-gatherやqueueは使用しない。自作decoderの生成はAと同じprefix再計算方式で、KV cacheは未実装。事前学習の重複に関する注記は画像encoderの設定に従う。

同じ構成・seed 42・画像encoder凍結で、対照損失あり→caption-onlyを順番に実行する。実効batch 32を分割せず、学習率3e-4・FP32重み＋BF16演算、最大100 epochs、val毎epoch・patience 5・min_delta 0.005、testは5 epochsごと。

実行例（repository rootから。同時並列にはせず1本ずつ実行）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model F --name f_384_clip_backbone_frozen_coca_caption_contrastive \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone --batch-size 32 \
  --layers 4 --unimodal-layers 2 --caption-queries 32 \
  --max-vram-gib 5 --cpu-threads 2 --image-workers 1 --early-stopping-patience 5 --test-every-epochs 5 \
  --loss coca --loss-options '{"caption_weight":2,"contrastive_weight":1}' --final-test

.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model F --name f_384_clip_backbone_frozen_coca_caption_only \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone --batch-size 32 \
  --layers 4 --unimodal-layers 2 --caption-queries 32 \
  --max-vram-gib 5 --cpu-threads 2 --image-workers 1 --early-stopping-patience 5 --test-every-epochs 5 \
  --loss coca --loss-options '{"caption_weight":2,"contrastive_weight":0}' --final-test
```

caption-onlyもモデル構造・初期値・caption lossの係数2を揃え、対照損失の有無を比較する。公開の事前学習済み言語モデルは使用しない。

</details>

<details>
<summary>G: RFI系visual token refinementの実装</summary>

[RFI（Neural Networks 2025）](https://doi.org/10.1016/j.neunet.2025.107759)の公開要旨・導入で確認したReduction・Fusion・Insertionを参考にした派生実装。[RefinedCaptioner](../lib_common/captioning/models/refined_captioner.py)はAと同じdecoderを使用し、[RefinedViTBackbone](../lib_common/captioning/models/blocks/backbone/refined_vit.py)でViTの途中のtoken列を短くする。処理本体は[TokenRefinement](../lib_common/captioning/models/blocks/encoder/token_refinement.py)に分離した。

| 項目 | 実装・設定 |
|---|---|
| 挿入位置 | 12 blockのViTでは、zero-based block `[2, 5, 8]`の直後にrefinement。後続のblockが短いtoken列を処理する。encoder末尾だけの間引きではない |
| Reduction | 各候補のLayerNorm特徴と全候補の平均特徴を2層GELU MLP（hidden 128）へ入力し、scalar重要度を推定。上位`ceil(N × 0.7)`個を選び、元の列順序で保持 |
| Fusion | 破棄する全tokenを、その重要度のsoftmaxで重み付けして1つのfusion tokenへ集約。この経路を通してcaption lossの勾配が重要度推定器にも届く |
| Insertion | 各境界でlearnable tokenを1個追加。現在のstageでは新しいtokenを他tokenのkeyとして見えなくし、新しいtoken自身は全tokenを参照可能とする。次の境界からは他tokenも参照できる |
| 保護するtoken | timmのCLS/register tokenと過去stageのinsertion tokenはReduction対象外。fusion tokenは次stageでは候補として再評価。画像の位置embeddingはtimmの標準処理を使用 |
| token数 | 384入力・patch16・CLS 1個では、各stageの全列長は`577 → 407 → 288 → 205`。最終decoder入力はCLSを除いた204 token。保持率0.7は各stageの候補に対する値で、fusion/insertion分も含む最終比率とは異なる |
| 更新範囲 | refinementとcaption decoderは常に学習。元のViTは`--freeze-backbone`／`--train-backbone`で選択。凍結時も後続blockのautogradを保ち、refinementへの勾配を遮断しない |
| 共通処理・保存 | Aと同じDataset・loss・Trainer・生成・評価を使用。凍結pretrained ViTだけをcheckpointから省き、学習したscorer・insertion tokenは保持。入力解像度、decoder、splitは比較するAとそろえる |

**原論文との差分**：本文の具体的な式・設定を取得できなかったため、原著の完全再現とはしない。特にknowledge injectionに用いる重要度推定器の弱教師あり事前学習は省略し、random初期化からcaption lossのfusion経路で学習する。MLP構成、保持率、挿入位置、融合の正規化、過去insertionの保護とfusionの再評価も本実装の選択。学習・推論とも同じhard rankingを使用し、選択操作自体の勾配は計算しない。scorerはFusionの重みを通して学習する。

実行例（repository rootから）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model G --name g_384_clip_backbone_frozen_rfi_keep070_trainable \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone \
  --rfi-stages 2 5 8 --rfi-keep-ratio 0.7 --rfi-scorer-dim 128 \
  --batch-size 16 --max-vram-gib 5 --reserve-free-gib 3 --cpu-threads 2 --image-workers 1 \
  --early-stopping-patience 5 --test-every-epochs 5 --log-interval-seconds 300 --final-test
```

対応対象はnative timm ViTと標準attention maskを受け取るblockに限定する。`--disable-rfi`はtimmの元のforwardへ戻す検証用設定で、同一重みのAとの一致をCPUテストで確認している。学習条件は画像encoder凍結・refinementとdecoderをランダム初期化、実効batch 32（micro-batch 16を2回蓄積）、学習率3e-4・seed 42。FP32重み＋BF16演算、val毎epoch・patience 5・min_delta 0.005、testは5 epochsごと。CPUメモリ上限8 GiB・swapなし、CPU 2 cores相当で実行する。実サイズの学習1更新では最大予約VRAM約1.65 GiBを確認したが、全学習の最大値・生成速度・精度は未確定。token数の削減だけを根拠に速度改善したとは判断しない。

</details>

<details>
<summary>H: DiffCap系continuous diffusion captionerの実装</summary>

[DiffCapの§4〜§5](https://arxiv.org/html/2305.12144v1)・[著者実装](https://github.com/arealgoodname/DiffCap)を参考にした連続拡散の派生実装。[DiffusionCaptioner](../lib_common/captioning/models/diffusion_captioner.py)、[双方向denoiser](../lib_common/captioning/models/blocks/decoder/continuous_diffusion.py)、[Gaussian scheduleとsampling](../lib_common/captioning/models/blocks/diffusion/gaussian.py)、[ContinuousDiffusionLoss](../lib_common/captioning/losses/continuous_diffusion.py)を分離し、学習・checkpoint・評価は共通基盤を使用する。

| 項目 | 実装・設定 |
|---|---|
| 構成 | Aと同じ画像encoder・入力384・固定単語語彙。patch特徴の平均をMLPでglobal prefixへ射影し、noisy textと連結。幅256・4層・4 headsの双方向Transformerとsinusoidal timestep＋MLPを自作。学習済みLMは使わない |
| 学習系列 | BOS/EOS込み40 tokenへ固定長padding。画像条件にはnoiseを加えず、text embeddingに`xt = sqrt(ᾱt) x0 + sqrt(1−ᾱt) ε`でGaussian noiseを加える。tは各captionで一様sampling。BOSだけは既知として固定 |
| Denoising | 全text位置のx0 embeddingを同時予測。正解の長さ・EOS位置・PAD maskをattentionへ渡さない。embeddingとLM headの重みを共有し、最終logitsのargmaxで離散tokenへ戻す |
| Loss | x0予測MSE＋denoised token CE＋clean embedding復元CE（既定の係数は各1）。MSEのtarget embeddingはstop-gradient。各captionの有効位置で平均してからbatch平均し、microbatch蓄積に対応 |
| 特殊token | 既知BOSはloss対象外。EOSと固定長末尾のPADは学習し、PAD embeddingも更新する。DiffCapに倣って既定ではUNK targetをloss対象外とするが、生成logitsからUNKを禁止する処理は入れない |
| Sampling | cosine T=2,000・DDIM eta=0・100回のdenoisingを使用し、各stepのx0予測をLM headのargmax tokenのembeddingへ戻す。旧runの離散化なしは保存設定から復元する。`--diffusion-sampler ddpm --sampling-steps 2000`で隣接stepのfixed-small DDPMにも対応。step数はvalで調整し、testで選ばない |
| 評価の再現性 | `sampling_seed + image_id`に対応するprivate RNGを使用。共通評価器がIDを渡すため、batch順序・分割でsampling seedが変わらない。IDなしの直接generateはbatch内indexを使用。モデルのglobal RNGは変更しない |
| 生成文の長さ | 画像のみから固定長latentを生成し、最初に予測したEOS以降をPADへ置換。参照文の長さを使わず、EOSの強制追加・反復語の削除・候補のGTによる選別は行わない |
| 計算・保存 | 画像encoderとglobal prefix射影は生成時に画像ごとに1回だけ実行。denoiserはsampling回数分実行する。全位置の反復更新であり、自己回帰decoderのKV cacheは使わない。scheduleは設定から復元しcheckpointへ複製しない |

**原条件との差分**：原著のBPE語彙・CLIP global特徴／BERT規模の設定を、A共通の固定単語語彙・mean patch prefix・小型random denoiser・20k trainへ変更する。clean embedding復元CEとMSE targetのstop-gradient、BOS固定、EOSを必ず保持する共通tokenizer、DDIMの省step samplingも本実装の設定として区別する。原著の変分目的全体を完全再現したものとはしない。PADを除外するAのNTP lossとは教師対象・生成方式も異なる。

実行例（repository rootから。修正版の条件。旧runのログ・重み・結果は別名で保持）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model H --name h_384_clip_backbone_frozen_diffusion_head_ddim100 \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone \
  --dim 256 --layers 4 --heads 4 --max-length 40 \
  --diffusion-steps 2000 --diffusion-schedule cosine --diffusion-sampler ddim \
  --sampling-steps 100 --sampling-seed 42 --diffusion-embedding-std 0.02 --diffusion-projection head \
  --batch-size 32 --cpu-threads 6 --image-workers 4 --max-vram-gib 15 --reserve-free-gib 3 \
  --early-stopping-patience 5 --test-every-epochs 5 --log-interval-seconds 300 \
  --loss continuous_diffusion --final-test
```

学習は画像encoderのみ事前学習済み・凍結、denoiserとembeddingはランダム初期化。共通split・seed 42・実効batch 32・学習率3e-4・FP32重み＋BF16演算を使用する。最大100 epochs、val毎epoch・patience 5・min_delta 0.005、testは5 epochsごと。CPUは6 cores相当・4 workers、CPUメモリ上限20 GiB・swapなし、VRAM上限15 GiBとする。DDIM 100 stepsを今回の固定評価条件とし、testを使ったstep数の選択は行わない。生成処理の選択は下記のval診断に基づく。複数captionの評価や同条件での生成速度比較は未実施で、非自己回帰であることだけを根拠に高速とは判断しない。

</details>

<details>
<summary>H: 学習率減衰の比較</summary>

モデル構成・画像encoder凍結・共通split・語彙・loss・DDIM 100 stepsのhead投影・seed 42を固定し、学習率を下げた後に精度が改善するか比較する。

| 条件 | 初期学習率 | ReduceLROnPlateauのpatience | early stoppingのpatience |
|---|---:|---:|---:|
| 基準のhead投影条件 | 3e-4 | 5 | 5 |
| 学習率を早めに下げる条件 | 3e-4 | 2 | 5 |

減衰率0.5・改善閾値CIDEr-D raw 0.005は共通。PyTorchのpatience 2は、改善なしの評価が3回続いた時点で減衰する。基準条件では減衰前に停止する場合があるため、比較条件では停止前に低い学習率で学習する機会を確保する。val全1,000画像を毎epoch評価し、条件とcheckpointの選択に使う。test全5,000画像は5 epochs間隔で記録し、条件選定には使わない。最大100 epochs・実効batch 32は維持する。

比較条件のrun名は`h_384_clip_backbone_frozen_diffusion_head_ddim100_lrplateau_p2`。前掲Hの学習コマンドでこの`--name`と`--lr-scheduler-patience 2`を指定し、decoderをランダム初期化して学習する。減衰設定をcheckpointに保存し、valログにも`learning_rates`・`lr_reduced`を記録する。設定を指定しない旧runは従来の減衰条件を維持する。

</details>

<details>
<summary>H: 生成品質低下の原因検証</summary>

保存済みのval最良checkpoint（epoch 2）を固定し、共通splitのtrain／valからseed 1234で各128画像を抽出して診断した。ノイズ除去の検証は各画像の最初の参照文と3 noise seeds、生成指標はvalの全参照文を使う。以下は**診断用subsetの値で、最終test比較には含めない**。重みの更新は行っていない。[診断結果・抽出ID・生成文・checkpoint SHA-256](results/diagnostics/h_failure_analysis.json)。

| 生成処理の変更（同一checkpoint・同一val 128画像） | CIDEr-D | BLEU-4 |
|---|---:|---:|
| 現行DDIM 100 steps・FP32 | 18.77 | <0.01 |
| 現行DDIM 100 steps・BF16 | 19.54 | <0.01 |
| 画像を別画像と入れ替え | 1.70 | <0.01 |
| 画像特徴をゼロ化 | 2.13 | <0.01 |
| 各stepでLM headのargmax tokenのembeddingへ置換 | 50.48 | 10.02 |
| 各stepでユークリッド距離の最近傍embeddingへ置換 | 5.36 | <0.01 |
| DDPM 2,000 steps・離散化なし | 19.90 | <0.01 |
| DDPM 2,000 steps・各stepで最近傍embeddingへ置換 | 5.16 | <0.01 |

**確認できた問題**：連続値の予測をそのまま反復する現行samplingは、途中でLM headによる離散tokenへの変換を行う場合より大きく劣る。学習済みの単語embeddingとsampling中の連続表現を対応させる処理が、生成品質を落とす一因になっている。ただし改善後も反復・文法誤りが残り、50.48を問題解決や手法の最終性能とはしない。最近傍変換だけでは改善しないことから、離散化を単純に追加するだけで十分とはいえない。

**平均lossが低くても文章を生成できない理由**：診断valの全40位置の66.76%はPAD。ほぼ純粋なnoiseの`t=1999`でもPAD復元率は98.97%で、通常の単語token（特殊tokenを除く）の復元率は16.95%にとどまる。低noiseの`t=0`では単語復元率95.19%。強いnoiseでは単語のCEが4.44なのに、PAD・EOSを含む教師対象全体では1.40まで薄まる。lossの低下は、画像から適切な構文の文章を生成できることを意味しない。

**主因として支持されなかった項目**：画像入れ替えで精度が落ちるため画像条件は利用されている。BF16→FP32、DDIM 100→DDPM 2,000でも大幅には改善せず、精度形式やstep不足だけでは説明できない。画像射影・token embedding・timestep・denoiser・出力射影には有限かつ非ゼロの勾配を確認した。既知の正解embeddingでのDDIM更新式の最大絶対誤差は`2.4e-7`、最終x0復元の誤差は0だった。これらは全実装の正しさを保証する検証ではない。

**学習設計で要検証の差分**：[原著者のsampling](https://github.com/arealgoodname/DiffCap/blob/main/diffusion.py)は各stepで最近傍embeddingへ変換する。また、[原著者のword embedding](https://github.com/arealgoodname/DiffCap/blob/main/model.py)は`nn.Embedding`の既定初期化（標準偏差1）だが、本実装は標準偏差0.02。初期信号分散は1/2,500となる。同じcosine scheduleに限って比較すると、信号対雑音比が1以上のtimestepの割合は標準偏差1なら49.60%、0.02なら0.70%であり、学習開始時から大半のtimestepで単語情報がnoiseに埋もれる設計だった。ただし、後述の対照学習では標準偏差1への変更だけで精度は改善せず、この初期化差だけを品質低下の原因とは判断しない。

**対照学習と採用した修正**：同じseed 42・train全20,000画像／100,054 captionsで学習し、前述と同じval 128画像で比較した。凍結CLIPのmean patch特徴のみRAMで再利用し、画像encoder以外の重みは各条件でランダム初期化した。以下は各条件のepoch 3の値。loss・容量の比較も含め、原DiffCapの完全再現や最終test精度の比較ではない。

| 条件 | CIDEr-D（各stepでhead投影） |
|---|---:|
| 旧初期化0.02・旧loss・幅256／4層 | 47.89 |
| embedding初期stdだけ1へ変更 | 17.50 |
| 初期std 1＋MSE targetへの勾配を残す・clean CE中心のloss | 24.11 |
| 初期std 0.02・noise scheduleをsqrtへ変更 | 49.57 |
| 初期std 0.02・MSE targetへの勾配だけ残す | 46.30 |
| 初期std 0.02・PADのloss重みを0.1へ変更 | 44.85 |
| 初期std 0.02・幅768／12層へ拡大 | 46.25 |

旧初期化・旧lossの**同じepoch 4の重み**では、離散化なしのCIDEr-Dが5.04、各stepのhead投影では51.91。旧生成ではepoch 2以降にvalが悪化する一方、head投影ではepoch 4で再び改善していた。したがって、連続表現をtoken embeddingへ戻さず反復するsamplingが、生成品質とvalに基づく停止・checkpoint選択を損ねる一因と確認できる。

採用する変更は**各stepでのhead投影**に絞る。初期化0.02・cosine schedule・既存loss・幅256／4層・共通split・学習率は維持する。ほかの変更は、単一seed・初期3〜4 epochsの比較で優位性を確立できなかったため採用しない。新runは部分学習の重みを引き継がず、画像encoder以外をランダム初期化し、共通val全1,000画像で毎epoch評価・最大100 epochs／patience 5で学習する。最終test全5,000画像はval最良checkpointで評価する。

共通val全1,000画像でも通常の画像入力・共通評価器で確認し、診断学習4 epochsのhead投影条件はCIDEr-D **44.53**・BLEU-4 **8.97**だった（[検証結果](results/diagnostics/h_repair_full_val.json)）。これは修正版の動作・学習確認であり、新runの最終結果ではない。

[初期化・lossの対照結果](results/diagnostics/h_repair_ablation.json)／[schedule・勾配・PAD重みの対照結果](results/diagnostics/h_repair_followup.json)／[容量の対照結果](results/diagnostics/h_capacity_ablation.json)。診断と旧学習のログは`runs/h_repair_diagnostics/`と旧runに保持する。旧checkpointは設定キーを追加せず従来の生成を復元し、新runは初期化・schedule・投影方式を設定に保存する。**ここでの改善を原DiffCapの性能や修正版の最終精度とは解釈しない。**

</details>

<details>
<summary>I: LaViDa系masked diffusion captionerの実装</summary>

[LaViDaの§3・Appendix A](https://arxiv.org/html/2505.16839v1)を参考にした小型派生実装。[MaskedDiffusionCaptioner](../lib_common/captioning/models/masked_diffusion_captioner.py)、[discrete denoiser](../lib_common/captioning/models/blocks/decoder/masked_diffusion.py)、[mask schedule](../lib_common/captioning/models/blocks/diffusion/masking.py)、[MaskedDiffusionLoss](../lib_common/captioning/losses/masked_diffusion.py)を実装した。画像条件・embedding・双方向TransformerはHと[共通化](../lib_common/captioning/models/blocks/decoder/image_conditioned.py)し、学習・生成・checkpoint・評価も共通基盤を使う。

| 項目 | 実装・設定 |
|---|---|
| 構成 | A/Hと同じtimm画像encoder・入力384・固定単語語彙。Hと同じmean patch global prefix、幅256・4層・4 headsのrandom denoiser。連続Gaussian noiseやtimestep embeddingは使用せず、discrete MASKからnative tokenを復元 |
| MASK表現 | tokenizerを変更せず、内部ID Vと専用learnable MASK vectorを追加。出力headは元のV語彙だけを予測するため、MASKがcaptionに残る出力classは存在しない |
| Complementary masking | 各captionでtを`[0.01, 0.99]`からsamplingし、各回答位置を確率tでmask。2つ目のviewではmaskを反転し、BOS以外の全位置をどちらか片方で必ず教師対象にする。画像encoderとprefix射影は元caption当たり1回だけ実行 |
| Loss | mask位置だけのCEを、そのviewのmask確率p（tまたは1−t）で割る。viewごとに回答長L−1で正規化し、2 views・元captionの順に平均。maskされたtoken数で割ってからさらに1/pを掛ける処理はしない |
| EOS・PAD | BOSは既知として固定し、loss対象外。EOSと末尾PADも他の回答tokenと同じくmask・学習する。正解の長さ・EOS位置・PAD maskは推論へ渡さない。Hと異なり、既定のmasked lossはUNKも教師対象とする |
| Prefix-DLM mask | 画像prefixは回答tokenのkeyを参照できず、回答側は画像と回答全体を参照できる。双方向の回答contextを保つ。prefix KV cacheは未実装で、Transformer内のprefix計算も各passで行う |
| 反復生成 | BOS＋39 MASKから開始し、残るmask数を`αt / (1+(α−1)t)`（α=1/3）で減らす。各passで未確定位置の予測確率が高いものから確定し、確定済みtokenは変更しない。最終EOS以降をPADへ置換 |
| NFE | 初期設定は16 passes。残りmask数を逐次clampし、各passで最低1位置が確定する整数scheduleにする。pass数は1〜L−1で指定し、最終pass後にMASKを残さない |
| 再現性・共通処理 | 生成はgreedyで乱数を使わず、batch順序・分割に依存しない。画像encoder・画像prefix射影は生成画像当たり1回。全hyperparameterと整数mask scheduleをmetadataへ保存 |

**原LaViDaとの差分**：SigLIPの5 views／980視覚token、大規模事前学習済みLLaDA/Dream、外部alignment・instruction tuningは使用しない。A/H共通の単一画像・global prefix・小型randomモデルをCOCO 20kで学習する。tの端点除外、greedy confidenceによる確定、原著の整数schedule最適化を逐次clampへ置き換える点も本実装の選択。原論文の精度・速度・text-infilling性能を引き継ぐとはしない。

実行例（repository rootから。sampling条件はvalによる選定前の初期設定）：

```bash
.venv/bin/python vision_language/101_image_captioning/exp10104_arch_comparison/run.py train \
  --model I --name i_384_clip_backbone_frozen_masked_diffusion16_shift0333_lrplateau_p2 \
  --backbone vit_base_patch16_clip_224.openai --freeze-backbone \
  --dim 256 --layers 4 --heads 4 --max-length 40 \
  --sampling-steps 16 --mask-schedule-shift 0.3333333333333333 --minimum-mask-rate 0.01 \
  --batch-size 32 --lr 3e-4 --seed 42 --lr-scheduler-patience 2 \
  --early-stopping-patience 5 --test-every-epochs 5 --log-interval-seconds 300 \
  --max-vram-gib 15 --reserve-free-gib 3 --cpu-threads 6 --image-workers 4 \
  --loss masked_diffusion --final-test
```

学習条件は共通train 20,000画像・100,054 captions／val 1,000画像／test 5,000画像。画像encoderのみ事前学習済み・凍結とし、caption denoiserはランダム初期化する。H最良条件と同じ実効batch 32、FP32重み＋BF16演算、最大100 epochs・val毎epoch・early stopping patience 5、学習率3e-4・減衰patience 2とする。CPUメモリ上限20 GiB・swapなしで実行し、学習ログをrun配下に保存する。sampling 16 steps・shift 1/3は今回の固定条件。sampling step数ごとの速度比較は未実施。Hとの比較では、連続／離散の違いに加え、timestep入力・loss・Prefix-DLM maskの差も含まれることを明示する。

</details>

<details>
<summary>A: backbone比較条件</summary>

入力は **384×384に統一**し、CLIPとImageNet-1kの事前学習済みViT-B/16を、非凍結・凍結の各条件で比較する。decoder blockの層数・幅、共通split、seed 42、実効batch 32、学習率・学習量・評価間隔を揃える。

| 順序 | run | 事前学習backbone | caption語彙 | 更新範囲 | 学習率（decoder / backbone） |
|---|---|---|---|---|---|
| 1 | `a_384_clip_backbone_trainable` | CLIP ViT-B/16 | COCO train固定単語語彙 | encoder・decoder | 3e-4 / 1e-5 |
| 2 | `a_384_clip_backbone_frozen` | CLIP ViT-B/16 | COCO train固定単語語彙 | decoderのみ | 3e-4 / 更新なし |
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

今後の基本設定は最大100 epochs・val CIDEr-Dのearly stopping（毎epoch評価ではpatience 5、raw min_delta 0.005）とし、valは毎epoch、定期testは5 epochsごとに評価する。最終testはval最良checkpointを用いる。既存Aのearly stopping使用runはpatience 20で実行した。ImageNet凍結runはmicro-batch 4／実効batch 32、VRAM上限1.5 GiBで実行し、最大allocatedは0.517 GiB、reservedは0.592 GiB。ImageNet非凍結runはmicro-batch 4／実効batch 32、上限6 GiB、最大allocated 2.405 GiB／reserved 2.604 GiBで実行した。CLIP凍結runはmicro-batch 32／実効batch 32、上限4 GiBで実行した。条件の定義は [conditions.json](conditions.json)。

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
| 学習対象 | 学習対象数は語彙・構成とともにrun設定へ記録。AdamW、初期lr=3e-4、weight decay=0.01、1,000更新のlinear warmup。val CIDEr-Dの改善が5 epochsないとlrを半減（ReduceLROnPlateau）、gradient norm上限1.0 |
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
| [captioning/data/](../lib_common/captioning/data/) | アノテーション・固定split・語彙、PyTorch Datasetとcollate処理 |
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
| `runs/a_384_clip_backbone_trainable/training.log` | 非凍結条件の標準出力・標準エラー |
| `runs/a_384_clip_backbone_frozen/training.log` | 凍結条件の標準出力・標準エラー（開始後に作成） |
| `runs/comparison_progress.json` | 現在の条件・PID・完了/失敗状態・実行コマンド |

ログにはJST時刻、5分間隔（`--log-interval-seconds 300`）およびepoch末のstep・epoch・loss・学習率・速度・VRAM使用量、各epochのval精度・評価所要時間とcheckpoint保存、5 epochsごとのtest精度・評価所要時間、完了・例外を残す。
定期testの指標推移は各runの `test_history.json` に記録し、`periodic_test.predictions.json` と `periodic_test.metrics.json` は最新評価で上書きする。最終testの出力とは分離し、定期test用のモデル重みは追加保存しない。


```bash
tail -F vision_language/101_image_captioning/exp10104_arch_comparison/runs/a_384_clip_backbone_trainable/training.log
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
