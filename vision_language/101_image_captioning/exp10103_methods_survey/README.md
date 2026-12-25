# exp10103: Image captioning の手法・モデル調査と比較候補の選定

## 目的

COCO Captions・Karpathy split を使う英語の短文 Image captioning について、近年の手法を比較し、スクラッチで実装する方式と公開モデルを利用する比較対象を選定する。特に 2025〜2026 年の軽量 captioner・multimodal self-refinement・小型 VLM を重視する。

この資料で決めるのは、各方式の採否、比較で明らかにすること、自作部分と利用する既存モデルの境界である。手法比較の結果やモデルの実測スコアではない。選定した方式の実装・学習・精度比較と、学習済み VLM の zero-shot 評価・fine-tuning は [exp10104](../exp10104_arch_comparison/README.md) で行う。

**自作 Transformer decoder を基準とし、MM-SeR 系、SmallCap 系、ViPCap 系、BLIP-2 を参考にした query connector、CoCa を参考にした decoder・損失、RFI 系の token 圧縮を自作比較に採用する。** 完成モデルの参照には Florence-2-base-ft と Qwen3.5-2B を選ぶ。

論文に基づく自作方式を比較の主対象とする。標準ライブラリの backbone・LM を利用し、論文の新規部分を自作できる方式は、巨大モデル全体の事前学習を再現できないことだけを理由に除外しない。必要に応じてモデルを小型化し、学習データ・構成・損失・学習段階の変更を明記した派生実装として比較する。公開コードがない場合も論文から実装し、設定の不明点と独自に決めた値を記録する。


## 実装・評価の順序

実装・学習・精度比較は [exp10104_arch_comparison](../exp10104_arch_comparison/README.md) にまとめる。**①スクラッチ独自実装＋スクラッチ学習、②既存学習済みモデルの zero-shot 評価、③既存学習済みモデルの fine-tuning の順に、同じ exp 内で進める。** 以下の順序は候補 ID に対応する。

| 順序 | 区分・ID | 方式・モデル | 実装・学習する部分 | 比較する内容 |
|---|---|---|---|---|
| 1 | ①・A | ViT + 自作 Transformer decoder | decoder・画像 cross-attention・学習・生成を自作 | 特定論文の再現ではない共通基準 |
| 2 | ①・B | MM-SeR の軽量 captioner を参考にした小型 LM + projector | MLP projector・visual prefix・loss mask を自作し、標準 OPT-125M と接続 | A に対する接続構造と言語事前学習を含む差 |
| 3 | ①・C | MM-SeR 系 multimodal self-refinement | B に SeR-Connector・複数層の画像特徴・修正学習を追加 | B に対する画像を再参照する修正の効果 |
| 4 | ①・D0 | SmallCap 系 retrieval-augmented captioner | exp10104で実装済み・未学習。train-only retrieval・prompt 構築・縮小 cross-attention を自作。CLIP・GPT-2 は標準モデルを利用 | 検索なし条件との比較、D の共通基準 |
| 5 | ①・D | ViPCap 系 visual prompt | 実装済み・未学習。D0 に分布パラメータを予測する MLP・Gaussian sampling・patch との照合・fusion を自作して追加 | 同じ検索結果・encoder・LM に対する ViP module の効果 |
| 6 | ①・E | BLIP-2 を参考にした小型 query-based connector | 実装済み・未学習。learnable query・self/cross-attention・LM への projection を自作 | B の全 patch prefix に対する query による画像 token 圧縮・接続の差 |
| 7 | ①・F | CoCa を参考にした captioning + contrastive learning | 実装済み・未学習。text-only / multimodal decoder・画像/text pooling・対照損失を自作 | 同一構造の caption loss のみと、caption + contrastive loss の比較 |
| 8 | ①・G | RFI 系 visual token refinement | 実装済み・未学習。A の画像 encoder 内に token Reduction・Fusion・Insertion を自作して追加 | A に対する視覚 token 圧縮の精度・速度の差。独立 captioner ではなく追加モジュール比較 |
| 9 | ②・R1 | Florence-2-base-ft | 公開 checkpoint で推論し、入力・出力変換と共通評価への接続を実装 | 追加学習なしの参照値。既存学習と重複判定を注記 |
| 10 | ②・R2 | Qwen3.5-2B | 公開 checkpoint・processor で短文 caption を生成 | 汎用 VLM の追加学習なしの参照値 |
| 11 | ③・R1-FT | Florence-2-base-ft + fine-tuning | R1 と同一 checkpoint から Karpathy train で追加学習 | R1 の追加学習前後の差 |
| 12 | ③・R2-FT | Qwen3.5-2B + fine-tuning | R2 と同一 checkpoint から Karpathy train で追加学習 | R2 の追加学習前後の差 |

ここでの zero-shot は、本実験の COCO train による追加学習と prompt 内の正解 caption の例示を行わない条件を指す。checkpoint の既存学習に COCO が含まれないことは保証しない。特に R1 の ft checkpoint は既存の fine-tuning を含むため、学習履歴を区別して報告する。

①では新設する captioning 部分を自作・初期化して学習するが、画像 backbone と B・C の OPT は学習済み部品として利用する。全重みをランダム初期化した条件とは区別する。③は公開 VLM 全体を出発点とする追加学習であり、①とは別区分で報告する。

既存学習のリーク確認・注記は [exp10104 の規約とモデル別確認状況](../exp10104_arch_comparison/README.md#データリークの確認と結果への注記)に従う。評価画像の重複が確認された値と、公開情報では重複が不明な値を区別する。③の train 限定 fine-tuning も、初期 checkpoint の既存重複を解消するものではない。

D0（SmallCap）と D（ViPCap）は自作する比較対象に採用し、検索の効果と ViP module の効果を分ける。SmolVLM-500M-Instruct は R2 の代替候補とする。各方式の自作範囲・既存モデルの利用範囲・採用条件は後述する。

共通split setは [exp10101](../exp10101_dataset_preparation/README.md#image-captioning-共通-split-set) に固定する。Aの正式学習・test結果はexp10104に掲載。

## 対象と比較の前提

| 項目 | 内容 |
|---|---|
| サブタスク | Image captioning（101xx）。画像全体から英語の短い説明文を生成する |
| データ | [exp10101](../exp10101_dataset_preparation/README.md) で準備した COCO Captions・Karpathy split |
| train | 20,000画像・100,054 captions。共通setの学習に使用 |
| val | 1,000画像・5,004 captions。共通setで設定・checkpointを選択 |
| test | 5,000 画像・25,010 captions。条件を固定した後の最終評価に使用 |
| 評価指標 | CIDEr-D を主要指標、BLEU-4・METEOR・ROUGE-L・SPICE を併記。object hallucination は CHAIR_i / CHAIR_s で補助評価 |
| 対象外 | 詳細・長文説明（104xx）、領域説明（102xx）、検索そのもの（201xx）、新規の検出器・セグメンテーションモデルの開発 |

MM-SeR・MetaCaptioner などには長文説明や動画の結果もあるが、その結果を短文 COCO の精度として扱わない。新しい方式は、採用済みデータに適用できるか、追加の画像・アノテーションや teacher が必要かを分けて評価する。

評価コードと前処理・集計規約は [exp10102](../exp10102_evaluation/README.md) を使用する。

## スクラッチ実装と既存モデルの利用方針

モデルの構造を自作することと、全重みをランダム初期化して学習することを区別する。timm・Transformers・PyTorch の標準モデル・演算を使うことは、captioning 全体を完成済みのシステムに置き換えることとは異なる。

| 部分 | 基本方針 | 実験で明記すること |
|---|---|---|
| 画像 backbone | timm または Transformers のモデルを使う。公開の事前学習済み重みを使用可能 | モデル ID・revision・事前学習データ・入力変換・取得する層・凍結範囲 |
| 自作 caption decoder | 自己回帰型はcausal self-attention、拡散型は双方向self-attentionを使い、画像へのcross-attention、FFN、出力headを組み立てる。PyTorch の標準演算・層を利用する | 層数・幅・head 数・語彙・初期値。言語事前学習の有無 |
| 画像と言語の接続部 | projector、cross-attention、query / token compression、refinement connector は原則自作 | 入出力 shape、mask、位置情報、画像 token 数、学習対象パラメータ |
| 事前学習済み LM | 必要な方式では Transformers の LM・tokenizer・重みを利用する。LM の事前学習自体の再現は求めない | captioning 専用接続部との境界、凍結・全体 fine-tuning・LoRA の区分 |
| 学習・生成 | data loader、caption の loss mask、学習 loop、評価への変換は自作。完成 LM の推論は標準 generate API を利用可能 | 自己回帰型のteacher forcing、拡散型のnoise / mask、生成条件、EOS / PAD、prompt、参照文の選び方 |
| 評価 | 指標を独自に近似せず、公式 evaluator と同じ定義を使う | evaluator の版・tokenizer・CIDEr-D の文書頻度・表示倍率 |
| 完成 VLM | 比較対象として checkpoint と標準ライブラリをそのまま利用する | 自作方式の結果と区別し、追加学習の有無・既存の caption 学習を明記 |
| 標準ライブラリで表現できない部分 | 独自実装を第一候補とする。公開実装の利用が必要なら該当モジュールを限定する | 利用元・ライセンス・commit・利用理由・自作部分との差分 |

「スクラッチ実装」と記載する場合も、外部の画像 encoder・LM の学習済み重みを使ったことを省略しない。公開 VLM 全体を追加学習した場合は「公開モデルの fine-tuning」と記載する。

## 手法・モデルの調査

### 近年の captioning 専用手法

| 手法・発表 | 中心となる仕組み | 原論文・公開実装 | COCO 実験との関係・採否 |
|---|---|---|---|
| MM-SeR（CVPR 2026、preprint 2025） | 小型 LM の captioner で初期文を作り、初期文と画像 encoder の複数層の特徴を SeR-Connector に入力して修正文を生成 | [論文](https://arxiv.org/abs/2508.21451)、[CVPR](https://openaccess.thecvf.com/content/CVPR2026/html/Song_MM-SeR_Multimodal_Self-Refinement_for_Lightweight_Image_Captioning_CVPR_2026_paper.html)、[著者公開コード](https://github.com/junha1125/Lightweight-Captioner) | 主要な設計参考。軽量 LM 接続を採用候補、refinement も自作対象として採用する。公開 README は軽量 captioner の training / evaluation を中心とし、refinement は論文からの実装を案内 |
| ViPCap（AAAI 2025） | 検索した説明文の text embedding から Gaussian sampling で候補特徴を作り、画像 patch と類似する候補を選択・融合して visual prompt にする | [論文](https://arxiv.org/abs/2412.19289)、[著者リポジトリ](https://github.com/taewhankim/VIPCAP) | COCO Karpathy と対応する軽量手法。公式 README はコード公開予定のため、論文から自作する比較対象に採用し、不明点と独自設定を記録する |
| RFI（Neural Networks 2025） | 視覚 token の Reduction・Fusion・Insertion により encoder 内で token を圧縮 | [論文](https://doi.org/10.1016/j.neunet.2025.107759) | 自作対象 G として採用。独立 captioner ではなく A への追加モジュールとして比較 |
| MetaCaptioner / CapFlow（ICLR 2026、preprint 2025） | 複数の公開モデルで caption を合成・選別する CapFlow と、それを用いて学習する generalist captioner | [論文](https://arxiv.org/abs/2510.12126)、[著者コード・8B モデル案内](https://github.com/OpenGVLab/MetaCaptioner) | 近年のデータ生成・generalist 化の参考。大規模な合成データ生成と 8B 全体の再学習は初期比較に含めない。COCO CIDEr の最上位という意味ではない |

ViPCap の「14M」は学習するパラメータ数であり、凍結する CLIP・GPT-2 を含むモデル全体のパラメータ数ではない。MM-SeR の公開コードがあることを、refinement 全体の再現コードが公開済みという意味に解釈しない。

### 拡散言語モデルによるcaptioning

| 方式 | 中心となる仕組み・一次資料 | 採否と自作範囲 |
|---|---|---|
| DiffCap（2023） | tokenの連続embeddingを画像条件付きでdenoisingして文章へ戻す。[論文](https://arxiv.org/abs/2305.12144)・[著者リポジトリ](https://github.com/arealgoodname/DiffCap) | Hとして採用。巨大LMを必要としない連続拡散captionerの基準とし、共通画像encoder・語彙・20k trainに合わせて自作する |
| LaViDa（NeurIPS 2025） | 画像encoderと離散拡散LMを接続し、複数位置のtokenを反復更新する。原論文はCOCOで精度と速度を評価。[論文](https://arxiv.org/abs/2505.16839)・[著者実装](https://github.com/jacklishufan/LaViDa) | Iとして生成方式を参考にした小型masked diffusion captionerを採用。原モデル全体の再学習ではなく、画像条件付き双方向decoder・mask復元loss・unmaskingを自作する派生実装 |
| Prefix-diffusion（LREC-COLING 2024） | 画像prefixを連続拡散のdenoisingへ組み込む。[論文](https://aclanthology.org/2024.lrec-main.1134/) | 連続拡散の設計参考。まずH・Iの2方式に絞り、独立した必須候補には増やさない |

HとIは連続／離散拡散を比較する候補であり、小型化した構成での性能は未検証。Iは事前学習済み大規模LMを使う原LaViDaとは初期値・データ量が異なる。sampling step数・生成長・EOS/PAD・timestep別のlossを定義し、精度・文章長・実測時間を併記する。並列token更新でもdenoisingの反復があるため、自己回帰型より高速とは事前に決めない。

### 小型・汎用 VLM と captioning の比較対象

| モデル・系統 | 構造・規模の特徴 | 一次資料 | 採否・位置付け |
|---|---|---|---|
| Qwen3.5-2B（2026） | 画像 encoder と hybrid attention の言語モデルを持つ multimodal conditional generation。画像・文章の入出力を標準ライブラリで扱える | [公式モデル](https://huggingface.co/Qwen/Qwen3.5-2B)、[モデル設定](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json)、[Transformers](https://huggingface.co/docs/transformers/model_doc/qwen3_5) | 新しい小型 VLM の完成モデル参照として採用。自作方式の比較後に、caption の追加学習なしで評価する候補 |
| SmolVLM（2025） | 画像 token を圧縮して小型 LM に入力。256M / 500M など小規模な構成がある | [論文](https://arxiv.org/abs/2504.05299)、[500M Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct)、[Transformers](https://huggingface.co/docs/transformers/model_doc/smolvlm) | Qwen より小さい完成モデルが必要な場合の代替候補。最初から両者を必須にはしない |
| Florence-2（CVPR 2024、preprint 2023） | 画像 encoder と sequence-to-sequence モデル。task token により captioning などを指定する。Base は約 0.23B | [論文](https://arxiv.org/abs/2311.06242)、[Base-ft](https://huggingface.co/microsoft/Florence-2-base-ft)、[Transformers](https://huggingface.co/docs/transformers/model_doc/florence2) | 小型の captioning 参照として採用。最新モデルという理由ではなく、caption task と学習済みモデルの比較基準として残す。ft checkpoint の既存 fine-tuning を含む |
| PaliGemma 2（2024〜2025） | SigLIP-So400m と Gemma 2 を結合し、解像度・LM サイズを変えて task transfer を評価する | [論文](https://arxiv.org/abs/2412.03555)、[3B pt-224](https://huggingface.co/google/paligemma2-3b-pt-224)、[著者の設定・タスク別結果](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/paligemma/README.md) | transfer 学習の参考。pt checkpoint と task fine-tuned checkpoint を区別する。Gemma の条件と追加 fine-tuning を要するため初期候補から外す |
| Qwen3-VL（2025） | 2B からの汎用 VLM。multi-level visual features を LM 側へ接続する設計などを採用 | [論文](https://arxiv.org/abs/2511.21631)、[公式](https://github.com/QwenLM/Qwen3-VL) | Qwen3.5 と重複する完成モデル比較を避け、設計の参照に留める |
| Qwen3.8-27B（2026） | さらに新しい公開 multimodal モデル。27B 級で小型 captioner と規模が大きく異なる | [公式モデル](https://huggingface.co/Qwen/Qwen3.8-27B) | 最新系の確認対象に含めるが、初期比較には採用しない。caption 専用の優位性とローカルの実行可能性を未確認のまま追加しない |

Qwen3.5-2B は最新 Qwen 全体を代表する最大性能モデルではなく、比較を実施する規模を考慮した選定である。VQA・OCR・reasoning の総合ベンチマーク順位を、そのまま短文 captioning の順位には使わない。

### 設計の基礎として残す手法

| 手法 | 実装上の参考にする点 | 一次資料 | 初期比較での扱い |
|---|---|---|---|
| SmallCap（CVPR 2023） | 検索した caption を prompt に入れ、固定 encoder・LM 間の小さな cross-attention を学習する | [論文](https://openaccess.thecvf.com/content/CVPR2023/html/Ramos_SmallCap_Lightweight_Image_Captioning_Prompted_With_Retrieval_Augmentation_CVPR_2023_paper.html)、[著者実装](https://github.com/RitaRamo/smallcap) | ViPCap の比較元。検索の効果と visual prompt の効果を分けるために使用 |
| BLIP-2（ICML 2023） | 固定 vision encoder・固定 LM を Q-Former で接続し、段階的に学習する | [論文](https://arxiv.org/abs/2301.12597) | E として小型 query connector の派生実装を採用。原 BLIP-2 の二段階事前学習とは区別 |
| CoCa（2022） | text-only decoder と画像を見る decoder を組み合わせ、contrastive loss と caption loss を学習する | [論文](https://arxiv.org/abs/2205.01917) | F として decoder・caption/contrastive loss の派生実装を採用。web-scale pretraining は COCO 学習に変更 |
| CapPa（NeurIPS 2023）・LocCa（NeurIPS 2024） | captioner による視覚表現学習と、位置情報を含む pretraining | [CapPa 著者資料](https://google-research.github.io/big_vision/big_vision/configs/proj/cappa/)、[LocCa 論文](https://arxiv.org/abs/2403.19596) | 主な貢献が大規模な視覚事前学習のため、COCO の小規模な decoder 比較と区別する |

2015 年前後の CNN–LSTM 系は、今回の最新系を中心にした方式選定では実装候補に増やさない。基礎手法のうち SmallCap・BLIP-2・CoCa は、最新方式との比較や構造の違いを調べる自作対象にも含める。

### backbone と学習・推論手法を区別する

| 軸 | 手法 | 何を変えるか | 位置付け・出典 |
|---|---|---|---|
| backbone | CLIP / SigLIP 2 | 事前学習済みの画像特徴と token 数・解像度 | caption decoder の構造とは別の比較。最新 encoder の候補は [SigLIP 2](https://arxiv.org/abs/2502.14786)。同じ比較内で無条件に backbone まで変更しない |
| 学習 | Cross-entropy（XE） | 正解 prefix を与えて次の caption token の負の対数尤度を最小化 | 自作方式の最初の共通条件。prompt・画像・PAD token は caption loss の対象から除く |
| 学習 | SCST | sampled caption と greedy caption の CIDEr 系 reward 差を使う policy gradient | 新しいモデル構造ではなく学習方法。[原論文](https://arxiv.org/abs/1612.00563)。XE 後の追加条件として扱い、XE の結果と分ける |
| 推論 | Reward-guided decoding（ICCV 2025） | 視覚との対応を評価する reward を使って生成候補を選ぶ | 学習済み captioner の生成方法の比較。[論文](https://openaccess.thecvf.com/content/ICCV2025/html/Manas_Controlling_Multimodal_LLMs_via_Reward-guided_Decoding_ICCV_2025_paper.html)。追加 reward model の重み・時間も計上。初期比較では保留 |
| 推論 | Vision-Guided Attention（CVPR 2026） | 視覚情報に基づく attention 制御で hallucination を減らす | 完成 MLLM に適用する補助手法。[論文](https://openaccess.thecvf.com/content/CVPR2026/html/Zhao_Tell_Model_Where_to_Look_Mitigating_Hallucinations_in_MLLMs_by_CVPR_2026_paper.html)。自作 caption decoder の必須構成にはしない |

軽量モデルの構成・候補の調査は、別実験の[exp10105](../exp10105_lightweight_models/README.md)にまとめる。

## 実際に比較する候補の選定

候補 ID はこの調査内の識別子であり、将来の exp 番号を予約するものではない。採用は比較対象としての選定を意味し、論文どおりの精度や実行時間を保証するものではない。

| ID | 候補 | 選定 | 自作する部分 | 利用する既存部分 | 比較で明らかにすること |
|---|---|---|---|---|---|
| A | ViT + 自作 autoregressive Transformer decoder | 基準として採用 | caption decoder・画像への cross-attention・学習・生成・評価接続 | timm の事前学習済み画像 encoder。tokenizer は train caption で作るか公開 tokenizer のどちらかを固定 | 言語事前学習に頼らず、COCO の caption で学習する基準。特定の最新論文の再現モデルとはしない |
| B | 小型 LM + 自作 MLP projector（MM-SeR の軽量 captioner を参考） | 主要候補として採用 | projector・画像 token と text token の接続・loss mask・学習制御 | A と同じ画像 encoder、Transformers の OPT-125M・tokenizer・事前学習済み重み | A に対し、小型 LM の言語事前学習と decoder-only 接続を使ったときの品質・学習量・速度の差 |
| C | B + multimodal self-refinement（MM-SeR に基づく） | 採用 | 初期 caption と multi-layer visual features を入力する SeR-Connector、修正用データの構成 | B の encoder・LM | 画像特徴を再利用した修正の効果。caption だけを同じ LM に再入力する条件と比較 |
| D0 | SmallCap 系 captioner | D の比較基準として採用 | retrieval・prompt・縮小 cross-attention | CLIP・GPT-2 | 検索なしとあり、D の ViP 追加前の基準 |
| D | SmallCap + ViPCap の visual prompt | 採用 | train-only caption retrieval、軽量 cross-attention、ViP module | CLIP・GPT-2 の既存実装と重み | retrieval の効果と visual prompt の効果。公式コード未公開部分を原論文から再実装する際の不確定点が残る |
| E | BLIP-2 を参考にした小型 query connector | 採用 | learnable query・attention・projection | B と同じ画像 encoder・OPT-125M | visual prefix と query 圧縮の比較 |
| F | CoCa を参考にした decoder・contrastive learning | 採用 | text-only / multimodal decoder・pooling・対照損失 | A と同じ画像 encoder | 同一構造における contrastive loss 追加の効果 |
| G | RFI 系 visual token refinement | 追加モジュール比較として採用 | Reduction・Fusion・Insertion・重要度推定 | A の encoder block・caption decoder | token 圧縮による精度・速度の差 |
| H | DiffCapを参考にした連続拡散captioner | 採用 | token embedding・denoiser・timestep条件・拡散loss・sampling | Aと同じ画像encoder | 自己回帰生成と連続拡散生成の精度・生成step数の比較 |
| I | LaViDaを参考にした小型masked diffusion captioner | 採用 | 双方向decoder・mask schedule・masked-token loss・反復unmasking | Aと同じ画像encoder。decoderはランダム初期化 | 大規模LMの事前学習を再現せず、離散拡散の生成方式を小型captionerで比較 |
| R1 | Florence-2-base-ft | 完成モデルの参照として採用 | COCO 入力・出力・評価への adapter | 公式 checkpoint と Transformers の実装 | captioning 用の小型公開モデルとの到達差。ft モデルの既存学習を含む参考条件 |
| R2 | Qwen3.5-2B | 完成モデルの参照として採用 | 短文 caption prompt と評価への adapter | 公式 checkpoint・processor・Transformers の実装 | より新しい汎用小型 VLM の短文生成との違い。COCO での追加 fine-tuning なしから比較 |

SmolVLM-500M-Instruct は R2 の代替候補。初期からすべての公開 VLM を追加するのではなく、まず R1・R2 の 2 本を比較対象とする。

### A・B の共通条件と解釈

画像 encoder の初期候補は [timm/vit_base_patch16_clip_224.openai](https://huggingface.co/timm/vit_base_patch16_clip_224.openai)。A・B は同じcheckpoint・384解像度・画像変換・patch tokenを使用し、Aは384入力でencoderの凍結・非凍結を比較する。A は全 patch token を cross-attention で読む decoder、B は projector の出力を decoder-only LM の visual prefix とする。

B の LM は [facebook/opt-125m](https://huggingface.co/facebook/opt-125m) を初期候補とする。125M 程度なら接続部を調べやすく、MM-SeR の軽量 captioner との設計上の対応もある。OPT は最新の LM ではないが、新しい captioning 方式がどの程度小さい LM で成立するかを比較するために選ぶ。重みの利用条件は同モデルのライセンスに従う。

Bのモデル・MLP接続部は実装済み。構成・原論文との差分・実行方法は[exp10104の付録](../exp10104_arch_comparison/README.md#付録)に記載する。学習による精度比較は未実施。

A と B は decoder 構造も初期値も異なるため、その差を言語事前学習だけの効果と断定しない。事前学習の寄与を分離する場合は、B と同じ OPT 構成・tokenizer のランダム初期化を対照条件にする。この対照条件を追加する場合は、exp10104 の構成・学習条件の比較として記録する。

### C・D の実装条件

| 候補 | 事前に確定する条件 | 原論文から変わる部分 |
|---|---|---|
| C | 修正前 caption を作る方法、正解 caption との組み合わせ、SeR-Connector の層・幅・取得特徴、LM を更新する範囲を定める | 原 MM-SeR は大きい CLIP 系 encoder と OPT-125M を用いる。A・B と同じ ViT-B にそろえる条件は縮小した派生実装であり、原論文の再現とは呼ばない |
| C | 論文の pseudo-initial caption は LLM による物体・属性・関係の変更を含む。teacher の有無と生成済みテキストの出所を記録する | train caption への規則的な誤り付加で代用する場合はデータ生成方法の変更。LLM teacher を使う原条件と区別する |
| D | 検索データベースを train 画像・caption だけから作る。train の検索では自分自身の image ID を除外し、val / test の caption を登録しない | ViPCap の原条件は固定 CLIP ViT-B/32・GPT-2。A・B と encoder を合わせた場合は派生条件として報告 |
| D | Gaussian sampling・候補選択・fusion・縮小 cross-attention の定義と不足する設定を確認する | 不明値を独自に決めた場合は README に列挙し、公式実装と同一とはしない |

C は「一度目の文をもう一度書かせる」だけではない。初期文を画像の複数層の特徴と結合する接続部が方式の中心となる。D も「caption を検索して prompt に入れる」だけではなく、検索文から作る特徴を画像 patch と対応させて融合する部分を検証する。

Cの2段階モデル・SeR-Connector・train専用初期文ペアの入力検証は実装済み。原論文からの変更点、Bからの初期化と入力形式は[exp10104の付録](../exp10104_arch_comparison/README.md#付録)に記載する。学習・精度比較は未実施。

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

E・F は最新論文としてではなく、構造と学習目的の異なる論文ベースの比較対象として採用する。G はアーキテクチャ全体の別方式とは区別する。論文の概念を借りた縮小モデルには「〜を参考にした派生実装」と記載し、原論文の事前学習と同等の性能を保証しない。

D0・D の検索索引は Karpathy train のみから作り、学習時には同じ image ID の全 caption を検索候補から除外する。検索条件・索引の容量・検索時間を記録する。C の teacher・修正用テキストにも val / test を混ぜない。

## 論文で報告された値の扱い

| 原論文の条件 | 報告値 | この比較へ持ち込む際の注意 |
|---|---|---|
| ViPCap、COCO test、固定 ViT-B/32・GPT-2 | BLEU-4 37.7、METEOR 28.6、CIDEr 122.9、SPICE 21.9。学習パラメータ 14M | [原論文 Table 1・実験設定](https://arxiv.org/html/2412.19289)。外部事前学習と retrieval を含む。自作の A・B と条件が同じではない |
| MM-SeR、COCO、軽量 captioner と refinement | 基準 CIDEr 129.6 → refinement 133.5。モデル規模は約 450M → 500M | [原論文 Table 3](https://arxiv.org/html/2508.21451)。公式リポジトリは LLaVA-Pretrain の alignment 段階も案内しており、COCO だけの自作学習で同じ値を期待しない |

これらは論文の表示倍率に従う引用値であり、実測結果ではない。B / C の縮小条件の目標値や、全候補の統一順位にはしない。特に total parameters・trainable parameters・外部事前学習データを混同しない。

## 共通の評価設計

| 項目 | 固定・記録する条件 |
|---|---|
| データの比較 | A〜G・D0 の追加学習は原則 COCO Karpathy train。外部 alignment・合成文・teacher を加える場合は別条件として報告 |
| caption の利用 | 学習は画像ごとの複数参照を扱う。評価は各画像の全参照を保持し、1 文だけを取り出した独自評価にしない |
| checkpoint 選択 | val の CIDEr-D を主基準にする。小さな開発 subset の値は full val と別表示 |
| 出力条件 | 英語の短い説明。生成上限、greedy / beam / sampling、EOS、繰り返し抑制を固定。prompt は val で決め test に合わせて変更しない |
| 完成 VLM の task 指定 | Florence は短文の caption task を使う。Qwen は一文の画像説明を要求し、長文説明・reasoning を求めない。思考出力の設定と回答部分の抽出規則を固定 |
| 完成 VLM の解釈 | ②の追加学習なしと③の fine-tuning を対にして比較。外部 pretraining / instruction tuning と、本実験の追加学習を分けて記録し、評価画像の重複・不明を注記する |
| 文章指標 | CIDEr-D、BLEU-4、METEOR、ROUGE-L、SPICE。計算方法・版は [exp00002](../../000_common/exp00002_benchmarks_and_metrics/README.md#共通の文章評価指標) を参照 |
| hallucination | CHAIR_i / CHAIR_s は低い方がよい。正解物体集合には既存 COCO の instance アノテーションと caption を使用し、色・数・関係の誤りとは区別 |
| 学習量 | train 画像数・caption 数・総更新数・実効 batch・学習対象パラメータ数・壁時計時間。epoch 数だけで同条件としない |
| 速度・メモリ | 同じ機器・精度・batch で前処理、encoder、TTFT、全文生成、最大メモリを計測。C は初期生成と修正を合算し、D は検索時間・索引容量も含める |
| backbone 比較 | encoder を変更するときは decoder・学習条件を固定。画像事前学習を含む総合差と、captioning 接続部の差を分ける |

## モデル・特徴の保存容量

次の値は checkpoint を取得した実測容量ではなく、パラメータ数と dtype に基づく**重みだけの概算**。BF16 / FP16 は 1 パラメータ 2 bytes とする。配布 checkpoint の dtype、共有重み、tokenizer、optimizer、activation、KV cache は別に確認する。

| 対象 | 重みだけの容量の目安 | 注意 |
|---|---:|---|
| OPT-125M | 約 0.25 GB | 画像 encoder・自作接続部を含まない |
| Florence-2 Base（約 0.23B） | 約 0.46 GB | task fine-tuned 重みも同じ容量とは限らない |
| SmolVLM-500M | 約 1.0 GB | 500M の公称規模による概算 |
| Qwen3.5-2B | 約 4 GB | 実パラメータ数と配布形式で変わる。実行に必要な GPU メモリとは異なる |
| Qwen3.8-27B 級 | 約 54 GB 以上 | vision 部分などを含む実パラメータ数・配布形式で変わる。初期候補から外す理由の一つ |

保存容量を抑えるため、画像を再コピーせず、patch feature の全画像分のキャッシュは既定で作らない。例えば 196 tokens × 768 次元 × 2 bytes × 113,287 画像だけで約 34.1 GB になり、複数層を保存する C ではさらに増える。D の global embedding の索引とは容量が異なる。

## 実装・再現時に確認する事項

| 対象 | 確認内容 |
|---|---|
| A | causal mask、画像の cross-attention、caption の shift、EOS / PAD、画像を交換したときの生成の変化、少数例での loss の低下 |
| B | visual prefix の埋め込み次元・位置・attention mask、prompt / 画像 token の loss 除外、LM と tokenizer の一致、凍結範囲 |
| C | 一度目の caption と正解 caption の取り違え防止、複数層の token の位置対応、encoder 特徴の再利用、二段生成の時間計測 |
| D | retrieval の image ID による除外、train 以外の参照文の混入防止、sampling seed、検索索引・参照文の保存版 |
| D0 | train-only 索引、同一 image ID の caption 除外、検索なし条件との比較 |
| E | query の attention mask・画像 cross-attention、query 数、B と同じ encoder・LM・更新範囲 |
| F | text-only / multimodal 部の attention mask、正例・負例、同一画像の別 caption を誤って負例にする問題、損失重み |
| G | 保持率・挿入位置、破棄 token の fusion、学習と推論の token 選択、画像 encoder の出力 shape |
| R1 / R2 | checkpoint / processor の revision、標準 Transformers 実装との対応、task token / chat template、生成文字列の抽出、既存 caption 学習の有無 |
| 共通 | checkpoint ごとのライセンス、必要な依存関係、公式 evaluator の版、追加取得物の容量を実行条件として固定 |

依存ライブラリや checkpoint の互換性は、インストール済みのバージョン番号だけでは保証できない。実行時は選定したモデルの設定と標準ライブラリの実装を対応させ、変更が必要な依存関係は実行環境の構成として明記する。

## 結論

自作方式は A → B → C → D0 → D → E → F → G の順に進める。A は基準、B・C は MM-SeR 系、D0・D は検索と visual prompt、E は query connector、F は decoder と対照学習、G は token 圧縮を比較する。各方式の依存部分と論文との差分を確定し、縮小派生実装として実装・学習・評価する。
完成モデルはその後に R1・R2 の zero-shot、同一 checkpoint からの R1-FT・R2-FT の順で比較する。大規模事前学習を再現できなくても、論文の新規部分を自作する比較対象は残す。
