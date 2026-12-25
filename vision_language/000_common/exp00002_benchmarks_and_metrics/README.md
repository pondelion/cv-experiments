# exp00002: タスクごとのベンチマーク・評価指標の調査

## 目的・調査の状態

[exp00001](../exp00001_task_taxonomy/README.md) の候補について、論文で使われるベンチマークと評価の規約を整理する。
タスクごとの採用候補を比較できる状態にし、その後のデータ・評価基盤の実装につなげる。
対応する中分類の番号帯と個別実験は [トップ README](../../README.md#番号体系とサブタスク一覧) に従う。個別実験の小分類は着手時に決定する。

本文はタスク別に「データセット表 → 評価指標表 → 対応する exp 一覧」の順で整理する。データセット表には用途・分割・配布容量・出典を併記し、評価指標表には適用するデータセットを示す。exp は関連する計画への参照であり、章を分ける単位にはしない。

| 項目 | 状態 |
|---|---|
| 計画済みの 11 タスクの代表ベンチマーク・評価規約 | 文献調査を整理済み |
| VQA の派生設定、採否未定の対話・ナビゲーションなど | 関連候補として整理。採用判断は未変更 |
| データの採用・対象の優先順位 | 未決定。下の着手案は提案 |
| 配布ファイル容量 | 公開メタデータ・公式説明で調査済み。展開後容量は未確認 |

「よく使われる」は、原論文・公開実装で比較に使われる代表的な候補という意味であり、論文数の集計や最新順位の調査ではない。
短文・長文、画像・動画、正解領域の有無で標準的な評価が違うため、全タスクに共通する単一のスコアは設けない。

## データセット・評価指標の選定根拠

この README のデータセット候補は、各タスクの原論文・ベンチマーク公開元・評価実装での使用を根拠に挙げたもの。利用論文数の集計による順位ではない。以下を区別する。

- **標準評価**: そのベンチマークの公開規約に従う評価。COCO caption metrics、VQA score、retrieval R@K、LIBERO success rate など。
- **論文で提案された補助評価**: CHAIR、CLIPScore、FaithScore、Winoground、ARO など。元論文の定義を使うが、別データセットの公式標準評価とは呼ばない。
- **未決定の追加評価案**: 長文の網羅率・人手評価など。本 README で必要性を挙げたもの。公式規約を確認・採用するか、独自規約を定義するまで実験値を報告しない。

データセット表の原論文・公式実装はベンチマーク候補を挙げる根拠、ミラーのリンクは配布容量を確認した出所。ミラーが収録する画像 ID・画質・split を検証せず、原論文のデータと同一として採用しない。

## 容量の確認方法と表記

容量は採用判断用の配布ファイルサイズ。原則として GB = 10^9 bytes、MB = 10^6 bytes とし、公式の概数しかない場合はその表記を残す。圧縮ファイル・展開後・画像入り Parquet・アノテーションのみを区別する。展開後容量は未検証。別形式や重複する split を合算しない。COCO などの共通画像は実験間で共有できる。

容量の出典は HTTP Content-Length、公開ファイル一覧、配布元の公称値。取得したメタデータは [HTTP レスポンス](size_metadata.json) と [公開ファイル一覧・容量情報](size_metadata_hf.json) を参照。ミラーは原配布と収録 ID・画質・分割が同一とは限らず、採用前の照合が必要。「判定不能」は確認できない部分と理由を記す。

タスクは何を入力・出力するか、データセットはその学習・評価用データ、精度指標は出力の正しさの測り方を表す。容量はデータの取得条件、時間・メモリは性能の計測項目であり、精度指標とは分ける。

## 共通の評価条件

| 項目 | 記録・固定すること |
|---|---|
| データセットとバージョンの特定 | データセット名、版、annotation の出所、公式 / 論文実装の split 名、対象 ID の一覧 |
| 入力 | 全体画像・領域・動画、解像度、フレーム数、質問・指示、正解領域 / 外部予測領域、OCR・字幕・状態の有無 |
| データ分割の用途 | train = 学習、dev / val = ハイパーパラメータ・モデルの選択、test = 最終評価。test をハイパーパラメータの調整に使わない |
| 重複 | 画像・元動画・対象・シーン単位の重複。COCO / Visual Genome / RefCOCO 系を横断するときも確認 |
| 外部データ | encoder・言語モデルの事前学習、疑似ラベル、追加説明文、検索知識、学習済み検出器・listener |
| 出力 | 正規化前の原文、対象 ID、候補順位、区間の秒数、行動列など。評価用の正規化とは別に、正規化前の出力も保存する |
| 生成条件 | prompt、最大長、beam / sampling、seed、回答抽出、無効出力・切り詰めの扱い |
| evaluator | 元のリポジトリ、commit、tokenizer・辞書・依存物、閾値、集計・丸め、0〜1 / 0〜100 の表示 |
| 比較の区分 | 同じデータ・学習条件での比較 / 公式モデルの参照値 / 別条件の論文値を区別 |

公式 test のラベルが非公開の場合、提出サーバーで得た test スコアと、公開 val をローカル評価したスコアを分ける。
サーバーが現在受け付けるか、配布ファイルがすべて取得できるかは未検証。代替 split を使う場合は公式 test と呼ばない。

## タスク一覧

No. はこの文書内のタスクの通し番号であり、exp 番号とは別。採否未定の候補は 12〜15 に続ける。

| No. | タスク | 大分類番号 | 中分類の番号帯 | データセット・評価環境の候補 |
|---|---|---|---|---|
| 1 | 画像全体の説明（Image captioning） | 1 | 101xx | COCO Captions、Flickr30k、nocaps、VizWiz-Captions、STAIR Captions |
| 2 | 指定領域の説明（Region captioning） | 1 | 102xx | Visual Genome の領域説明、RefCOCOg |
| 3 | 対象を識別する表現の生成（REG） | 1 | 103xx | RefCOCO、RefCOCO+、RefCOCOg |
| 4 | 詳細・長文の画像説明 | 1 | 104xx | DOCCI、Densely Captioned Images(DCI) |
| 5 | 複数領域の説明（Dense image captioning） | 1 | 105xx | Visual Genome、DenseCap の分割・規約 |
| 6 | 視覚的根拠と対応付けた生成（Grounded captioning） | 1 | 106xx | Flickr30k Entities、発展として ActivityNet Entities |
| 7 | 動画・指定クリップの説明（Video captioning） | 1 | 107xx | MSVD、MSR-VTT、VATEX |
| 8 | 時間区間ごとの説明（Dense video captioning） | 1 | 108xx | ActivityNet Captions |
| 9 | 視覚質問応答（VQA） | 1 | 109xx | VQA v2、GQA、OK-VQA、TextVQA、DocVQA、ChartQA、動画 QA |
| 10 | 画像・テキスト相互検索 | 2 | 201xx | Flickr30k、COCO、Winoground、ARO、DCI |
| 11 | 視覚・言語に基づく行動生成（VLA） | 3 | 301xx | LIBERO、CALVIN、SIMPLER。学習候補: OXE、BridgeData V2 |


## 共通の文章評価指標

参照文（reference caption）はデータセットに収録された人手の説明文、生成文（candidate caption）はモデルの出力を指す。n-gram は連続する n 個のトークンである。例えば `a red cup` の 2-gram は `a red` と `red cup`。トークンの分割方法は評価実装に従う。

TF-IDF の TF は文中の n-gram の出現頻度、IDF は参照コーパス内でその n-gram を含む画像数に基づく inverse document frequency。cosine similarity はベクトル u・v の内積をノルムの積で割った `dot(u,v)/(norm(u)×norm(v))` で、ベクトルの方向の近さを測る。CIDEr では画像 1 枚に付く参照文群を文書頻度の集計単位とする。

以下は論文で使われる reference-based metrics。生成文と参照文を比較するもので、画像を直接参照して内容の正誤を判定する指標ではない。

| 指標 | 比較対象・測るもの | 計算方法 | 値の解釈・固定条件 |
|---|---|---|---|
| BLEU-4 | 生成文と参照文の 1〜4-gram の一致 | n ごとに modified n-gram precision を計算する。生成文の各 n-gram の一致数は、参照文中の最大出現数で上限を設ける。`BLEU-4 = BP × exp((log p1 + log p2 + log p3 + log p4) / 4)`。`pn` は n-gram precision、BP は短すぎる生成文への brevity penalty | 0〜1、高い方がよい。4-gram の一致率だけではない。生成文の総トークン数を c、有効参照長を r とすると、c>r で BP=1、0<c≤r で BP=exp(1-r/c)。corpus 集計、参照長の選択、smoothing、tokenizer を固定。[原論文](https://aclanthology.org/P02-1040/) |
| METEOR | 生成文と参照文の unigram alignment。単語の一致と語順 | exact match・語幹・同義語など、設定した規則で単語を対応付ける。対応する単語から precision・recall の重み付き調和平均を計算し、対応が連続しないほど大きくなる fragmentation penalty を適用する | 0〜1、高い方がよい。使用言語・辞書・matching module・パラメータ・corpus 集計を固定。[著者の説明](https://www.cs.cmu.edu/~alavie/METEOR/README.html) |
| ROUGE-L | 生成文と参照文の longest common subsequence（LCS） | 連続していなくても順序が一致する最長のトークン列の長さを L とする。`P = L / 生成文長`、`R = L / 参照文長` から `F = (1+β²)PR / (R+β²P)` を計算する。COCO 実装は参照文ごとの P と R の最大値をそれぞれ使い、β=1.2 | 0〜1、高い方がよい。語順を含む文字列の類似度であり、視覚的な正しさではない。[COCO 実装](https://github.com/tylin/coco-caption/blob/master/pycocoevalcap/rouge/rouge.py) |
| CIDEr | 生成文と各参照文の TF-IDF n-gram ベクトルの類似度 | 1〜4-gram の出現頻度に IDF を掛けてベクトル化する。n ごとに生成文と各参照文の cosine similarity を求め、参照文について平均し、さらに n=1〜4 の結果を平均する。多くの画像の説明に現れる n-gram は IDF により重みが小さくなる | 高い方がよい。IDF を計算する参照コーパス・参照数・表示倍率を固定。[原論文](https://openaccess.thecvf.com/content_cvpr_2015/html/Vedantam_CIDEr_Consensus-Based_Image_2015_CVPR_paper.html) |
| CIDEr-D | CIDEr を基に、n-gram の過剰反復と文長差の影響を補正した類似度 | 参照文の n-gram 重みで生成側の寄与を clipping し、生成文と参照文の長さの差に Gaussian penalty を適用する。COCO 実装では参照文・n の平均後に 10 倍する | 高い方がよい。CIDEr と同じ名前で報告されることがあるため、実装と sigma（Gaussian penalty の幅。COCO 実装の既定値は 6）・倍率を明記。Accuracy のような百分率ではない。[COCO 実装](https://github.com/tylin/coco-caption/blob/master/pycocoevalcap/cider/cider_scorer.py) |
| SPICE | 生成文と参照文から抽出した scene graph の semantic tuple の一致 | object・attribute・relation の tuple 集合を作り、対応する tuple 数から precision と recall、`F1 = 2PR / (P+R)` を計算する。例えば `(cup, red)`、`(person, holding, cup)` | 0〜1、高い方がよい。scene graph parser と同義語処理に依存する。画像から正解を再判定する指標ではない。[原論文](https://arxiv.org/abs/1607.08822) |

BLEU・METEOR・ROUGE-L・SPICE を 100 倍して表示する論文もある。CIDEr の実装内倍率と、論文の表示倍率は別に記録する。異なる指標同士の数値の大小は比較しない。

出典・評価実装: [COCO caption 評価コード](https://github.com/tylin/coco-caption)。共通の記号は、precision = 正しい予測数 / 予測数、recall = 正しい予測数 / 正解数、F1 = precision と recall の調和平均。ただし何を 1 件と数えるかは指標ごとに異なる。

## 1. 画像全体の説明（Image captioning）

評価条件の案: COCO の論文用 split + 別ドメインの補助評価。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| COCO Captions | 1 画像に複数の人手で記述した説明文。短文 captioning の主要な比較対象<br>Karpathy split の val / test は各 5,000 画像という規約が広く使われる。COCO 2014 / 2017 の公式分割とは区別する<br>[分割・annotation の配布元](https://cs.stanford.edu/people/karpathy/deepimagesent/)、[公式 caption 評価](https://github.com/tylin/coco-caption) | train 画像 ZIP 13.51 GB、val 6.65 GB、合計 20.16 GB。trainval アノテーション ZIP 252.87 MB | アノテーション込み約 20.41 GB。VQA の test2015 画像は別途 13.27 GB。[公式配布](https://cocodataset.org/#download) |
| Flickr30k | 約 31K 画像、各画像に 5 文。COCO 以外の比較候補<br>一般的な論文用 val / test は各 1,000 画像。画像 ID の manifest と参照文を固定する<br>[論文と分割の公開元](https://cs.stanford.edu/people/karpathy/deepimagesent/) | 画像 TAR 4.44 GB、分割・説明 JSON 38.32 MB | 選択した 2 ファイルで約 4.48 GB。[公開ミラー](https://huggingface.co/datasets/cjc/flickr30k/tree/main) |
| nocaps | 未知の対象を含む画像の説明。Open Images 由来の評価画像<br>in-domain / near-domain / out-of-domain を分ける。追加の画像 caption 対の使用条件と事前学習条件をそろえる<br>[nocaps](https://nocaps.org/) | 画像入り Parquet 全体 4.76 GB（val 1.42 GB、test 3.34 GB） | HF 自動変換のメタデータ値。元アノテーション約 8.55 MB と画像容量を混同しない。[公開データ](https://huggingface.co/datasets/HuggingFaceM4/NoCaps) |
| VizWiz-Captions | 視覚障害のある利用者が撮った画像の説明。撮影条件が異なる補助評価<br>低品質画像・定型文など、正解として数える caption の公式フィルタを確認する<br>[VizWiz captioning](https://vizwiz.org/tasks-and-datasets/image-captioning/) | 公式画像 ZIP: train 11.30 GB、val 3.49 GB、test 3.98 GB、計 18.76 GB | caption アノテーションの容量は判定不能。画像入り HF 版 7.45 GB は val / test のみで train を含まない。[公式](https://vizwiz.org/tasks-and-datasets/image-captioning/)、[ミラー](https://huggingface.co/datasets/lmms-lab/VizWiz-Caps/tree/main/data) |
| STAIR Captions | 日本語 caption。COCO 由来で英語との画像 split をそろえる | 画像入り Parquet 20.132 GB（train 13.495 GB、val 6.636 GB） | 元配布のアノテーションファイルは配布先に接続できず、容量を確認できない。Parquet は COCO 画像を含むため既存画像と重複し得る。[公開ミラー](https://huggingface.co/datasets/shunk031/STAIR-Captions/tree/main/v1.2.0) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| CIDEr / CIDEr-D | COCO Captions、Flickr30k、nocaps、VizWiz-Captions。標準的な caption 評価 | TF-IDF n-gram ベクトルによる生成文と参照文の cosine similarity。CIDEr-D は clipping・文長差の penalty を追加。上の共通定義を参照 | 高い方がよい。実装・文書頻度・参照数・倍率を固定 |
| SPICE、BLEU-4、METEOR、ROUGE-L | 同上。併記する文章評価指標 | 順に semantic tuple の F1、n-gram precision、unigram alignment、LCS に基づく指標。共通定義を参照 | いずれも高い方がよい。画像中の事実の正しさを直接測るものではない |
| 日本語の文章指標 | STAIR Captions。採用時に公式規約を確認 | CIDEr・BLEU などを日本語の参照文と比較して計算。tokenizer・分かち書き・参照文を固定 | 英語スコアと直接比較しない |
| CHAIR_i | COCO。論文で提案された object hallucination の補助指標 | 画像に存在しない物体への言及数 / 生成文中の全物体言及数。存在判定は segmentation アノテーションと人手 caption から作る正解物体集合に基づく | 0〜1、低い方がよい。色・数・関係の誤りは対象外 |
| CHAIR_s | 同上 | 画像に存在しない物体への言及を 1 件以上含む生成文数 / 全生成文数 | 0〜1、低い方がよい。対象語彙・同義語の処理を固定 |

**主な指標**: CIDEr を主要候補にし、SPICE、BLEU-4、METEOR、ROUGE-L を併記する。
CIDEr / CIDEr-D の呼び名だけで同じ実装と判断せず、実際のコード・文書頻度の計算対象・倍率を記録する。
英語版では PTBTokenizer などの前処理も比較条件。小規模な subset で計算した値を公式全体の値と直接並べない。
[評価コードと参照論文](https://github.com/tylin/coco-caption)

**補助評価**: CHAIR はobject hallucination（画像に存在しない物体への言及）を測る補助指標。CHAIR_i は全物体言及に占める誤った物体言及の割合、CHAIR_s は誤った物体言及を含む生成文の割合で、低い方がよい。
対象語彙・同義語処理・正解の定義に依存し、色・動作・関係・長文全体の真偽を代表しない。
[CHAIR 原論文](https://aclanthology.org/D18-1437/)

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 101xx | Image captioning の番号帯。以降の小分類は着手時に決定 |
| [exp10101](../../101_image_captioning/exp10101_dataset_preparation/README.md) | COCO Captions・Karpathy split のデータ準備。配置・対応確認済み |
| [exp10102](../../101_image_captioning/exp10102_evaluation/README.md) | Image captioning の評価指標・前処理・集計方法の固定と評価コードの実装。公式 scorer との一致と実データの少数サンプルで検証 |
| [exp10103](../../101_image_captioning/exp10103_methods_survey/README.md) | 最新系を中心とする手法・モデルの調査と比較候補の選定。スクラッチ実装範囲と公開モデルの利用範囲を整理 |
| [exp10104](../../101_image_captioning/exp10104_arch_comparison/README.md) | COCO Captions・Karpathy split と共通評価による、自作方式の実装・学習、学習済みモデルの zero-shot と fine-tuning の 3 区分の比較。既存学習による評価データの重複を確認・注記 |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 2. 指定領域の説明（Region captioning）

評価条件の案: 正解領域を入力して説明生成だけを測る。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| Visual Genome(VG) の region descriptions | 領域の枠と短い説明。属性・関係を含む<br>画像と正解の枠を与え、1 領域ごとに生成文を評価する<br>[DenseCap のデータ・前処理・評価](https://github.com/jcjohnson/densecap) | 公式公称: 画像 ZIP 9.2 GB + 5.47 GB、領域説明 712.07 MB、画像メタデータ 17.62 MB | 合計の目安約 15.4 GB。公式表記の単位であり実測・展開後容量ではない。DenseCap の追加前処理データは別。[公式](https://visualgenome.org/api/v0/api_home.html) |
| RefCOCOg | COCO 内の対象と比較的長い指示表現<br>領域を与えた生成の比較にも使われる。ただし本来は対象の識別表現で、一般の説明との違いを明記する<br>[アノテーション API](https://github.com/lichengunc/refer)、[領域生成評価の例: DynRefer](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_DynRefer_Delving_into_Region-level_Multimodal_Tasks_via_Dynamic_Resolution_CVPR_2025_paper.pdf) | アノテーションのみ Parquet: 45.97 MB | 別途 COCO train2014 画像 13.51 GB。元 UNC 配布先に接続できず、ZIP 容量を確認できない。ミラーの split・schema の照合が必要。[RefCOCO](https://huggingface.co/datasets/jxu124/refcoco/tree/main/data)、[+](https://huggingface.co/datasets/jxu124/refcoco%2B/tree/main/data)、[g](https://huggingface.co/datasets/jxu124/refcocog/tree/main/data) |

採用した RefCOCO 系データセットのアノテーションと対応する COCO 画像だけを使う。

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| METEOR、CIDEr | VG の region descriptions、RefCOCOg。領域説明の論文で用いる評価 | 入力した各領域の生成文を、その領域に付いた参照文と比較する。指標自体の計算は共通定義と同じ | 高い方がよい。領域ごとの平均と画像ごとの平均を区別。box AP は説明生成の精度指標にしない |

指標は領域ごとの METEOR・CIDEr が候補。枠が入力なので、box AP を説明生成器の主要精度にはしない。
領域単位の平均と、画像単位に集約した平均は区別する。領域サイズ別・物体名 / 属性 / 関係の種類別に誤りを集計する。
VG は公開版・前処理・split が研究ごとに異なるため、「VG」とだけ書いてデータ件数や値を比較しない。
領域を切り出すだけか、全体画像と座標を与えるかでも、利用できる文脈が違う。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 102xx | Region captioning（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 3. 対象を識別する表現の生成（REG）

評価条件の案: データと候補集合を固定した識別性評価。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| RefCOCO | 短い表現で複数の候補から対象を識別<br>`unc` などの split 名を明記。testA / testB をまとめず内訳も残す | アノテーションのみ Parquet: 38.90 MB | 別途 COCO train2014 画像 13.51 GB。元 UNC 配布先に接続できず、ZIP 容量を確認できない。ミラーの split・schema の照合が必要。[RefCOCO](https://huggingface.co/datasets/jxu124/refcoco/tree/main/data)、[+](https://huggingface.co/datasets/jxu124/refcoco%2B/tree/main/data)、[g](https://huggingface.co/datasets/jxu124/refcocog/tree/main/data) |
| RefCOCO+ | 位置を直接表す言葉に制約がある収集設定。外見などによる識別<br>RefCOCO とは別のアノテーション。両者の名前を省略しない | アノテーションのみ Parquet: 39.77 MB | 別途 COCO train2014 画像 13.51 GB。元 UNC 配布先に接続できず、ZIP 容量を確認できない。ミラーの split・schema の照合が必要。[RefCOCO](https://huggingface.co/datasets/jxu124/refcoco/tree/main/data)、[+](https://huggingface.co/datasets/jxu124/refcoco%2B/tree/main/data)、[g](https://huggingface.co/datasets/jxu124/refcocog/tree/main/data) |
| RefCOCOg | より長い表現や文脈・関係の利用<br>`google` と `umd` を区別。API は画像重複のない train / val / test を持つ `umd` を推奨 | アノテーションのみ Parquet: 45.97 MB | 別途 COCO train2014 画像 13.51 GB。元 UNC 配布先に接続できず、ZIP 容量を確認できない。ミラーの split・schema の照合が必要。[RefCOCO](https://huggingface.co/datasets/jxu124/refcoco/tree/main/data)、[+](https://huggingface.co/datasets/jxu124/refcoco%2B/tree/main/data)、[g](https://huggingface.co/datasets/jxu124/refcocog/tree/main/data) |

採用した RefCOCO 系データセットのアノテーションと対応する COCO 画像だけを使う。

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| METEOR、CIDEr | RefCOCO / + / g。文章評価 | 生成した referring expression と、同じ対象の参照表現を比較。共通定義を参照 | 高い方がよい。文章の類似度だけでは対象を識別できるか分からない |
| Listener accuracy | 同上。speaker-listener 系の論文で使う識別性能の評価 | 生成表現と画像内の候補集合を固定 listener に与え、listener が指定対象を選んだ件数 / 評価した表現数 | 0〜1、高い方がよい。listener の重み・学習データ、候補の出所・数を固定 |
| 人手の対象識別正解率 | 同上。追加する場合の評価案 | 人が生成表現から指定対象を正しく選んだ件数 / 評価した表現数 | 0〜1、高い方がよい。表示・候補・制限時間・回答不能の扱いは未決定 |

適用データセット: RefCOCO、RefCOCO+、RefCOCOg。

出典: [公式 API と split の説明](https://github.com/lichengunc/refer)、[REG / comprehension の原論文](https://arxiv.org/abs/1608.00272)、[speaker-listener の公開実装](https://github.com/lichengunc/speaker_listener_reinforcer)。

文章の類似度が高くても、同じ特徴の物体が複数あれば識別できない。
listener と生成器を共同学習する実験では、独立した listener・人手も使い、共同学習した listener への適合だけで、他のモデルや人にも対象を識別できると判断しない。
REC の正解率は、予測枠と正解枠の IoU が閾値を超えた割合である。これは REG の生成表現の METEOR・CIDEr や listener accuracy とは異なる。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 103xx | REG（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 4. 詳細・長文の画像説明

評価条件の案: 人手で記述した長文を基準に atomic fact（単独で真偽を判定できる記述）単位の評価を設計。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| DOCCI | 約 15K 画像に人手の長い英語説明。空間関係・数・文字などの細部を含む<br>長文の学習・評価の主要候補。公開の train / test を使い、必要な dev は train 側から確保<br>[DOCCI](https://google.github.io/docci/) | 画像 tar.gz 7.593 GB、説明 JSONL 11.00 MB、計約 7.604 GB | 公式の画像 7.1 GB 表記はGiB（2^30 bytes）換算値に近い。[公式](https://google.github.io/docci/) |
| Densely Captioned Images(DCI) | 7,805 画像の詳細説明と領域に対応する説明<br>長文・局所説明の候補。人手で記述した説明文と、LLM による要約・負例を区別する<br>[DCI](https://github.com/facebookresearch/DCI) | アノテーション tar.gz 870.56 MB | 別途 SA-1B の sa_000138.tar が必要。その画像アーカイブの容量は認証付き配布で未確認のため総量は判定不能。SA-1B 全体は不要。[公式](https://github.com/facebookresearch/DCI) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| CLIPScore | DOCCI・DCI への適用候補。論文で提案された reference-free 補助指標 | CLIP の画像ベクトル v と生成文ベクトル c の cosine similarity を用い、原実装は `2.5 × max(cos(v,c),0)`。画像ごとの値を平均 | 原実装は 0〜2.5、高い方がよい。CLIP・prompt・入力長を固定。細部の正誤を保証しない |
| RefCLIPScore | 同上。参照文を使う補助指標 | CLIPScore と、生成文・各参照文の CLIP text embedding の cosine similarity の最大値を調和平均する | 高い方がよい。参照文数・CLIP の版・正規化を固定 |
| FaithScore | 同上。論文で提案された factuality の補助指標 | 生成文から画像について検証できる atomic fact を抽出し、画像によって支持されると検証器が判定した fact 数 / 抽出した fact 数を計算 | 0〜1、高い方がよい。fact 抽出器・検証器・prompt に依存し、人手判定そのものではない |
| 人手による事実の正解率 | 独自の追加評価案。公式標準指標ではない | 生成文から抽出した検証対象の記述について、画像と一致した記述数 / 判定対象の記述数 | 高い方がよい。判定不能の扱い・対象の分割規則は未決定 |
| 人手による情報の網羅率 | 独自の追加評価案。公式標準指標ではない | 事前に作った必要情報の正解リストについて、生成文が正しく説明した項目数 / 正解リストの項目数 | 高い方がよい。正解リストと重複・曖昧さの判定規則は未決定 |

CLIPScore / RefCLIPScore の計算式は [著者実装](https://github.com/jmhessel/clipscore/blob/main/clipscore.py) に基づく。これらを DOCCI・DCI の公式な統一標準指標と位置付けるものではない。

適用データセット: DOCCI、DCI。短文向け指標は補助とし、以下の評価を分ける。

**この調査では、DOCCI・DCI に共通する公式の単一標準指標として採用するものは未決定。** 短文向けの CIDEr などは補助にし、事実性・網羅性・重複・曖昧さを分ける。
DCI の公開実験には画像・caption の照合や負例選択があり、その正解率を長文生成の精度と呼ばない。

出典: [CLIPScore](https://arxiv.org/abs/2104.08718)、[FaithScore](https://aclanthology.org/2024.findings-emnlp.290/)。
細かい事実の正確さと、どれだけ必要な情報を説明したかを両方測る。記述を減らせば hallucination rate が下がる場合があるため、必要な情報の欠落も評価する。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 104xx | 詳細・長文説明（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 5. 複数領域の説明（Dense image captioning）

評価条件の案: 正解領域を入力する条件と固定した外部検出器の予測領域を使う条件の評価結果を分ける。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| Visual Genome / DenseCap | Visual Genome に基づく領域と説明の組。DenseCap の前処理・分割を固定 | 公式公称: 画像 ZIP 9.2 GB + 5.47 GB、領域説明 712.07 MB、画像メタデータ 17.62 MB | 合計の目安約 15.4 GB。公式表記の単位であり実測・展開後容量ではない。DenseCap の追加前処理データは別。[公式](https://visualgenome.org/api/v0/api_home.html) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| METEOR、CIDEr（正解領域を入力） | VG / DenseCap。説明生成だけを比較する条件 | 正解領域ごとに生成文と参照文を比較。文章指標の定義は共通節を参照 | 高い方がよい。標準 dense captioning mAP とは別に報告 |
| Dense captioning mAP | VG / DenseCap。標準評価規約 | 予測を confidence 順に並べ、正解との領域 IoU と説明の METEOR が両方閾値を満たす対応を TP とする。重複対応や条件を満たさない予測は FP。各閾値組で recall=0〜1 の 101 点の interpolated precision を平均して AP とし、閾値組について平均。IoU は予測枠と正解枠の共通面積 / 和集合面積 | 高い方がよい。DenseCap の IoU 閾値 0.3 / 0.4 / 0.5 / 0.6 / 0.7、METEOR 閾値 0 / 0.05 / 0.1 / 0.15 / 0.2 / 0.25 の 30 組で平均。正解領域固定の文章評価とは別 |

| 条件 | 測るもの | 結果の名前・扱い |
|---|---|---|
| 正解の複数領域を入力 | 各領域の説明、重複・矛盾・網羅性 | 領域固定の caption 評価。標準 dense captioning の mAP と同列にしない |
| 固定した外部の予測領域を入力 | 領域の誤りも含む全体の品質 | 外部検出結果のファイル・正解領域との matching・NMS・confidence score の計算規則を記録し、公式 mAP で測る条件を固定 |
| 検出器の学習・改善 | 領域自体の発見 | 個別の物体検出側の担当。ここでは新規実装しない |
主要候補は Visual Genome に基づく DenseCap のデータと評価。
標準タスクは枠の位置と説明の両方を出すため、IoU と文章の METEOR の両条件で予測の正しさを決め、閾値を変えた AP を平均する。
同じ名前の mAP でも、通常の物体検出 AP・COCO mask AP とは異なる。
[DenseCap 原論文・方式](https://cs.stanford.edu/people/karpathy/densecap/)、[公式評価実装](https://github.com/jcjohnson/densecap)、[閾値・AP の計算コード](https://github.com/jcjohnson/densecap/blob/master/eval/eval_utils.lua)

公式コードは METEOR の外部プログラムと旧バージョンの実行環境に依存する。評価実装を移植する場合は、同じ入力に対する評価値が公式実装と一致することを確認する。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 105xx | Dense image captioning（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 6. 視覚的根拠と対応付けた生成（Grounded captioning）

評価条件の案: 画像版の公開規約を固定する。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| Flickr30k Entities | 画像の説明中の句と枠の対応。画像 grounded captioning の代表候補<br>通常の文章指標に、生成語句と領域の対応を加える<br>[データ原論文](https://arxiv.org/abs/1505.04870)、[GVD 公開実装](https://github.com/facebookresearch/grounded-video-description) | 著者配布の前処理アノテーション tgz 34.45 MB | Flickr30k 画像は別途。検出器で抽出済みの特徴 HDF5 は任意で 14.13 GB、アノテーションと混同しない。[配布実装](https://github.com/aimagelab/show-control-and-tell) |
| ActivityNet Entities | 動画内の説明と物体の枠アノテーション。動画への発展候補<br>動画の文章評価と語句の領域対応を、それぞれの指標と統合指標で評価する<br>[Grounded Video Description 原論文](https://arxiv.org/abs/1812.06587) | cleaned train / val アノテーション JSON 17.13 MB | 元動画は別途。任意の ROI 特徴 tar.gz 181.14 GB、hidden-test 用 16.34 GB、検出 HDF5 3.36 GB。[公式](https://github.com/facebookresearch/ActivityNet-Entities) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| CIDEr、SPICE、BLEU-4、METEOR、ROUGE-L | Flickr30k Entities、ActivityNet Entities。文章生成の評価 | 生成文と参照文を比較する。共通の文章評価指標を参照 | 高い方がよい。語句の領域対応の精度は測らない |
| F1_all | 同上。GVD の生成文に対する localization 評価 | 生成文の物体語数 A、参照文の物体語数 B、語の予測と領域対応が両方正しい数 E から `P=E/A`、`R=E/B`、`F1=2PR/(P+R)` | 0〜1、高い方がよい。領域正解は原論文で IoU > 0.5。物体クラスごとに算出して平均 |
| F1_loc | 同上。語を正しく生成した場合の localization 評価 | 生成文・参照文で正しく対応した物体語の数を C・D として `P=E/C`、`R=E/D` の F1 を計算。E は語と領域が両方正しい数 | 0〜1、高い方がよい。語の生成誤りを除いた領域対応を評価する |

計数とクラス平均は [GVD 原論文 Appendix A.2](https://arxiv.org/html/1812.06587#A2) に従う。同じ物体クラスの重複語の扱い・対象語彙・未予測クラスを 0 とする規則も固定する。

GVD の生成文に対する localization 評価では、F1_all は語の生成と領域の対応の両方、F1_loc は正しく生成できた物体語に限定して領域対応を評価する指標として使われる。
対象語彙・生成語の照合・IoU 閾値・正解句からの抽出は、採用実装の規約を使う。
検出候補の有無で上限が変わるため、候補集合と、正解語句を与えるか生成するかを記録する。
文章が正しいこと、対応が正しいこと、領域自体が正しいことを分けて結果に残す。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 106xx | Grounded captioning（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 7. 動画・指定クリップの説明（Video captioning）

評価条件の案: 単一クリップを説明。字幕・音声の有無を固定。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| MSVD(YouTube2Text) | 慣用の 1,970 クリップ版では train / val / test = 1,200 / 100 / 670<br>小規模な短い動作説明。元コーパスと利用可能クリップ版の違いを明記する<br>[収集の原論文](https://aclanthology.org/P11-1020/)、[分割を用いた論文](https://shadow.merl.com/publications/docs/TR2017-183.pdf) | YouTubeClips.tar 1.856 GB | TAR の配布容量。字幕・分割アノテーションは別。[配布元](https://www.cs.utexas.edu/~ml/clamp/videoDescription/) |
| MSR-VTT | 10,000 クリップ、約 200K 文。captioning の一般的な分割は 6,513 / 497 / 2,990<br>検索用の 1K test 規約と混ぜない<br>[Microsoft Research の原論文](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/cvpr16.msr-vtt.tmei_.pdf) | ミラーの動画 ZIP 2.189 GB | 検索用 7K / 9K / 1K split 情報を含む配布。captioning 全 10K と ID・解像度が同じか未検証。[ミラー](https://huggingface.co/datasets/friedrichor/MSR-VTT/tree/main) |
| VATEX | 約 41.3K クリップ、英語・中国語の説明<br>言語・公開版・challenge の年と分割を固定する<br>[VATEX](https://eric-xw.github.io/vatex-website/) | 公式公称のアノテーション: train 57.3 MB、val 6.6 MB、public test v1.1 4.9 MB、private test 情報 0.26 MB | 元動画は YouTube の取得条件・欠損で変わり総量判定不能。ミラー raw_videos フォルダは公称 89.1 GB、公式配布との収録 ID・画質・分割の一致は未確認。公式配布の抽出済み特徴 3.0 GB のリンクは現在 404。[公式配布](https://eric-xw.github.io/vatex-website/download.html)、[ミラー](https://huggingface.co/datasets/VLM2Vec/VATEX/tree/main/raw_videos) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| CIDEr、METEOR、BLEU-4、ROUGE-L | MSVD、MSR-VTT、VATEX。単一クリップの標準的な文章評価 | クリップの生成文を、そのクリップに付いた参照文と比較する。計算定義は共通節を参照 | 高い方がよい。字幕・音声を使う条件、言語、split を固定 |

CIDEr・METEOR・BLEU-4・ROUGE-L を主要候補とする。字幕・音声を使うモデルと視覚だけのモデルは別条件。
動画の取得不能・削除が起こるため、後で取得した ID と欠損を記録し、欠損を除いた独自 subset を公式全件と呼ばない。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 107xx | Video captioning（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 8. 時間区間ごとの説明（Dense video captioning）

評価条件の案: 正解区間と予測区間を分ける。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| ActivityNet Captions | 長い動画に開始・終了時刻と出来事の説明が付く。[公開元](https://cs.stanford.edu/people/ranjaykrishna/densevid/) | アノテーション ZIP 2.69 MB | 元動画は YouTube・画質・欠損で変動し総量判定不能。特徴やフレームの保存容量は別。[公式](https://cs.stanford.edu/people/ranjaykrishna/densevid/) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| tIoU 別の METEOR・CIDEr など | ActivityNet Captions。公式 densevid_eval | tIoU = 予測区間と正解区間の共通時間長 / 和集合の時間長。tIoU 閾値ごとに対応する区間の生成文を参照文と比較し、公式規約で集計 | 高い方がよい。既定閾値 0.3 / 0.5 / 0.7 / 0.9。tIoU 自体は文章の正しさを測らない |
| SODA_c | 同上。論文で提案された統合評価 | 各予測・正解の区間対に `tIoU × METEOR` などの重みを付け、時系列順を保つ一対一対応で重みの合計 W を最大化。`P=W/予測区間数`、`R=W/正解区間数` の F1 を計算 | 高い方がよい。文章指標・複数参照の処理・表示倍率を固定 |
| Temporal proposal precision / recall | 同上。区間予測の評価 | precision は閾値以上の tIoU で正解と対応する予測区間の割合、recall は閾値以上で予測区間に対応する正解区間の割合 | 0〜1、高い方がよい。文章を評価しない。閾値・提案数・複数対応規則を固定 |
| 正解区間での文章評価 | 同上。説明生成だけを比較する条件 | 区間予測を行わず、正解区間に対して生成した文の METEOR・CIDEr などを計算 | 高い方がよい。予測区間を使った評価と分ける |

SODA_c の計算は [著者実装](https://github.com/fujiso/SODA/blob/master/soda.py) に基づく。

適用データセット: ActivityNet Captions。正解区間と予測区間の条件を分ける。

主要候補は ActivityNet Captions。長い動画に、開始・終了時刻と説明文の組が付いている。
モデルは複数の出来事を見つけて説明するため、文だけを生成する条件より、区間の提案・分割の影響が増える。
[データ原論文・公開元](https://cs.stanford.edu/people/ranjaykrishna/densevid/)

出典: [公式 densevid_eval](https://github.com/ranjaykrishna/densevid_eval)、[tIoU の既定値を確認したコード](https://raw.githubusercontent.com/ranjaykrishna/densevid_eval/master/evaluate.py)、[SODA](https://github.com/fujiso/SODA)。
`val_1` / `val_2` の参照と、評価器の提案数・出力倍率を固定する。METEOR や CIDEr という同名の値でも、クリップ captioning と直接比較しない。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 108xx | Dense video captioning（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 9. 視覚質問応答（VQA）

評価条件の案: まず基本設定を選び、派生設定を分けて比較。採用は未確定。

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| VQA v2 | 自然画像についての短い回答。yes/no・数・その他<br>10 人の回答を使う公式 VQA score。種類別の内訳も出す<br>train / val と test-dev / test-std を区別。val の答えは公開、test は提出型<br>[データ](https://visualqa.org/download.html)、[公式評価](https://visualqa.org/evaluation.html) | train / val の質問・回答 ZIP 合計 42.96 MB | COCO train / val 画像込み約 20.20 GB。test は画像・質問を追加。[公式](https://visualqa.org/download.html) |
| GQA | 属性・関係・複数段の構成的な推論<br>Balanced の Accuracy、補助に consistency・validity・plausibility など<br>full / balanced を区別。公式は開発時の test-dev 利用と VG 特徴の val 重複に言及<br>[公式評価](https://cs.stanford.edu/people/dorarad/gqa/evaluate.html) | 画像 ZIP 21.818 GB。公式公称の質問 ZIP 1.4 GB、scene graph 42.7 MB | 質問 ZIP の HEAD は 503 で現サイズ未確認。採用する balanced / full と不要な特徴を分ける。[公式](https://cs.stanford.edu/people/dorarad/gqa/download.html) |
| OK-VQA | 画像だけでは足りない外部知識の利用<br>公開の評価器に従う soft accuracy<br>知識をモデル内部に持つ / 外部から検索する条件を区別<br>[OK-VQA](https://okvqa.allenai.org/) | train / val 質問・回答 ZIP 合計 1.43 MB | COCO 画像が別途必要。全 train / val 画像を取得するなら 20.16 GB を共有。[公式](https://okvqa.allenai.org/) |
| TextVQA | 自然画像内の文字を読んで答える<br>公式 VQA 系の回答スコア<br>外部 OCR の文字列・枠・特徴を入力するかを明記。[公式サイト](https://textvqa.org/) | 画像入り Parquet 8.098 GB（train 6.215、val 0.920、test 0.963 GB） | OCR の追加配布物は含めない。[ミラー](https://huggingface.co/datasets/lmms-lab-encoder/textvqa/tree/main/data) |
| DocVQA(Single Document VQA) | 文書画像から答えの文字列を読む<br>ANLS(Average Normalized Levenshtein Similarity)<br>文書コレクション検索などの別タスクと区別。[公式データ](https://www.docvqa.org/datasets/docvqa)、[原論文](https://arxiv.org/abs/2007.00398) | DocVQA フォルダの画像入り Parquet 9.556 GB（train 7.393、val 1.056、test 1.107 GB） | リポジトリ全体には別設定もあるため合計しない。[ミラー](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/main/DocVQA) |
| ChartQA | 図表の値・関係・演算について答える<br>数値の誤差を許容する relaxed accuracy<br>human / augmented の内訳、画像のみ / 元表ありを区別。[公式実装](https://github.com/vis-nlp/ChartQA)、[原論文](https://aclanthology.org/2022.findings-acl.177/) | 画像入り Parquet 964.10 MB（train 844.97、val 50.23、test 68.90 MB） | 元の表・追加 OCR などは別。[公開データ](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/main/data) |
| NExT-QA | 動作の理由・時間関係・描写などの質問<br>選択式では Accuracy と質問種別の内訳。自由回答版と区別<br>[NExT-QA](https://github.com/doc-doc/NExT-QA) | 元配布 NExTVideo.zip 24.25 GB。別ミラー videos.zip 6.485 GB | 元配布は Drive の公開ファイル情報で確認。ミラーとの画質・収録範囲の一致は未検証。ミラー OE アノテーション 3.08 MB。[公式](https://github.com/doc-doc/NExT-QA)、[ミラー](https://huggingface.co/datasets/lmms-eval/NExTQA/tree/main) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| VQA score | VQA v2、TextVQA。複数の人手回答による公式評価 | モデルの回答 a を正規化する。10 人の正解回答から 1 人ずつ除いた 10 通りについて、残り 9 人中で a と一致する人数 m を数え、`min(m/3,1)` を計算して平均。質問ごとの得点を全質問で平均 | 0〜1、高い方がよい。1 / 2 / 3 / 4 人以上の一致は 0.3 / 0.6 / 0.9 / 1.0 |
| Soft accuracy | OK-VQA。公開評価器による回答評価 | 正規化した回答と複数の正解回答の一致から部分点を計算する VQA 系スコア。OK-VQA 用の正解・評価コードを使用 | 0〜1、高い方がよい。VQA v2 と annotation 処理が同一とは仮定しない |
| Accuracy | GQA Balanced、NExT-QA 選択式 | 正規化後の回答が正解と一致した質問数 / 全質問数。選択式は正解選択肢の一致を判定 | 0〜1、高い方がよい。質問種別・split ごとにも報告 |
| Consistency | GQA。公式の補助指標 | 正しく答えた質問 q ごとに、その質問と正解から答えが導かれる entailed questions の正解率を計算し、q について平均 | 0〜1、高い方がよい。論理的に関連する質問間の回答の一貫性 |
| Validity / Plausibility | GQA。公式の補助指標 | Validity は質問に対応する回答型・候補集合に回答が入る割合。Plausibility は対象と回答の属性・関係の組がデータセットの scene graph に出現する割合 | 0〜1、高い方がよい。個別画像への回答の正しさとは別 |
| ANLS | DocVQA Single Document VQA。公式評価 | 回答文字列と各正解の Levenshtein distance を長い方の文字列長で割って d とする。`d < 0.5` なら `1-d`、それ以外は 0。複数正解の最大値を質問の得点として全質問で平均 | 0〜1、高い方がよい。大小文字・空白・空文字列の処理を固定 |
| Relaxed accuracy | ChartQA。論文で使われる回答評価 | 非ゼロの数値正解 y に対し、予測値 p が `abs(p-y)/abs(y) ≤ 0.05` なら正解。非数値は文字列一致。質問ごとの 0 / 1 を平均 | 0〜1、高い方がよい。0・百分率・単位の正規化は採用実装に従う。human / augmented を分ける |

VQA v2 は単純な正解文字列との一致率ではない。回答を公式に正規化し、各 9 人の参照集合に対する一致数からスコアを計算して平均する。
概念的な `min(一致数 / 3, 1)` だけを 10 人全体に 1 回適用する近似と、公式の leave-one-out 集計も区別する。
例えば正規化後に同じ回答が 3 人いる場合、公式集計は 0.9 になる。自作の単純一致で値を置き換えない。
[公式 VQA 評価規約](https://visualqa.org/evaluation.html)、[leave-one-out の公式実装](https://github.com/GT-Vision-Lab/VQA/blob/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py)

ANLS は編集距離を長い方の文字列長で正規化し、近い回答に部分点を与える。規定より離れた回答は 0 とし、複数正解があれば規約に従って集約する。
ChartQA の代表規約は数値で 5% の相対誤差を許容するが、0・百分率・単位・非数値の扱いを含め、採用コードと版を確認して固定する。
これらを独自の曖昧な意味類似度で統一せず、後の evaluator 実装前に各規約のコードを確認する。

動画の質問を静止画 VQA に混ぜて平均しない。時間をシャッフルする・質問だけを与えるなどの比較は、後で視覚・時間情報の利用を確かめる候補とする。
VQA 全体の最初の案は VQA v2 + GQA。知識・OCR・文書・図表・動画は、目的に応じた追加セットとする。採用は未確定。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 109xx | VQA（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 10. 画像・テキスト相互検索

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| Flickr30k の論文用 test | 文章 → 約 1K 画像、画像 → 対応する説明を含む候補文<br>test 画像 ID、各画像の複数 caption、両方向のクエリ数<br>[原論文・分割](https://cs.stanford.edu/people/karpathy/deepimagesent/) | 画像 TAR 4.44 GB、分割・説明 JSON 38.32 MB | 選択した 2 ファイルで約 4.48 GB。[公開ミラー](https://huggingface.co/datasets/cjc/flickr30k/tree/main) |
| COCO 5K test | 文章 → 5K 画像、画像 → 対応する caption を含む全候補文<br>Karpathy split の画像 ID と候補文集合<br>[BLIP の検索実装・設定](https://github.com/salesforce/BLIP) | train 画像 ZIP 13.51 GB、val 6.65 GB、合計 20.16 GB。trainval アノテーション ZIP 252.87 MB | アノテーション込み約 20.41 GB。VQA の test2015 画像は別途 13.27 GB。[公式配布](https://cocodataset.org/#download) |
| COCO 1K test の 5-fold | 5K 画像を 1K ずつに分け、各集合で測って平均<br>fold の構成と平均規約。5K 全体での検索結果と別表示<br>[分割の公開元](https://cs.stanford.edu/people/karpathy/deepimagesent/) | train 画像 ZIP 13.51 GB、val 6.65 GB、合計 20.16 GB。trainval アノテーション ZIP 252.87 MB | アノテーション込み約 20.41 GB。VQA の test2015 画像は別途 13.27 GB。[公式配布](https://cocodataset.org/#download) |
| Winoground | 同じ単語でも関係・語順が違う 2 画像と 2 文の対応<br>text / image / group score。通常の大きな候補集合の R@K とは別指標<br>[原論文](https://arxiv.org/abs/2204.03162)、[公式データ](https://huggingface.co/datasets/facebook/winoground) | images.zip 363.80 MB + examples.jsonl 0.115 MB、または画像入り Parquet 367.37 MB | 代替形式なので合算しない。利用条件の承認が必要。[公式ファイル一覧](https://huggingface.co/datasets/facebook/winoground/tree/main/data) |
| ARO | 属性・関係・語順を変えた文との区別<br>subset ごとの正解率。利用画像と学習画像の重複に注意<br>[原著者の実装](https://github.com/mertyg/vision-language-models-are-bows) | 著者公称の VG-Relation / Attribution 画像サブセット ZIP 1 GB | Order の COCO / Flickr30k 画像とアノテーションは別。全 ARO の総量ではない。[著者実装](https://github.com/mertyg/vision-language-models-are-bows) |
| DCI の照合評価 | 長い詳細説明や難しい負例との区別<br>caption の選択と負例の識別を分ける。生成品質とは別<br>[DCI の評価](https://github.com/facebookresearch/DCI) | アノテーション tar.gz 870.56 MB + 別画像 | 詳細・長文の画像説明と同じ SA-1B の sa_000138.tar が必要。画像込み総量は判定不能 |

COCO / Flickr30k の 1K・5K は評価候補数であり、配布アーカイブ容量ではない。DCI の画像条件は詳細・長文説明と共通。

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| Text-to-image R@K | Flickr30k、COCO。標準的な相互検索評価 | 文章クエリごとに正解画像の順位 r を求め、`r ≤ K` のクエリ数 / 全文章クエリ数。K=1 / 5 / 10 | 0〜1 または %、高い方がよい。画像の候補集合を固定 |
| Image-to-text R@K | 同上 | 画像クエリごとに、その画像に対応する複数の正解文の最良順位 r を求め、`r ≤ K` のクエリ数 / 全画像クエリ数 | 0〜1 または %、高い方がよい。全正解文の回収率ではなく、1 件以上が上位 K にある割合 |
| mR / Rsum | 同上。論文の集計指標 | 両方向の R@1 / 5 / 10 の合計が Rsum、6 指標の平均が mR。`Rsum=6×mR` | 高い方がよい。R@K を % で表示するなら mR は 0〜100、Rsum は 0〜600 |
| Text score | Winoground。構成的理解の補助評価 | 2 画像 i0,i1 と正解文 c0,c1 について `s(i0,c0)>s(i0,c1)` と `s(i1,c1)>s(i1,c0)` の両方を満たす組の割合 | 0〜1、高い方がよい。s は画像・文章の対応スコア |
| Image score / Group score | Winoground。同上 | Image score は `s(i0,c0)>s(i1,c0)` と `s(i1,c1)>s(i0,c1)` の両方を満たす割合。Group score は text と image の全条件を満たす割合 | 0〜1、高い方がよい。通常の大候補集合の R@K とは別 |
| Subset accuracy | ARO。属性・関係・語順の補助評価 | 画像に対する正しい文のスコアが、属性・関係・語順を変更した負例文のスコアを上回る評価例の割合 | 0〜1、高い方がよい。subset ごとに比較規則・負例集合を固定 |
| 画像・caption の照合正解率（設定の採用は未決定） | DCI。公開実験を参考にする補助評価候補 | 公開評価で指定された画像・caption 候補・負例集合において、正しい対応や正例を選べた件数 / 評価件数 | 0〜1、高い方がよい。候補集合・集計単位を固定。文章生成の品質指標ではない |

例えば画像クエリが 100 件あり、正解文が上位 5 件に 1 件以上入ったクエリが 70 件なら、image-to-text R@5 = 70%。画像 1 枚に正解文が 5 文あっても、5 文すべての回収は要求しない。

検索時間・保存量は精度指標ではなく、特徴計算、索引作成、クエリの処理、照合、reranking、特徴・索引の容量に分けて記録する。事前計算を含む / 含まないを分ける。

複数の正解文の最良順位を使う規約は、[BLIP の `itm_eval`](https://raw.githubusercontent.com/salesforce/BLIP/main/train_retrieval.py) で確認できる。
最初は厳密な類似度計算を基準とし、近似検索を採用する場合は検索精度の低下と速度を別に測る。
同点順位、同じ意味だが正解アノテーションにない文、重複画像の扱いも記録する。

Winoground・ARO・DCI は検索器の補助評価候補であり、実装対象への追加や採用を決定したものではない。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 201xx | 相互検索と照合・reranking（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 11. 視覚・言語に基づく行動生成（VLA）

### データセット

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| LIBERO | 言語条件の操作。空間・対象・目標・複雑な操作など<br>タスク別・suite 別・平均の成功率。初期状態と試行回数を固定<br>[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[OpenVLA の再現規約](https://github.com/openvla/openvla) | Spatial 6.237 GB、Object 7.444 GB、Goal 6.373 GB、10 13.731 GB、90 66.658 GB。全体 100.443 GB | 採用 suite のみ取得可能。環境・モデル依存物と展開後容量は別。[公式が案内する配布](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/main) |
| CALVIN | 言語で指示する連続した操作、環境の変化への汎化<br>連続 1〜5 指示の成功率と平均達成長。環境 split を明記<br>[CALVIN](https://github.com/mees/calvin)、[公式評価コード](https://raw.githubusercontent.com/mees/calvin/main/calvin_models/calvin_agent/evaluation/evaluate_policy.py) | D→D 177.38 GB、ABC→D 555.31 GB、ABCD→D 704.02 GB。debug 1.30 GB | 条件別の代替パッケージなので合算しない。公式公称 166 / 517 GB はGiB（2^30 bytes）換算値に近い。debug は正式評価の代替ではない。[公式](https://github.com/mees/calvin) |
| SIMPLER / SimplerEnv | 実ロボットの条件に近づけたシミュレーションでの評価<br>タスク別の成功率。Visual Matching / Variant Aggregation とロボットを分ける<br>[SimplerEnv](https://github.com/simpler-env/SimplerEnv) | 固定容量の学習データ配布には該当しない | 選ぶロボット・版・環境アセットで変わるため総量判定不能。[公式](https://github.com/simpler-env/SimplerEnv) |

LIBERO の別形式: 公開フォルダ概数: Spatial 1.91 GB、Object 2.82 GB、Goal 1.84 GB、10 3.66 GB、計約 10.23 GB。no-op 除去などの変換版で原デモと同一ではない。90 は含まない。[配布](https://huggingface.co/datasets/openvla/modified_libero_rlds)

学習データ集（環境内の成功率を測るベンチマークとは区別）:

| データセット | 内容・分割・利用条件・一次資料 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|---|
| Open X-Embodiment(OXE) | 複数ロボット・環境の軌跡を使う事前学習<br>混合する元データ、行動・座標・正規化、言語アノテーションの有無を記録。単一の共通 test 成功率はない。[OXE](https://robotics-transformer-x.github.io/) | v1.1 を対象とした論文の計測例 8,964 GB | 混合・版ごとに変わり一意の総量はない。別の変換ミラー 1.13 TB と同一配布ではない。[計測論文](https://autolab.berkeley.edu/assets/publications/media/2025_ICRA_DataLoader_final_v3.pdf)、[変換ミラー](https://huggingface.co/datasets/jxu124/OpenX-Embodiment/tree/main) |
| BridgeData V2 | ロボット操作のデモによる学習<br>カメラ・状態・言語・行動の対応を確認。実機とシミュレータの評価条件を分ける。[公式実装](https://github.com/rail-berkeley/bridge_data_v2) | demos_8_17.zip 441.42 GB、scripted_6_18.zip 32.46 GB、計 473.88 GB | OXE の選択構成に含まれる場合は二重計上しない。[公式配布](https://rail.eecs.berkeley.edu/datasets/bridge_release/data/) |

| 学習データ | 役割 | 条件 |
|---|---|---|
| LIBERO / CALVIN のデモ | 採用したベンチマーク内での模倣学習 | 学習デモと評価の初期状態・指示・環境の重複規約を明記する |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| Task success rate | LIBERO、SIMPLER。環境内の主要評価 | 規定の時間・行動数内に環境の成功条件を満たした試行数 / 全試行数 | 0〜1 または %、高い方がよい。タスク別・suite 別・seed 別と試行数を報告 |
| Success rate for k consecutive instructions | CALVIN。k=1〜5 | 各評価系列で、最初から連続して達成した指示数を L とする。`L ≥ k` の系列数 / 全評価系列数。途中で失敗した系列は終了 | 0〜1、高い方がよい。独立に reset した単発指示の成功率とは別 |
| Average sequence length | CALVIN | 系列ごとの連続達成指示数 L を全系列で平均。L は 0〜5 | 0〜5、高い方がよい。5 種の連続成功率の和と等しい |
| MSE / MAE | 学習データのオフライン確認。操作成功率の代替ではない | 同じ時刻・行動次元の予測 p と正解 a の差について、MSE は `(p-a)²`、MAE は `abs(p-a)` を平均 | 0 以上、低い方がよい。行動次元・単位・正規化・平均対象を固定 |
| Action token accuracy | 離散行動モデルのオフライン確認 | 正解と一致する行動トークン数 / 評価対象トークン数 | 0〜1、高い方がよい。teacher forcing か rollout かを区別 |

**LIBERO**: 元の全体は 130 タスクで、Spatial・Object・Goal と LIBERO-100 に分かれる。
VLA の比較で使われる Spatial / Object / Goal / Long は、OpenVLA の規約では各 10 タスクで、Long は LIBERO-10 の別名。
原配布の demonstration と前処理済み demonstrationの違いも記録する。例として OpenVLA は 1 タスク 50 試行、10 タスク、3 seed の結果を報告している。
同じ試行回数でない値を、同じ統計的精度の成功率として扱わない。
[LIBERO の構成](https://github.com/Lifelong-Robot-Learning/LIBERO)、[OpenVLA の評価条件](https://github.com/openvla/openvla)

**CALVIN**: ABC→D、ABCD→D などの学習・評価環境の条件を明記する。
公式評価コードでは 1,000 系列の指示列を使い、途中で失敗したらその系列を終了する。
平均達成長は 0〜5 であり、個々の指示を独立にリセットして測る成功率とは異なる。
[評価コード](https://raw.githubusercontent.com/mees/calvin/main/calvin_models/calvin_agent/evaluation/evaluate_policy.py)

**SIMPLER**: Visual Matching は実機との見た目を近づける条件、Variant Aggregation は背景・照明などの変種を平均する条件。
Google Robot と WidowX、観測カメラ、制御周期、実行時間上限・reset 条件を固定する。
シミュレーションの成功率だけで実機の成功率を保証したとはしない。
[公式の条件説明](https://github.com/simpler-env/SimplerEnv)

オフラインの行動 MSE / MAE・離散トークンの正解率は学習の確認用であり、主要な操作成功率の代わりにはしない。
成功率は平均だけでなく、タスク別、seed 別、試行数、可能なら信頼区間も記録する。
最初の採用案は LIBERO の 1 suite → 他 suite。CALVIN は長い指示列、SIMPLER は実機に近い条件を重視する場合の追加候補とする。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 301xx | 言語条件の行動生成と環境内評価（小分類の計画・採番は未定） |
| 401xx | 対象に選んだ場合のデータ量・言語・汎化の比較 |
| 501xx | 同じデータセット・評価指標を使った推論最適化前後の比較 |

## 採否未定の追加タスク

以下は採否未定の追加候補。

| No. | タスク | 状態 |
|---|---|---|
| 12 | Visual Dialog | 採否未定 |
| 13 | VLN | 採否未定 |
| 14 | GUI / computer-use | 採否未定 |
| 15 | 複数ステップの行動計画 | 採否未定 |

## 12. Visual Dialog（採否未定）

### データセット

| データセット・環境 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|
| VisDial v1.0 | 公式公称: train dialogs 354M、val dialogs 17M + 画像 331M、test dialogs 10M + 画像 1.2G | 公式は単位の基数・展開条件を明示しない。train 画像は COCO 2014 と共有可能。[公式](https://visualdialog.org/data)<br>[公式データ・規約](https://visualdialog.org/data) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| NDCG | VisDial v1.0 dense annotations。公式評価 | 各候補の relevance は正解と判定した評価者の割合。`DCG@K = Σ rel(rank j)/log2(j+1)` を、relevance 順に理想的に並べた IDCG@K で割り、質問で平均。K は relevance>0 の候補数 | 0〜1、高い方がよい。回答の候補集合・dense annotation を固定 |
| MRR | VisDial の指定正解回答による評価 | 正解回答の順位を r として、全質問の `1/r` を平均 | 0〜1、高い方がよい |
| R@1 / 5 / 10 | 同上 | 正解回答が上位 K に入った質問数 / 全質問数 | 0〜1、高い方がよい |
| Mean Rank | 同上 | 正解回答の順位 r を全質問で平均 | 1 以上、低い方がよい。自由文生成の品質ではない |

v0.9 と v1.0、候補順位評価と自由生成評価は区別する。[公式評価規約](https://visualdialog.org/challenge/2019#evaluation)

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 未割り当て | 採否未定。採用時に中分類を割り当て、個別実験の小分類は着手時に決める |

## 13. VLN（採否未定）

### データセット

| データセット・環境 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|
| Room-to-Room(R2R) | 公式公称: ResNet で抽出済みの特徴 ZIP 2.9 GB（ImageNet / Places365 は選択肢） | 元 Matterport3D 画像は利用申請・選択 scan・形式に依存して総量判定不能。特徴は生画像と同一ではない。[公式実装](https://github.com/peteanderson80/Matterport3DSimulator)<br>[R2R 原論文](https://arxiv.org/abs/1711.07280) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| Navigation Error | Room-to-Room（R2R）。公式評価 | 停止地点から目標地点までの navigation graph 上の最短距離を、エピソードで平均 | 単位 m、低い方がよい。直線距離ではない |
| Success Rate | R2R | Navigation Error が 3 m 未満のエピソード数 / 全エピソード数 | 0〜1、高い方がよい |
| SPL | R2R。移動距離を考慮した成功指標 | 成功指示値 S、開始点から目標までの最短距離 l、実際の移動距離 p から、各 episode の `S×l/max(l,p)` を平均 | 0〜1、高い方がよい。失敗は 0、不要な迂回で低下 |

seen / unseen は学習時に使用した環境かどうかを表す。離散 / 連続の行動空間も区別する。[公式評価実装](https://github.com/peteanderson80/Matterport3DSimulator/blob/master/tasks/R2R/eval.py)

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 未割り当て | 採否未定。採用時に中分類を割り当て、個別実験の小分類は着手時に決める |

## 14. GUI / computer-use（採否未定）

### データセット

| データセット・環境 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|
| OSWorld 系 | 固定した単一配布容量としては判定不能 | OS・VM・版・アセットを選ぶ必要がある。[公式](https://os-world.github.io/)<br>[OSWorld](https://os-world.github.io/)、[OSWorld 2.0](https://osworld-v2.xlang.ai/) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| Task success rate | OSWorld。環境の状態を検証する公式評価 | ベンチマークの evaluator が目標状態の達成を認めたタスク数 / 全評価タスク数 | 0〜1、高い方がよい。画面以外の入力、最大行動数、環境・版を固定。モデルの自己申告で判定しない |

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 未割り当て | 採否未定。採用時に中分類を割り当て、個別実験の小分類は着手時に決める |

OSWorld は公開元が新しい版も案内しているため、旧版・Verified・2.0 を同じ評価セットとして扱わない。

## 15. 複数ステップの行動計画（採否未定）

### データセット

| データセット・環境 | 配布容量 | 容量の内訳・追加データ・出典 |
|---|---|---|
| ALFRED | json 7z 35.75 MB、json + 特徴 7z 17.84 GB、full 7z 116.07 GB | 代替パッケージなので合算しない。full は画像・動画・状態・特徴を含み、環境依存物は別。[公式配布説明](https://github.com/askforalfred/alfred)<br>[ALFRED 原論文](https://arxiv.org/abs/1912.01734) |

### 評価指標

| 評価指標 | 適用データセット・評価上の位置付け | 測るもの・計算方法 | 値の範囲・良い方向・注意 |
|---|---|---|---|
| Task Success | ALFRED | 終了時に全 goal condition を満たした試行数 / 全試行数 | 0〜1、高い方がよい。seen / unseen を別集計 |
| Goal-Condition Success | ALFRED | 満たした goal condition 数の合計 / 全 goal condition 数の合計。全条件未達でも部分点を得る | 0〜1、高い方がよい。タスク単位の単純平均と区別 |
| Path Length Weighted（PLW）指標 | ALFRED | 各試行の Task Success または Goal-Condition Success に `min(1,L*/L)` を掛け、参照デモの行動数 L* で重み付けして平均。L は実行した行動数 | 0〜1、高い方がよい。操作を含む行動数による重み付けであり、R2R の移動距離 SPL と同一ではない |

公式の集計式は [ALFRED 評価コード](https://github.com/askforalfred/alfred/blob/master/models/eval/eval_task.py) を参照。

### 対応する exp 一覧

| 中分類の番号帯 / exp | このタスクとの対応 |
|---|---|
| 未割り当て | 採否未定。採用時に中分類を割り当て、個別実験の小分類は着手時に決める |

## タスク横断の比較条件

データ・言語・汎化の比較と推論最適化は、各タスクに適用する比較条件。独立したタスクとして分類しない。対応する exp は各タスク末尾に記す。

### データ・日本語・汎化

| 比較の軸 | 評価候補・進め方 | 注意 |
|---|---|---|
| 日本語 caption | STAIR Captions を候補にする | COCO 画像由来なので英語との画像 split をそろえる。tokenizer・分かち書き・参照文を固定 |
| 未知の対象の説明 | nocaps の domain 別評価 | 未知を caption 学習での未知 / 事前学習も含む未知に分ける |
| 属性・関係・語順 | GQA、Winoground、ARO の内訳 | タスクが異なるため単一の総合点にしない |
| データ量・疑似説明・合成 | 同じ評価データで枚数・出所を変える | 評価画像の説明を学習側に生成して混ぜない。疑似正解を人手正解と呼ばない |

採用タスクの指標・評価 ID を固定して比較する。日本語の文章指標は tokenizer・参照文を固定し、英語の値と直接比較しない。domain 別・言語別・subset 別の内訳を残し、異なるタスクの点数を単純平均しない。

出典: [STAIR Captions](https://github.com/STAIR-Lab-CIT/STAIR-captions)。他の候補の出典は上の各タスク節を参照。
翻訳した評価文の値を、元の人手評価文と同じ benchmark の公式値として比較しない。

nocaps、GQA、Winoground、ARO の容量は各タスクのデータセット表を参照。同じファイルを共有し重複取得しない。疑似・合成データは生成件数・形式が決まるまで総量判定不能。

### 推論速度・資源

各タスクの配布物を共有する。推論最適化に固有のデータセットはない。入力キャッシュ・動画フレーム・特徴・索引・変換後モデルの容量は、保存形式や対象件数に依存し、実装前の総量は判定不能。元データ容量とは分けて計測する。

精度指標は対象タスクの規約を引き継ぎ、同じ評価セットで最適化前後を比較する。遅延の中央値・p90、tokens/s、最大メモリ、索引の保存量などは速度・資源の指標として別に報告する。

| タスク | 分けて記録する時間・資源 |
|---|---|
| Captioning・VQA | 前処理、画像・言語 encoder、回答 head / decoder、TTFT、全文生成の所要時間、tokens/s、メモリ |
| Region / dense / grounded captioning | 上記に加え、外部の領域生成、領域数、画像特徴の再利用。外部生成込み / 生成器のみ |
| 動画 | デコード、フレーム選択、特徴計算、文章・区間の生成。動画長・fps・フレーム数 |
| 検索 | 候補の事前特徴計算、索引構築、クエリの特徴計算、照合、reranking、特徴・索引の容量 |
| VLA | 観測から行動出力まで、行動列の長さ、制御周期、環境の処理。モデル速度と simulator の速度 |

TTFT はリクエストの処理開始から最初の出力トークンが得られるまでの時間。tokens/s は対象区間で生成したトークン数 / 所要秒数。p90 latency は計測した遅延の 90 パーセンタイル。最大メモリは計測区間のピーク使用量で、CPU / GPU と allocated / reserved のどれかを明記する。

後で計測する場合は同じ機器・入力・精度形式・batch・warmup で中央値・p90 と最大メモリを測る。
量子化などをした実行形式そのもので精度も測り、元のモデルの精度と変換後の速度を組み合わせない。

## 評価基盤を実装する段階での確認項目

評価実装の検証では、正解や期待する挙動が分かる入力を用いて以下を確認する。

| 対象 | 答えのわかる入力で確認すること |
|---|---|
| Caption 指標 | 参照文の一部を出した場合・無関係な文・空文で公式コードと一致するか。参照が複数あると全指標が最大になるとは限らない |
| REG | 指定対象・候補集合・生成文の ID がずれていないか。正解候補と検出候補を混ぜていないか |
| Dense / grounded captioning | 正解領域・正解語句、領域を交換した場合、説明だけを交換した場合で規定どおり変化するか |
| VQA | 10 人の答えの一致数、大小文字、数詞、冠詞、句読点を変えた場合に公式規約と一致するか |
| ANLS・数値回答 | 完全一致、近い文字列、閾値付近、空文字列、0・百分率・単位を規定どおり扱うか |
| 検索 | 正解を 1 位・K 位・K+1 位に置き、複数正解と同点、方向別の集計を確認する |
| 時間区間 | 正解区間、ずれた区間、重複・欠損・空出力で対応付けと提案数制限を確認する |
| VLA | 観測・言語・状態・行動の対応、座標・単位・正規化、reset、seed、成功判定・終了条件を確認する |

## 調査結果からの着手案と残る確認

| 対象 | 最初の候補(提案) | 次に決めること |
|---|---|---|
| 短文説明 | COCO Karpathy split + CIDEr・SPICE・文章指標、幻覚の補助評価 | 分割 manifest、評価実装と版、外部重み、開発用 subset |
| 領域説明・REG | VG の固定領域、RefCOCOg UMD。REG は識別性も評価 | annotation の版、候補集合、固定 listener と人手評価 |
| 詳細説明 | DOCCI。必要に応じ DCI を補助 | dev の確保、長文の事実性・網羅性の採点規約 |
| Dense / grounded | DenseCap の規約 / Flickr30k Entities | 外部領域・対象語彙・照合・公式評価の版 |
| 動画説明 | MSVD / MSR-VTT、dense は ActivityNet Captions | 入手可能性、欠損、字幕・音声、フレーム数、split |
| VQA | VQA v2 + GQA、必要な派生セットを追加 | 正規化、回答形式、OCR・知識などの利用条件 |
| 相互検索 | Flickr30k 1K test + COCO 5K test | 両方向の候補集合、1K fold を別に測るか、reranking 条件 |
| VLA | LIBERO の 1 suite から始め、CALVIN / SIMPLER を目的に応じ追加 | 行動表現・観測・デモ版、環境、試行数、将来の実行枠 |

この表は採用決定ではない。データの取得や評価実装に進むときには、配布状態・利用条件・サイズ・依存物・必要計算量を確認する。
配布容量と展開後の保存容量は異なる。実行時間・必要メモリは、採用するモデル・入力条件・実行環境ごとに計測する。

## 結果

11 タスクについて、代表的なベンチマーク・指標・split・入力条件・公式実装の参照先を整理した。
タスク横断の比較条件と、採否未定の追加タスクの参照先もまとめた。
本資料はベンチマークと評価方法の文献調査であり、モデルの実測結果は含まない。
