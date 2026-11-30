# exp10105: Image captioningの軽量モデル

## 目的

小型の画像encoder・caption decoder・公開VLMを比較し、生成精度とモデル規模・推論速度のバランスがよいimage captioningモデルを選定する。[exp10104](../exp10104_arch_comparison/README.md)の比較結果を基準とし、将来のブラウザ上でのリアルタイムデモに適した構成を検討する。

現段階は文献調査と候補整理。量子化・蒸留・ONNX化・推論runtimeの最適化は本実験の対象に含めず、別途検討する。

## 調査メモ

以下の適性はモデル構造と公開資料に基づく見通しであり、実測結果ではない。具体的な構成・実装順序はexp10104の結果を踏まえて決める。

| 候補 | 比較する構成 | 留意点 |
|---|---|---|
| A系の自作Transformer captioner | 小型画像encoderと、層数・幅の小さいcaption decoderの組み合わせ | 現構成は画像encoder約85.8M、decoder約6.9M。encoderが重みの大半を占めるため、decoderだけでなくencoderの規模も比較する |
| G: RFI系visual token refinement | 小型encoderと視覚token数を抑える構造の組み合わせ | exp10104の方式比較を参照する。encoder内部のtoken削減と、出力後のtoken間引きでは計算量への影響が異なる |
| E: query-based connector | 少数の画像queryと小型LMを組み合わせる構成 | LMへ渡す画像token数を減らせるが、画像encoder自体の計算量は別に確認する |
| SmolVLM-256M / 500M | 小型の公開VLMをモデル全体の規模・精度・遅延で比較 | [公式紹介](https://huggingface.co/blog/smolervlm)。ブラウザ向けの有力候補だが、本実験ではまずモデル自体を比較する |
| Florence-2-base-ft | captioning対応の小型公開モデルとの比較 | [公式モデル](https://huggingface.co/microsoft/Florence-2-base-ft)。encoderとdecoderを含む全体の規模・生成遅延を確認する |
| 小型の拡散captioner | exp10104のH・Iを基に、小規模なdenoiser・decoderの構成を比較 | 複数tokenを並列更新しても反復denoisingが必要。短文で自己回帰型より速いとは限らない |

Cの自己修正、D系のretrieval、2B級VLMは精度側の比較対象としてexp10104を参照する。追加生成・検索索引・モデル全体の規模を考慮し、本実験の初期候補では優先度を下げる。凍結するparameterもモデル全体のparameter数・重み容量に含める。

## 比較で記録する項目

| 軸 | 記録する内容 |
|---|---|
| 生成精度 | exp10101の同じval/test画像・全参照文を使い、CIDEr-D、BLEU-4、METEOR、ROUGE-L、SPICE、CHAIRを比較する |
| モデル構成 | encoder・decoder・connectorの種類、層数・幅、入力解像度、画像token数、事前学習・凍結範囲 |
| モデル規模 | 凍結部分を含む総parameter数、学習対象parameter数、重みの実ファイルサイズ |
| 推論時間・メモリ | 同じ実行環境・dtype・batch 1で、画像前処理、encoder、最初のtokenまでの時間、全文生成時間、ピークメモリを比較する。文章長と生成step数も併記する |

[Image captioningの実験一覧](../README.md)
