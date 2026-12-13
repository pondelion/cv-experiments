# keypoints: 2D キーポイント検出の共通処理

点の定義をモデルから分離し、同じ学習・推論処理で表現や損失を比較する。

```text
keypoints/
├── interfaces.py        # 共通の予測・教師テンソルの型
├── config/              # JSON 設定、分割のハッシュ確認
├── data/                # 点定義、座標変換、COCO 形式のデータ adapter
├── models/
│   ├── base.py          # KeypointModel の共通 I/F
│   ├── backbones/       # TimmBackbone
│   ├── blocks/          # decoder・attention・座標の読み出し
│   └── *.py             # 構成ごとのモデル
├── losses/              # 共通 I/F、教師生成、表現ごとの損失
├── postprocess/         # 共通座標の復元・スコア集約
├── integrations/        # vendor の公式モデルの学習・共通評価への接続
└── engine/              # 共通の構築・学習・推論・checkpoint
```

## I/F

`KeypointModel.forward(images, masks=None)` は `KeypointOutput` を返す。
必須フィールドは正規化した x/y 座標 `coordinates`（通常 B×K×2）と点のスコア `confidence`（B×K）。画像全体の集合予測では対象 query の軸 Q を持つ B×Q×K×2・B×Q×K とする。heatmap・座標分類の logits・誤差尺度などは、対応する損失が使う追加フィールドとする。
全モデルの出力を同じ postprocess に渡せるように、座標の読み出し方は各モデルが持つ。

`KeypointCriterion.forward(output, targets)` はスカラーの辞書を返し、`total` を逆伝播する。
教師は `PointTargets` の座標・既知点・領域内・可視性・許容幅を使う。未知の座標は損失に含めず、既知だが遮蔽された点は位置推定の教師に含める。

`TimmBackbone(name, ...)` は timm の特徴情報から指定した縮小率の特徴を選び、チャネルを先頭に揃えて返す。
現在のモデル構築では縮小率 4・8・16・32 の特徴を使う。対応する特徴を返せないモデルはエラーにし、単一解像度のモデルには別の adapter を追加する。
ResNet50 の指定は実験設定に置き、ライブラリではモデル名・特徴幅を固定しない。

## 追加するとき

新しい構成は `models/`、対応する損失は `losses/` にファイルを追加し、共通の基底クラスと型に合わせる。
`MODEL_NAMES` と `build_model` / `build_loss` に登録し、同じ config と CLI で構築する。
学習ループにはモデル名による分岐を追加しない。学習可能な損失のパラメータも optimizer・checkpoint に含める。
EMA などの状態更新はモデルの `update_state()` に実装し、optimizer 更新後に共通 engine が呼ぶ。

新しいデータは `KeypointSchema` に点名・反転時の対応などを定義する。
現在の adapter は COCO 形式の RGB インスタンス切り出し、および画像全体と可変数の対象を扱う。別形式では同じ教師・逆変換情報を返す adapter を追加し、モデルを変更しない。
COCO の点数・点名・sigma は実験設定と評価 adapter に閉じ込める。

関数・メソッドには型ヒントと Google style の docstring を記載し、座標や無効点など判断理由が必要な処理にコメントを付ける。

[比較一覧・論文からの変更条件](../../exp01004_arch_comparison/README.md) に、すべての構成・config・実装範囲を記載する。

YOLO26 は `models/yolo.py`・`losses/yolo.py` の自作構成と、`integrations/ultralytics/` の公式接続を分ける。公式コードは `vendor/` 配下の clone を利用し、共通 split のラベル変換と COCO 出力変換を adapter に置く。
