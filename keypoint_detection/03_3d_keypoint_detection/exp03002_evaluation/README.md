# exp03002: 3D keypoint detection の評価指標と評価コード

## 目的

03xxx の全方式を同じ指標・同じ手順で評価するコードを用意し、正しさを確かめる。

## 指標

| 指標 | 何を測るか |
|---|---|
| MPJPE（mm） | 予測と正解の両方を左右の股関節の中点が原点になるよう平行移動し、関節ごとの距離を平均する。体の向き・姿勢・大きさの誤差をすべて含む |
| PA-MPJPE（mm） | 上に加えて、予測を正解へ回転・平行移動・拡大縮小で最もよく重ねてから測る。体の向きと大きさの誤差を除いた、姿勢の形の誤差 |

- 測る関節は SMPL の 24 点のうち 14 点: 股関節・膝・足首・首・頭・肩・肘・手首。手・足先・背骨の 3 点は除く。
- 原点は左右の股関節の中点。測る 14 点だけから決まるので、14 点だけを出す方式も同じ手順で評価できる。
- 予測がない人は評価できないものとして止める（0 点として数えない）。

<details>
<summary>論文の値と直接比べない理由</summary>

論文の 3DPW の値の多くは、人体モデルの頂点から作った 14 関節で測り、原点も別の定義を使う。
人体モデルを出さず関節だけを出す方式も同じ条件で比べたいので、ここでは SMPL の関節そのものを使う。
そのため値は論文の表とは直接比べない。

</details>

## 評価コードの確認

| 確認 | 結果 |
|---|---|
| 既知の答えがある場合のテスト（同一・平行移動・1 関節だけ 14 mm ずらす・測らない関節を動かす・相似変換・SciPy の Procrustes との一致） | 6 件すべて一致 |
| 正解をそのまま予測として val を評価 | MPJPE 0.0 mm、PA-MPJPE 0.0 mm |

## 比較の基準となる値（画像を見ない基準）

全員に「val の平均の姿勢」を出す予測。画像を使う方式はこれを大きく下回る必要がある。

| 評価セット | 人 | MPJPE（mm） | PA-MPJPE（mm） |
|---|---:|---:|---:|
| [test](results/baseline_mean_pose_test.json) | 35,515 | 227.7 | 133.3 |
| [val](results/baseline_mean_pose_val.json) | 997 | 217.3 | 144.6 |

## 実行

リポジトリ直下から実行する。予測は `[{"id": アノテーション ID, "joints_3d": 24 × 3}]`（m、カメラ座標、SMPL の関節の順）。

```bash
.venv/bin/python keypoint_detection/03_3d_keypoint_detection/exp03002_evaluation/evaluate.py \
    --set datasets/sets/keypoint3d/threedpw_test.json --pred PRED.json --out metrics.json
.venv/bin/python -m unittest discover keypoint_detection/03_3d_keypoint_detection/exp03002_evaluation/tests
```

[03: 3D keypoint detection](../README.md)
