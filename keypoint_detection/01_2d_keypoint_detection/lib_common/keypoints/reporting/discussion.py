"""Generate result-based discussion with explicit comparison boundaries."""

from __future__ import annotations

from .history import RunHistory

NAMES = {
    "O1": "単一解像度 Gaussian map",
    "O2": "単一解像度の二値点領域",
    "O3": "座標の直接回帰",
    "O4": "map と offset",
    "O5": "graph による補正",
    "P1": "SimpleBaseline",
    "P2a": "U-Net / Gaussian",
    "P2b": "U-Net / 二値点領域",
    "P3": "SimCC",
    "P4": "RTMPose / RTMCC",
    "P5": "SCN",
    "P6": "ProbPose",
    "P7": "PMPose",
    "P8": "Integral Regression",
    "P9": "DSNT",
    "P10": "RLE",
    "P11": "Heatmap Regression without Soft-Argmax",
    "P12": "DARK",
    "P13": "ED-Pose",
    "P14a": "TRS の教師あり対照",
    "P14b": "Teacher-Reviewer-Student",
    "P15": "Spatial-Aware Regression",
    "P16": "自作 YOLO26",
    "P17": "ALIKED DKD 部品",
    "R1": "公式 YOLO26",
    "R2": "公式 YOLO26 / GT crop",
}

NOTES = {
    "R2": "共通GT cropで学習・評価する公式YOLO26。timm ResNet50 ImageNet初期値・100 epoch・単一seed。公式検出headは残り、crop内のGT枠とIoU最大の予測を選ぶ。optimizer・損失・checkpoint選択は公式処理のため、その差も含む比較。",
    "O1": "最も単純な map の基準であり、低いAPはこの構成・学習設定での結果として扱う。heatmap方式全体の限界とは解釈しない。",
    "O2": "O1とは教師をGaussianから円領域へ替え、損失もBCE＋Diceへ変更している。教師表現だけの単独効果とは切り分けていない。",
    "O3": "直接回帰の基準。P10・P15との比較では、座標head・尺度や位置候補の表現・損失を含む方式全体が異なる。",
    "O4": (
        "mapにoffsetを追加したこの設定を評価した結果。低APだけでは、offset表現そのものと"
        "学習・復元処理の影響を切り分けられない。"
    ),
    "O5": "graphを利用しただけで改善するとは限らない。今回の低APから、異なる点配置・対象にもgraphが無効と一般化しない。",
    "P1": (
        "公開SimpleBaselineの基準。P2aとの比較ではdecoderの構造・幅・使う特徴段も"
        "異なるため、skip接続だけの効果とはしない。"
    ),
    "P2a": "多解像度特徴を使うU-Net全体の結果。P1やO1との差を、単一の融合処理だけの効果には帰属させない。",
    "P2b": "P2aと同じdecoderで教師表現・損失を変更している。mapの出力やconfidenceの解釈も含めた条件差として評価する。",
    "P3": "軸別分類の結果。P4とはhead・教師分布・温度等も異なるため、P3/P4の差をtoken混合だけの効果とはしない。",
    "P4": "RTMCCを含む公開設定の結果。heatmap群との差から、軸分類全般の優劣や別ドメインでの順位までは判断しない。",
    "P5": (
        "局所応答と点配置の融合を使うSCNの結果。低APだけでは収束不足や教師・復元設定の影響を切り分け"
        "られず、点配置情報の有用性を否定する根拠にはしない。"
    ),
    "P6": (
        "位置分布と点属性を分ける方式。confidenceには予測OKSを使うため、Gaussian m"
        "ap群とは学習目的に加えて予測の順位付けも異なる。"
    ),
    "P7": (
        "正解maskが追加入力される条件で、通常の正解bbox群より情報が多い。P6とは公開headの入"
        "力幅も異なるため、差をmaskだけの効果とはしない。"
    ),
    "P8": "空間分布の期待値から座標を読む方式。APとARの順位が一致するとは限らず、片方だけで他方式より優れるとは判断しない。",
    "P9": "P8とはhead・座標の定義・optimizerも異なるため、精度差をJS正則化だけの効果とはしない。",
    "P10": "RLEによる誤差分布学習の結果。O3との差には座標head・尺度予測・損失の違いも含まれ、flowだけの比較ではない。",
    "P11": (
        "P2aと同じU-Netに公開のstructured lossを接続する。輪郭由来の平滑化・サンプ"
        "リング・損失係数も含めた変更で、soft-argmaxの有無だけの比較ではない。"
    ),
    "P12": "P1に対し、教師Gaussianの生成とDARKの復元処理が異なる。精度差を推論時のsubpixel補正だけの寄与とはしない。",
    "P13": (
        "画像全体から対象と点集合を予測する。GT bbox群とのAP差をheadの優劣には使わない。R1"
        "/P16の256×256に対し256×192で、構造・学習recipeも異なる。"
    ),
    "P14a": "点ラベル10%の教師あり対照。全ラベルを使う通常群と同じ学習条件ではなく、主な比較対象は同じラベル予算のP14b。",
    "P14b": "P14aとラベル予算は共通だが、学習時のモデル数・計算量・拡張も異なる。推論はG単体で、G/Fのensembleではない。",
    "P15": "候補位置・offset・selectorと補助損失を使う結果。O3との差は位置表現と学習目的の両方を含む。",
    "P16": (
        "R1と公開neck/headのロジックを合わせているが、trainer・拡張・optimizer"
        "・EMA・重み選択が異なる。精度差をアーキテクチャの差とは結論しない。"
    ),
    "P17": (
        "点種別mapにDKD部品を接続した結果で、ALIKED全体や局所特徴点タスクの比較ではない。P2"
        "aとはdecoderや座標損失も異なり、DKD単独の効果とはしない。"
    ),
    "R1": (
        "testは共通COCO evaluator、epoch推移は公式pose validatorの値"
        "。checkpointは公式のbox AP＋pose APのfitnessで選ぶため、曲線のpo"
        "se AP最大epochと一致するとは限らない。"
    ),
}

PAIRS = {
    "O2": "O1",
    "O4": "O1",
    "O5": "O1",
    "P2a": "P1",
    "P2b": "P2a",
    "P4": "P3",
    "P7": "P6",
    "P8": "O3",
    "P9": "P8",
    "P10": "O3",
    "P11": "P2a",
    "P12": "P1",
    "P14b": "P14a",
    "P15": "O3",
    "P16": "R1",
}


def score(run: RunHistory, metric: str = "AP") -> float:
    """Read one final test score in the table's 100-times-raw convention.

    Args:
        run: Condition with a completed final evaluation.
        metric: Common COCO score key.

    Returns:
        Score in AP points.
    """
    if run.final is None:
        raise ValueError("Discussion requires a final test evaluation")
    return float(run.final["test_scores"][metric]) * 100


def render_discussion(runs: list[RunHistory], total: int) -> str:
    """Write visible overall findings and folded per-condition discussion.

    Args:
        runs: Actual validation histories and published final evaluations.
        total: Number of conditions in the comparison catalog.

    Returns:
        Markdown containing measured results and their practical limits.
    """
    final = {run.identifier: run for run in runs if run.final is not None}
    ordinary = sorted(
        (run for run in final.values() if run.family in ("original", "paper")),
        key=score,
        reverse=True,
    )
    lines = ["### ③ 結果の考察", ""]
    if ordinary:
        best = "、".join(
            f"{r.identifier} {score(r):.2f}" for r in ordinary[:3]
        )
        lines.append(
            f"- **通常の正解bbox群のtest AP上位は{best}。** "
            "同じ入力情報の群内で比較し、正解mask付き・画像全体入力・"
            "ラベル10%の条件とは分けて読む。"
        )
    if all(key in final for key in ("O3", "P10", "P15")):
        direct = score(final["O3"])
        rle = score(final["P10"])
        sar = score(final["P15"])
        lines.append(
            f"- **座標回帰群ではP10 {rle:.2f}、P15 {sar:.2f}が、"
            f"直接回帰O3 {direct:.2f}を上回った。** "
            "誤差分布・位置候補・補助損失などを含む方式全体の比較であり、"
            "各要素の単独効果までは切り分けていない。"
        )
    if "P1" in final and "P12" in final:
        delta = score(final["P12"]) - score(final["P1"])
        lines.append(
            f"- **P12はP1に対してtest APが{delta:+.2f}。** "
            "DARKでは教師生成と座標復元の両方が異なるため、"
            "復元処理だけの効果とはしない。"
        )
    full_image = [r for r in final.values() if r.family == "full_image"]
    if full_image:
        values = "、".join(
            f"{r.identifier} {score(r):.2f}" for r in full_image
        )
        lines.append(
            f"- **画像全体入力のtest APは{values}。** "
            "GT bboxを与える方式との直接順位付けはできず、"
            "一体型の中でも入力解像度・学習recipeの違いがある。"
        )
    lines.append(
        f"- **最終test評価が確定した{len(final)}/{total}条件を対象に"
        "考察する。** 学習中のval曲線をtest結果として扱わない。"
        "単一seed・今回のCOCO分割での結果であり、"
        "小さな差の再現性や他ドメインでの順位は確定しない。"
    )
    lines.append("")
    for run in runs:
        samples = run.metrics.get("AP", [])
        if not samples and run.final is None:
            continue
        key = run.identifier
        lines += [
            "<details>",
            f"<summary>詳細考察：{key} / {NAMES.get(key, key)}</summary>",
            "",
        ]
        if run.final is not None:
            selected = run.final.get("selected_epoch")
            metrics = "、".join(
                f"{name} {score(run, name):.2f}"
                for name in ("AP", "AP50", "AP75", "AR")
            )
            lines.append(f"- **test：{metrics}。** 選択epochは{selected}。")
        else:
            lines.append(
                "- 最終test評価は未確定。valの途中経過から"
                "test精度や方式間の最終的な優劣を結論しない。"
            )
        if samples:
            first, last = samples[0], samples[-1]
            peak = max(samples, key=lambda point: point[1])
            lines.append(
                f"- val APは初回測定のepoch {first[0]}で{first[1] * 100:.2f}、"
                f"観測最大はepoch {peak[0]}で{peak[1] * 100:.2f}、"
                f"最新測定のepoch {last[0]}で{last[1] * 100:.2f}。"
            )
        peer = PAIRS.get(key)
        if peer in final and run.final is not None:
            delta = score(run) - score(final[peer])
            lines.append(f"- {peer}に対するtest APの差は{delta:+.2f}。")
        lines += [f"- {NOTES[key]}", "", "</details>", ""]
    return "\n".join(lines)
