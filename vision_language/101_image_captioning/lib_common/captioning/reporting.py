"""Shared test summaries, validation curves and fixed image-caption previews."""

import html
import json
import os
from pathlib import Path
import re

from PIL import Image

from .data.dataset import load_coco_caption_split
from .data.splits import ROOT, provenance


START = "<!-- CAPTION_RESULTS_START -->"
END = "<!-- CAPTION_RESULTS_END -->"


def render_results(experiment: Path, definition: dict) -> None:
    """Update one cross-model result section from completed fixed-set test evaluations.

    Args:
        experiment: Experiment directory containing README and results.
        definition: Validated shared split-set manifest.

    Raises:
        ValueError: Stored results contain a different split or incomplete test coverage.
    """
    identity = provenance(definition)
    records = []
    for path in sorted((experiment / "results").glob("*.test.json")):
        record = json.loads(path.read_text())
        # Training-policy changes alter the manifest hash without changing data.
        # Compare all split-ID hashes and the reference hash, retaining original provenance.
        source = record.get("split_set", {})
        if (record.get("split") != "test" or source.get("name") != identity["name"]
                or source.get("image_ids_sha256") != identity["image_ids_sha256"]
                or record["reference"]["sha256"] != definition["splits"]["test"]["reference_sha256"]
                or record["coverage"]["image_ids"] != definition["image_ids"]["test"]):
            raise ValueError("Comparison report requires the exact common test set")
        records.append(record)
    pending = []
    configured_conditions = {}
    conditions = experiment / "conditions.json"
    if conditions.exists():
        configuration = json.loads(conditions.read_text())
        configured_conditions = {item["name"]: item for item in configuration["conditions"]}
        completed = {record["run"] for record in records}
        for condition in configuration["conditions"]:
            name = condition["name"]
            history_path = experiment / "runs" / name / "validation_history.json"
            if name in completed or not history_path.exists():
                continue
            history = json.loads(history_path.read_text())
            if any(point["split_set"] != identity for point in history):
                raise ValueError("Running validation history uses a different split set")
            pending.append({"candidate": configuration["candidate"], "run": name,
                            "condition": condition, "validation_history": history,
                            "status": "in progress"})
    text = "## 結果\n\n"
    text += "### ① test セットの精度\n\n"
    metrics = ["BLEU_4", "METEOR", "ROUGE_L", "CIDEr_D", "SPICE", "CHAIR_i", "CHAIR_s"]
    if records:
        text += "全指標は raw 値の100倍。CHAIR は低い方がよい。\n\n"
        text += "| モデル・run | 条件 | 学習epoch | 選択epoch | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | SPICE | CHAIR_i | CHAIR_s |\n"
        text += "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        for record in records:
            values = ["—" if record['scores'].get(
                key,
            ) is None else f'{record["scores"][key]*100:.2f}' for key in metrics]
            epochs = max(point["epoch"] for point in record["validation_history"])
            condition = {**configured_conditions.get(record["run"], {}),
                         **record.get("condition", {})}
            description = condition.get("description", condition.get("backbone", "—"))
            description = html.escape(description).replace("|", "\\|").replace("\n", " ")
            text += f'| {record["candidate"]} / {record["run"].replace("_", " ")} | {description} | {epochs:g} | {record["selected_epoch"]:g} | '+' | '.join(
                values,
            )+" |\n"
    else:
        text += "共通 split set による学習・最良 checkpoint の test 評価は未実施。動作確認の数値は比較結果に含めない。\n"
    text += "\n### ② val 精度の epoch 推移\n\n"
    if records:
        plot_validation(records + pending, experiment)
        text += "![val CIDEr-D](results/curves/validation_cider_d.png)\n\n![val BLEU-4](results/curves/validation_bleu4.png)\n\n黒い星はval CIDEr-Dで選択したcheckpointのepochを示す。破線は学習中の条件。\n"
    else:
        text += "正式学習の各 epoch で共通 val 全件を評価し、CIDEr-D・BLEU-4 の推移を同じ図に重ねる。\n"
    text += "\n### ③ 結果の考察\n\n"
    readme = experiment / "README.md"
    original = readme.read_text()
    discussion = re.search(
        '<!-- CAPTION_DISCUSSION_START -->(.*?)<!-- CAPTION_DISCUSSION_END -->',
        original,
        re.S,
    )
    content = discussion.group(1).strip() if discussion else "正式な比較結果を取得後、精度・誤物体言及・学習時間の差を考察する。"
    text += f"<!-- CAPTION_DISCUSSION_START -->\n{content}\n<!-- CAPTION_DISCUSSION_END -->\n"
    text += "\n### ④ test 画像と各モデルの予測文\n\n"
    if records:
        text += preview_predictions(records, experiment, definition)
    else:
        text += "正式 test 評価後、exp10101 の manifest で固定した6画像について、画像プレビューと各モデルの予測文を掲載する。\n"
    block = START+"\n"+text.rstrip()+"\n"+END
    if START not in original or END not in original:
        raise ValueError("README result markers are missing")
    prefix, rest = original.split(START, 1)
    _, suffix = rest.split(END, 1)
    readme.write_text(prefix+block+suffix)


def plot_validation(records: list[dict], experiment: Path) -> None:
    """Plot validation accuracy through max(latest best epoch + 15, 30).

    Args:
        records: Completed model test records with embedded validation histories.
        experiment: Output directory for the shared figure.
    """
    os.environ.setdefault("MPLCONFIGDIR", str(experiment.parents[1] / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best_epochs = [max(record["validation_history"], key=lambda point: point["scores"]["CIDEr_D"])["epoch"]
                   for record in records if record["validation_history"]]
    max_epoch = max(30, max(best_epochs, default=0) + 15)
    destination = experiment / "results/curves"
    destination.mkdir(parents=True, exist_ok=True)
    for metric, filename in (("CIDEr_D", "validation_cider_d.png"),
                             ("BLEU_4", "validation_bleu4.png")):
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for record in records:
            points = [point for point in record["validation_history"] if metric in point["scores"]]
            axis.plot([point["epoch"] for point in points],
                      [point["scores"][metric] * 100 for point in points],
                      label=record["run"],
                      linestyle="--" if record.get("status") else "-")
            if "selected_epoch" in record:
                selected = next(point for point in points
                                if point["epoch"] == record["selected_epoch"])
                axis.scatter(selected["epoch"], selected["scores"][metric] * 100,
                             marker="*", s=110, color="black", zorder=4)
        axis.set(xlabel="Epoch", ylabel=f"{metric} x100", xlim=(0, max_epoch))
        axis.grid(alpha=0.25)
        axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        figure.tight_layout()
        figure.savefig(destination / filename, dpi=150, bbox_inches="tight")
        plt.close(figure)
    (destination / "validation_metrics.png").unlink(missing_ok=True)


def grammar_mark(judgments: dict, sample: str, run: str, caption: str) -> str:
    """Show a reviewed grammar mark only when its exact prediction text matches.

    Args:
        judgments: Review annotations indexed by sample and run.
        sample: Stable test-image or Web-image identifier.
        run: Stored run identifier, before display formatting.
        caption: Exact generated text currently being displayed.

    Returns:
        Reviewed mark, or 未判定 when the prediction is new or has changed.
    """
    item = judgments.get((sample, run))
    return item["mark"] if item and item["caption"] == caption else "未判定"


def preview_predictions(records: list[dict], experiment: Path, definition: dict) -> str:
    """Render fixed test images and side-by-side model caption tables.

    Args:
        records: Completed test records with prediction JSON paths.
        experiment: Destination for preview thumbnails.
        definition: Shared manifest containing prediction-independent preview IDs.

    Returns:
        Markdown with one image and one cross-model caption table per sample.
    """
    ids = definition["preview_image_ids"]
    reference = ROOT / definition["splits"]["test"]["reference"]
    images, references = load_coco_caption_split(reference, image_ids=ids)
    predictions = [{row["image_id"]: row["caption"] for row in
                    json.loads(
                        (ROOT / record['prediction_path']).read_text(),
                    )} for record in records]
    destination = experiment / "results/samples"
    destination.mkdir(parents=True, exist_ok=True)
    grammar_path = experiment / "results/caption_grammar.json"
    grammar = json.loads(grammar_path.read_text()) if grammar_path.exists() else {}
    judgments = {(item["sample"], item["run"]): item for item in grammar.get("judgments", [])}
    text = ("文法正誤は生成文ごとの定性判定で、画像との一致・意味の妥当性は評価しない。"
            "captionの名詞句・分詞句は許容し、文頭の大文字・終止符の有無は問わない。"
            "明確な文法誤りや`<unk>`を含む未完成の英語表現を×とする。"
            "〇は表現の自然さを保証しない。\n\n"
            if grammar else "")
    header = ("| モデル・run | 予測文 | 文法正誤 |\n|---|---|:---:|\n" if grammar else
              "| モデル・run | 予測文 |\n|---|---|\n")
    for image_id in ids:
        with Image.open(reference.parent.parent / images[image_id]) as image:
            image = image.convert("RGB")
            image.thumbnail((640, 480))
            image.save(destination / f"{image_id}.jpg", quality=90)
        text += f"#### image_id={image_id}\n\n![test image {image_id}](results/samples/{image_id}.jpg)\n\n"
        reference_caption = html.escape(references[image_id][0]).replace("|", "\\|")
        text += f"参照文の例: {reference_caption}\n\n"
        text += header
        for record, values in zip(records, predictions):
            caption = html.escape(values[image_id]).replace("|", "\\|").replace("\n", " ")
            mark = grammar_mark(judgments, f"test:{image_id}", record["run"], values[image_id])
            suffix = f" {mark} |" if grammar else ""
            text += f'| {record["candidate"]} / {record["run"].replace("_", " ")} | {caption} |{suffix}\n'
        text += "\n"
    web_samples = experiment / "results/web_samples.json"
    if web_samples.exists():
        examples = json.loads(web_samples.read_text())
        text += "#### Web画像の予測例（参照文なし）\n\n"
        text += examples["selection"] + (" 参照文や画像内容との一致を測る指標は付けず、生成文と文法判定を掲載する。\n\n"
                                         if grammar else " 参照文・精度指標は付けず、生成文のみを掲載する。\n\n")
        for sample in examples["samples"]:
            text += f'##### {sample["title"]}\n\n![{sample["title"]}]({sample["image"]})\n\n'
            text += (f'[出典]({sample["source_url"]})：{sample["author"]}、'
                     f'{sample["captured_at"]}撮影、[{sample["license"]}]({sample["license_url"]})。'
                     "配布元の縮小画像を使用。\n\n")
            if sample.get("note"):
                text += sample["note"] + "\n\n"
            text += header
            for prediction in sample["predictions"]:
                caption = html.escape(prediction["caption"]).replace("|", "\\|").replace("\n", " ")
                mark = grammar_mark(judgments, "web:" + sample["id"], prediction["run"], prediction["caption"])
                suffix = f" {mark} |" if grammar else ""
                text += f'| {prediction["candidate"]} / {prediction["run"].replace("_", " ")} | {caption} |{suffix}\n'
            text += "\n"
    return text
