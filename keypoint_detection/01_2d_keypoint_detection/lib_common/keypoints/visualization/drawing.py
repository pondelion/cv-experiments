"""Schema-driven ground-truth/prediction comparison panels."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

COLORS = ("#00d4ff", "#ffbf00", "#ff64d8", "#78ff55", "#bba0ff")


def prediction_caption(
    count: int, input_condition: str, uses_gt_boxes: bool
) -> str:
    """Label GT-box keypoint estimates separately from actual detections.

    Args:
        count: Number of predicted keypoint sets.
        input_condition: Crop/mask input or detection display threshold.
        uses_gt_boxes: Whether object boxes were supplied as ground truth.

    Returns:
        Caption that never calls GT-box estimates detected instances.
    """
    if uses_gt_boxes:
        return f"Keypoint prediction | {input_condition}"
    return f"Detected instances: {count} | {input_condition}"


def point_display_mask(
    prediction: dict, reference: dict | None, is_gt: bool = False
) -> list[bool]:
    """Choose finite points with known GT coordinates for paired displays.

    Args:
        prediction: COCO-format point record to draw.
        reference: Corresponding crop annotation, or None for full-image mode.
        is_gt: Interpret the record's third values as GT visibility labels.

    Returns:
        Point mask; both visible and occluded labeled GT points are included.

    Raises:
        ValueError: Prediction and reference point counts differ.
    """
    values = prediction["keypoints"]
    points = [values[i : i + 3] for i in range(0, len(values), 3)]
    labels = reference["keypoints"][2::3] if reference is not None else None
    if labels is not None and len(labels) != len(points):
        raise ValueError("GT and prediction point counts differ")
    return [
        all(math.isfinite(value) for value in point[:2])
        and (point[2] > 0 if is_gt else True)
        and (labels[index] > 0 if labels is not None else True)
        for index, point in enumerate(points)
    ]


def render_comparison(
    source: Path,
    ground_truth: list[dict],
    predictions: list[dict],
    edges: list[list[int]],
    title: str,
    output: Path,
    prediction_label: str,
    uses_gt_boxes: bool = True,
) -> None:
    """Save two compact panels without padding around the image.

    Args:
        source: Original image path.
        ground_truth: COCO annotations; visibility zero means unknown.
        predictions: Already selected COCO-format predictions.
        edges: Zero-based point connections from the dataset schema.
        title: Model and checkpoint condition.
        output: Destination JPEG path.
        prediction_label: Display threshold or input condition.
        uses_gt_boxes: Match GT-box predictions to GT point availability.
            Unlabeled GT points and their edges are omitted on both sides.
    """
    references = {row["id"]: row for row in ground_truth}
    reference_indices = {row["id"]: i for i, row in enumerate(ground_truth)}
    explicit_ids = all("annotation_id" in row for row in predictions)
    if (
        uses_gt_boxes
        and not explicit_ids
        and len(predictions) != len(ground_truth)
    ):
        raise ValueError("GT-box visualization requires one prediction per GT")
    font = ImageFont.truetype("DejaVuSans.ttf", 12)
    with Image.open(source) as image:
        image = image.convert("RGB")
    # Bound both dimensions without upscaling or adding letterbox borders.
    base = ImageOps.contain(
        image, (min(480, image.width), min(480, image.height))
    )
    width, height = base.size
    scale_x = width / image.width
    scale_y = height / image.height
    panels = [base.copy(), base.copy()]
    for panel, rows, is_gt in (
        (panels[0], ground_truth, True),
        (panels[1], predictions, False),
    ):
        draw = ImageDraw.Draw(panel)
        for instance, row in enumerate(rows):
            values = row["keypoints"]
            points = [values[i : i + 3] for i in range(0, len(values), 3)]
            # Use annotation availability, never prediction confidence, to
            # align the evaluated point subset in paired GT-box panels.
            reference = None
            color_index = instance
            if uses_gt_boxes:
                if not is_gt and "annotation_id" in row:
                    reference = references[row["annotation_id"]]
                    color_index = reference_indices[row["annotation_id"]]
                else:
                    reference = ground_truth[instance]
            known = point_display_mask(row, reference, is_gt)
            xy = [(point[0] * scale_x, point[1] * scale_y) for point in points]
            color = COLORS[color_index % len(COLORS)]
            for a, b in edges:
                if known[a] and known[b]:
                    draw.line([xy[a], xy[b]], fill=color, width=2)
            for point, visible, position in zip(points, known, xy):
                if not visible:
                    continue
                x, y = position
                bounds = (x - 3, y - 3, x + 3, y + 3)
                fill = color if not is_gt or point[2] == 2 else None
                draw.ellipse(bounds, fill=fill, outline=color, width=2)
    header_height = 42
    canvas = Image.new("RGB", (width * 2, height + header_height), "white")
    draw = ImageDraw.Draw(canvas)
    # Full condition names remain available in the gallery and file paths.
    while font.getlength(title) > canvas.width - 12:
        title = title[:-4] + "..."
    draw.text((6, 2), title, font=font, fill="black")
    labels = (
        f"Ground truth: {len(ground_truth)}",
        prediction_caption(len(predictions), prediction_label, uses_gt_boxes),
    )
    for index, (panel, label) in enumerate(zip(panels, labels)):
        draw.text((index * width + 6, 22), label, font=font, fill="black")
        canvas.paste(panel, (index * width, header_height))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=78, optimize=True, progressive=True)
