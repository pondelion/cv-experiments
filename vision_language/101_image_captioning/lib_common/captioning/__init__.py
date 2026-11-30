"""Image captioning data, models, training and evaluation shared across experiments."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = Path(__file__).resolve().parents[2]
CACHE = ROOT / "vision_language/.cache"
ANNOTATIONS = ROOT / "datasets/coco_caption_karpathy/annotations"
