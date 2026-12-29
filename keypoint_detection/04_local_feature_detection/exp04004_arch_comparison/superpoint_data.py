"""Data steps of P1 SuperPoint that are not training runs.

    shapes  Render Synthetic Shapes (stage 1 data) into datasets/<cache>.
    export  Homographic adaptation with a MagicPoint checkpoint: pseudo
            keypoints for every COCO training image (stages 2 and 4 labels).

Usage (from the repository root):
    .venv/bin/python -u keypoint_detection/04_local_feature_detection/exp04004_arch_comparison/superpoint_data.py \
        shapes [--workers 4]
    .venv/bin/python -u keypoint_detection/04_local_feature_detection/exp04004_arch_comparison/superpoint_data.py \
        export --checkpoint runs/p1_superpoint_s1_magicpoint_shapes/best.pt \
        --out runs/p1_superpoint_s1_magicpoint_shapes/labels.npz [--device cuda]

Export follows magic-point_coco_export.yaml: 100 homographies, mean
aggregation, box NMS 4 px, threshold 0.015, valid margin 3. The official code
resizes and centre-crops COCO to 240 x 320; here the whole image is resized
(short side 240, long side rounded to a multiple of 8) because our training
views may come from any part of the image. Points are saved in source-image
pixels.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib_common"))

from local_features import synthetic_shapes  # noqa: E402
from local_features.models.superpoint import SuperPointModel, box_nms, homographic_adaptation  # noqa: E402

REPOSITORY = HERE.parents[2]
DATASETS = REPOSITORY / "datasets"


def render_one(args: tuple[str, str]) -> str:
    primitive, out = args
    started = time.time()
    synthetic_shapes.generate(primitive, Path(out))
    return f"{primitive}: {time.time() - started:.0f} s"


def shapes(args) -> None:
    out = DATASETS / args.cache
    out.mkdir(parents=True, exist_ok=True)
    todo = [(p, str(out)) for p in synthetic_shapes.PRIMITIVES if not (out / f"{p}.npz").exists()]
    with Pool(args.workers) as pool:
        for message in pool.imap_unordered(render_one, todo):
            print(message, flush=True)


@torch.no_grad()
def export(args) -> None:
    device = torch.device(args.device)
    model = SuperPointModel(stage="magicpoint_coco", pretrained_backbone=False)  # weights come from the checkpoint
    model.load_state_dict(torch.load(HERE / args.checkpoint, map_location="cpu", weights_only=True)["model"])
    network = model.network.to(device).eval()
    names = json.loads((DATASETS / args.train_set).read_text())["file_names"][:args.limit]
    lengths, points = [], []
    started = time.time()
    for i, name in enumerate(names):
        image = cv2.imread(str(DATASETS / name), cv2.IMREAD_GRAYSCALE)
        h, w = image.shape
        scale = args.short_side / min(h, w)
        rw, rh = round(w * scale / 8) * 8, round(h * scale / 8) * 8
        resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
        gray = torch.from_numpy(resized).float().div(255)[None, None].to(device)
        rng = np.random.RandomState(args.seed + i)
        probability = homographic_adaptation(network, gray, rng, num=args.num)
        kept = box_nms(probability, 4, args.threshold).cpu().numpy()
        # Resized pixel centres -> source pixel centres.
        source = (kept + 0.5) * np.array([w / rw, h / rh]) - 0.5
        lengths.append(len(source))
        points.append(source.astype(np.float32))
        if (i + 1) % 500 == 0 or i + 1 == len(names):
            print(f"{i + 1}/{len(names)} images, mean {np.mean(lengths):.0f} points, "
                  f"{(time.time() - started) / (i + 1):.3f} s/image", flush=True)
    out = HERE / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, names=np.array(names), lengths=np.array(lengths), points=np.concatenate(points))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("shapes")
    p.add_argument("--cache", default="synthetic_shapes_v1")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train_set", default="sets/local_features/coco_homography_train_20k_v1.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num", type=int, default=100)
    p.add_argument("--threshold", type=float, default=0.015)
    p.add_argument("--short_side", type=int, default=240)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    {"shapes": shapes, "export": export}[args.command](args)


if __name__ == "__main__":
    main()
