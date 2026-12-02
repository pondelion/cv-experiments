"""事前学習の効果の可視化(README の「事前学習の効果の可視化」): backbone の特徴を 3 通りの図にして、条件ごとに横に並べる。

    - PCA: 最後の層のパッチの特徴を、画像ごと・重みごとに主成分分析し、上位 3 成分を RGB にする(DINOv2・DINOv3 の論文の図)
    - 注意: 最後の層の、先頭のトークン(DINOv3 は CLS、ImageNet の作りは register)からパッチへの注意の重み(頭で平均)
    - 類似度: 正解の物体の枠の中心のパッチの特徴と、全部のパッチの特徴の cos の類似度
サンプル: test の役のセット(coco_val_test_cls8)から、8 クラスそれぞれについて、そのクラスの物体(群衆でない)が画像の 15〜50% を
占める最初の画像を 1 枚ずつ選ぶ(決まった規則。全部の重みで同じ画像)。入力は長い辺を 448 にし、16 の倍数に切り詰める。
出力: results/ssl_vis/{pca,attn,sim}.jpg(行 = 画像、列 = 元の画像と重みごとの図)。図の中の文字は英語(字体に日本語がないため)。

使い方(このフォルダで): ../../../.venv/bin/python visualize_features.py --weights "DINOv3 (LVD-1689M)=dinov3" \
    "Supervised (ImageNet-1K)=in1k" "Scratch (no data)=scratch"
    列の名前は「学習の手法 (学習に使ったデータ)」。追加で学習したものは "DINOv3 (LVD-1689M -> Synthetic)" のように順に書く。
    重みの書き方: dinov3 / in1k / scratch(timm の重み)か、事前学習の重みのファイル(runs/{名前}/teacher_backbone.pt。backbone の名前は
    同じ場所の config.json から読む)。
形の記号: N = パッチの数、C = 特徴の次元、h・w = パッチの縦・横の数。
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import timm
import torch
from PIL import Image, ImageDraw

import common

TEST_SET = common.REPO_ROOT / "datasets/sets/coco_val_test_cls8.json"
LONG = 448
PATCH = 16
TIMM = {"dinov3": ("vit_base_patch16_dinov3.lvd1689m", True), "in1k": ("vit_base_patch16_rope_reg1_gap_256.sbb_in1k", True),
        "scratch": ("vit_base_patch16_dinov3", False)}
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def pick_samples() -> list[tuple[dict, list[float]]]:
    """8 クラスそれぞれについて、そのクラスの物体が画像の 15〜50% を占める最初の画像を選ぶ。

    Returns:
        (画像の情報, その物体の枠 [x, y, w, h]) の並び。
    """
    d = json.loads(TEST_SET.read_text())
    imgs = {im["id"]: im for im in d["images"]}
    out, used = [], set()
    for c in d["categories"]:
        for a in sorted(d["annotations"], key=lambda a: a["image_id"]):
            im = imgs[a["image_id"]]
            frac = a["area"] / (im["width"] * im["height"])
            if a["category_id"] == c["id"] and not a.get("iscrowd") and 0.15 <= frac <= 0.5 and im["id"] not in used:
                out.append((im, a["bbox"]))
                used.add(im["id"])
                break
    return out


def load_model(spec: str) -> torch.nn.Module:
    """重みの書き方から ViT を作る(注意の重みを取れるように、最後の層の注意は fused にしない)。

    Args:
        spec: dinov3 / in1k / scratch か、事前学習の重みのファイル。

    Returns:
        eval の ViT(任意の大きさの入力を受ける)。
    """
    if spec in TIMM:
        name, pre = TIMM[spec]
        torch.manual_seed(0)  # スクラッチの初期値をそろえる
        m = timm.create_model(name, pretrained=pre, num_classes=0, dynamic_img_size=True)
    else:
        cfg = json.loads((Path(spec).parent / "config.json").read_text())
        m = timm.create_model(cfg["backbone"], pretrained=False, num_classes=0, dynamic_img_size=True)
        m.load_state_dict(torch.load(spec, map_location="cpu"), strict=False)
    m.blocks[-1].attn.fused_attn = False
    return m.eval()


def to_input(im: dict) -> tuple[torch.Tensor, Image.Image, float]:
    """画像を読み、長い辺を LONG にして 16 の倍数に切り詰め、正規化する。

    Args:
        im: 画像の情報(file_name)。

    Returns:
        (入力 (1, 3, H, W), 表示用の画像, 縮めた倍率)。
    """
    img = Image.open(common.REPO_ROOT / "datasets" / im["file_name"]).convert("RGB")
    s = LONG / max(img.size)
    w, h = int(img.width * s) // PATCH * PATCH, int(img.height * s) // PATCH * PATCH
    img = img.resize((w, h), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()[None], img, s


@torch.no_grad()
def features(m: torch.nn.Module, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """パッチの特徴と、先頭のトークンからパッチへの注意を取る。

    Args:
        m: ViT。
        x: 入力 (1, 3, H, W)。

    Returns:
        (パッチの特徴 (N, C), 先頭のトークンからパッチへの注意 (N,)(頭で平均))。
    """
    store = {}
    h = m.blocks[-1].attn.attn_drop.register_forward_hook(lambda mod, inp, out: store.__setitem__("attn", inp[0]))
    tok = m.forward_features(x)[0]  # (prefix + N, C)
    h.remove()
    p = m.num_prefix_tokens
    attn = store["attn"][0].mean(0)[0, p:]  # (頭, T, T) -> (N,) 先頭のトークンから
    return tok[p:].float().numpy(), attn.float().numpy()


def heat(img: Image.Image, v: np.ndarray, hw: tuple[int, int]) -> Image.Image:
    """パッチの値 (N,) を 0〜1 にして、色にして画像に重ねる。"""
    v = (v - v.min()) / max(v.max() - v.min(), 1e-8)
    rgb = (matplotlib.colormaps["jet"](v.reshape(hw))[..., :3] * 255).astype(np.uint8)
    over = Image.fromarray(rgb).resize(img.size, Image.NEAREST)
    return Image.blend(img, over, 0.5)


def mark(img: Image.Image, qy: int, qx: int) -> Image.Image:
    """類似度の起点のパッチを、黒い縁のマゼンタの丸と十字で描く(jet の色の地図にない色で目立たせる)。

    Args:
        img: 画像(縮めた後の大きさ)。
        qy: 起点のパッチの縦の番号。
        qx: 起点のパッチの横の番号。

    Returns:
        描いた画像(元の画像は変えない)。
    """
    out = img.copy()
    d = ImageDraw.Draw(out)
    cx, cy, r = (qx + 0.5) * PATCH, (qy + 0.5) * PATCH, 11
    for w, col in ((7, (0, 0, 0)), (3, (255, 0, 255))):  # 黒い縁 → マゼンタ
        d.line([cx - r - 8, cy, cx + r + 8, cy], fill=col, width=w)
        d.line([cx, cy - r - 8, cx, cy + r + 8], fill=col, width=w)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 0, 255), outline=(0, 0, 0), width=3)
    return out


def pca_rgb(f: np.ndarray, hw: tuple[int, int], size: tuple[int, int]) -> Image.Image:
    """パッチの特徴の上位 3 主成分を RGB にした画像。"""
    f = f - f.mean(0)
    _, _, vt = np.linalg.svd(f, full_matrices=False)
    z = f @ vt[:3].T  # (N, 3)
    z = (z - z.min(0)) / np.maximum(z.max(0) - z.min(0), 1e-8)
    return Image.fromarray((z.reshape(*hw, 3) * 255).astype(np.uint8)).resize(size, Image.NEAREST)


def main() -> None:
    """選んだ画像と重みで 3 通りの図を作り、並べて保存する。"""
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="列の名前=重み(例 DINOv3=dinov3)")
    a = p.parse_args()
    cols = [w.split("=", 1) for w in a.weights]
    models = [(name, load_model(spec)) for name, spec in cols]
    samples = pick_samples()
    rows = {k: [] for k in ("pca", "attn", "sim")}
    for im, box in samples:
        x, img, s = to_input(im)
        hw = (x.shape[2] // PATCH, x.shape[3] // PATCH)
        bx = [v * s for v in box]
        shown = img.copy()
        ImageDraw.Draw(shown).rectangle([bx[0], bx[1], bx[0] + bx[2], bx[1] + bx[3]], outline=(255, 0, 0), width=3)
        qy, qx = int(min((bx[1] + bx[3] / 2) // PATCH, hw[0] - 1)), int(min((bx[0] + bx[2] / 2) // PATCH, hw[1] - 1))
        q = qy * hw[1] + qx  # 類似度の起点のパッチ
        r = {k: [shown] for k in rows}
        r["sim"] = [mark(shown, qy, qx)]
        for _, m in models:
            f, att = features(m, x)
            fn = f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-8)
            r["pca"].append(pca_rgb(f, hw, img.size))
            r["attn"].append(heat(img, att, hw))
            r["sim"].append(mark(heat(img, fn @ fn[q], hw), qy, qx))
        for k in rows:
            rows[k].append(r[k])
    out = common.EXP_DIR / "results" / "ssl_vis"
    out.mkdir(parents=True, exist_ok=True)
    cell, top = 224, 40  # 見出しは 2 行まで(" -> " で改行)
    names = ["image"] + [n.replace(" -> ", "\n-> ") for n, _ in cols]
    for k, grid in rows.items():
        canvas = Image.new("RGB", (cell * len(names), top + cell * len(grid)), "white")
        d = ImageDraw.Draw(canvas)
        for j, n in enumerate(names):
            d.multiline_text((j * cell + 4, 4), n, fill=(0, 0, 0))
        for i, r in enumerate(grid):
            for j, im_ in enumerate(r):
                t = im_.copy()
                t.thumbnail((cell, cell))
                canvas.paste(t, (j * cell, top + i * cell))
        canvas.save(out / f"{k}.jpg", quality=90)
        print(out / f"{k}.jpg", flush=True)
    (out / "samples.json").write_text(json.dumps([{"image_id": im["id"], "file_name": im["file_name"], "box": b} for im, b in samples],
                                                 indent=1))


if __name__ == "__main__":
    main()
