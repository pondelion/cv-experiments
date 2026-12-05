"""正解の枠の切り出しの保存と読み込みと Dataset(画像を学習する方式で、毎回大きいフレームの画像を読まないため)。

切り出しの決まりは評価と同じ(data.sample_instances: stride フレームおき、枠の幅・高さ 16 画素以上。枠は画像の内側に切り詰める)。
保存の形: {置き場}/{番号:07d}.jpg(縦 × 横 = size に引き伸ばしたもの。size が None なら元の大きさのまま)と
index.npz(seq・frame・id・cls。番号の順)。元の大きさの切り出しは、公式どおりに読み込みのときに拡大・縮小する方式(L1 の FastReID)のため。
形の記号: N = 切り出しの数、D = 特徴の次元。
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info

from mot.lib_common.reid.data import load_instances, sample_instances
from mot.lib_common.sets import load_sequences

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _crop_frame(job: tuple) -> None:
    """1 枚のフレームの全部の切り出しを保存する(Pool の作業)。

    Args:
        job: (フレームの画像のパス, 切り出しの (縦, 横)(None なら元の大きさのまま), [(保存先, 枠 (左上の x, 左上の y, 幅, 高さ))])。
    """
    path, size, items = job
    img = Image.open(path).convert("RGB")
    for out, (x, y, w, h) in items:
        x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(img.width), x + w), min(float(img.height), y + h)
        if x1 - x0 < 1 or y1 - y0 < 1:  # 画像の外の枠(features.crop と同じ扱い)
            x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
        c = img.crop((x0, y0, x1, y1))
        (c if size is None else c.resize((size[1], size[0]), Image.BILINEAR)).save(out, quality=95)


def save_crops(set_name: str, stride: int, out: Path, size: tuple[int, int] | None = (384, 128), workers: int = 8) -> int:
    """セットの切り出しを保存する(torch を読み込む前に呼ぶ。Pool を使うため)。

    Args:
        set_name: セットの名前。
        stride: 切り出しのフレームの間隔。
        out: 置き場。
        size: 切り出しの (縦, 横)。None なら元の大きさのまま保存する。
        workers: 並列の数。

    Returns:
        切り出しの数。
    """
    out.mkdir(parents=True, exist_ok=True)
    paths = {q.name: q.image_paths() for q in load_sequences(set_name)}
    ins = sorted(sample_instances(load_instances(set_name), stride), key=lambda i: (i.seq, i.frame))
    jobs = {}
    for k, i in enumerate(ins):
        jobs.setdefault(paths[i.seq][i.frame], []).append((str(out / f"{k:07d}.jpg"), i.box))
    with Pool(workers) as pool:
        pool.map(_crop_frame, [(p, size, it) for p, it in jobs.items()], chunksize=16)
    np.savez(out / "index.npz", seq=np.array([i.seq for i in ins]), frame=np.array([i.frame for i in ins]),
             id=np.array([i.track_id for i in ins]), cls=np.array([i.cls for i in ins]))
    return len(ins)


def load_index(root: Path) -> dict:
    """保存した切り出しの一覧を読む。

    Args:
        root: 置き場。

    Returns:
        {"files": JPEG のパスの並び, "seq", "frame", "id", "cls": (N,)}。
    """
    z = np.load(root / "index.npz")
    return {"files": [str(root / f"{k:07d}.jpg") for k in range(len(z["seq"]))], **{k: z[k] for k in z.files}}


def read_crop(path: str, train: bool, rng: np.random.Generator | None = None, pad: int = 10) -> np.ndarray:
    """切り出しを読み、正規化する(学習のときは左右の反転と、余白をつけてからの切り取りをする。bagtricks の基本の拡張)。

    Args:
        path: JPEG のパス。
        train: 拡張をする。
        rng: 乱数(train のとき)。
        pad: 余白の画素の数。

    Returns:
        切り出し (3, H, W) の float32。
    """
    x = np.asarray(Image.open(path), dtype=np.float32) / 255  # (H, W, 3)
    if train:
        if rng.random() < 0.5:
            x = x[:, ::-1]
        h, w = x.shape[:2]
        x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))  # 黒で埋める(FastReID の Pad と同じ。正規化の前)
        t, l = rng.integers(0, 2 * pad + 1, 2)
        x = x[t:t + h, l:l + w]
    return np.ascontiguousarray(((x - MEAN) / STD).transpose(2, 0, 1))  # (H, W, 3) -> (3, H, W)


class CropDataset(Dataset):
    """保存した切り出しを読む(train のときは拡張する)。

    Args:
        files: 切り出しの JPEG のパスの並び。
        train: 拡張(左右の反転・余白をつけてからの切り取り)をする。
        seed: 拡張の乱数の種(worker ごとに worker の番号を足す)。
    """

    def __init__(self, files: list[str], train: bool, seed: int = 0):
        self.files, self.train, self.seed, self.rng = files, train, seed, None

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int | tuple) -> torch.Tensor | tuple:
        """切り出しを 1 つ読む。

        Args:
            i: 番号。(番号, 付け札…) の組なら、付け札もそのまま返す(sampler が付けた batch の中の情報。pair_sampling)。

        Returns:
            切り出し (3, H, W)。組のときは (切り出し, 付け札…)。
        """
        if self.rng is None:
            w = get_worker_info()
            self.rng = np.random.default_rng(self.seed + (w.id if w else 0))
        n, tags = (i[0], i[1:]) if isinstance(i, tuple) else (i, None)
        x = torch.from_numpy(read_crop(self.files[n], self.train, self.rng))
        return x if tags is None else (x, *tags)


@torch.no_grad()
def crop_features(model: torch.nn.Module, index: dict, device: str = "cuda", batch: int = 256, workers: int = 8) -> dict:
    """評価のセットの全部の切り出しの特徴を出し、evaluate.evaluate に渡す形にする。

    Args:
        model: 切り出し (B, 3, H, W) → 特徴 (B, D) のモデル(eval にしてから渡す)。
        index: load_index の返り値。
        device: 計算する装置。
        batch: まとめて通す数。
        workers: 読み込みの並列の数。

    Returns:
        {"feat": (N, D) の float32, "seq", "frame", "id", "cls"}。
    """
    feats = []
    for x in DataLoader(CropDataset(index["files"], False), batch_size=batch, num_workers=workers):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats.append(model(x.to(device)).float().cpu())
    return {"feat": torch.cat(feats).numpy(), **{k: index[k] for k in ("seq", "frame", "id", "cls")}}
