"""samevideo_infonce(README の L0b、独自の基準): FastReID の SBS の R50(models/sbs.py)を、同じ動画の中だけで見分ける
フレームの単位の InfoNCE(losses/frame_infonce.py、pair_sampling.FrameBatchSampler)で学習する。

切り出しは crops.py で保存したもの({out_dir}/crops/)。拡張は左右の反転と余白をつけた切り取りだけ。最適化は SBS の公式と同じ
Adam(lr 3.5e-4、weight decay 5e-4)、AMP。warmup の後に cosine。
形の記号: B = batch の切り出しの数、C = 特徴の次元。
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.crops import CropDataset, crop_features, load_index
from mot.lib_common.reid.losses import frame_infonce
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod
from mot.lib_common.reid.models import SBS
from mot.lib_common.reid.pair_sampling import FrameBatchSampler, PairIndex


class SameVideoInfoNCE(ReIDMethod):
    """SBS の R50 を、フレームの単位の InfoNCE で学習する。"""

    @dataclass
    class Args:
        """方式の値。

        Attributes:
            frames: 1 step のフレームの数。
            per_frame: 1 枚のフレームの問いの数の上限。
            temperature: InfoNCE の温度。
            workers: 切り出しの読み込みの並列の数。
        """
        frames: int = 4
        per_frame: int = 16
        temperature: float = 0.07
        workers: int = 8

    # 1 エポック = 使えるフレーム(約 1.9 万枚)を全部 1 回(4 フレームずつで約 4,750 step)
    defaults = MethodDefaults(optimizer="adam", lr=3.5e-4, weight_decay=5e-4, warmup=500, epochs=10)

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        crops = lambda s, st: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{st}")  # noqa: E731
        train_index = [crops(s, cfg.train_stride) for s in ev.TRAIN_SETS]
        self.index = {s: crops(s, ev.EVAL_STRIDE) for s in eval_sets}
        pairs = PairIndex(train_index, ev.GAPS)
        sampler = FrameBatchSampler(pairs, self.args.frames, self.args.per_frame, rng)
        files = [f for d in train_index for f in d["files"]]
        self.loader = DataLoader(CropDataset(files, True, cfg.seed), batch_sampler=sampler, num_workers=self.args.workers,
                                 pin_memory=True)
        self.model = SBS(pretrained=True)
        print(f"学習の切り出し {len(pairs)} 個、物体 {len(pairs.members)} 個、1 エポック {len(self.loader)} step", flush=True)

    def train_loader(self) -> DataLoader:
        """1 エポック分の batch(sampler がエポックごとにフレームを並べ替える)。

        Returns:
            (切り出し (B, 3, H, W), batch の中のフレームの番号 (B,), 正例か (B,)) を出す DataLoader。
        """
        return self.loader

    def loss(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """フレームの単位の InfoNCE。

        Args:
            batch: (切り出し (B, 3, H, W), batch の中のフレームの番号 (B,), 正例か (B,))。

        Returns:
            (損失, {})。
        """
        x, frame, is_pos = (t.to(self.cfg.device, non_blocking=True) for t in batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = self.model(x).float()  # (B, C)
        return frame_infonce(e, frame, is_pos, self.args.temperature), {}

    def crop_transform(self):
        """評価の前処理(crops.read_crop と同じ: bilinear で 384 × 128、ImageNet の正規化)。"""
        import torchvision.transforms as T
        from mot.lib_common.reid.crops import MEAN, STD
        return T.Compose([T.Resize(SBS.crop_size), T.ToTensor(), T.Normalize(MEAN.tolist(), STD.tolist())])

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """SBS の特徴(crops.crop_features と同じく bf16 で計算して fp32 に)。"""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(x).float()

    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴。

        Args:
            names: セットの名前の並び。

        Returns:
            {セット: {"feat", "seq", "frame", "id", "cls"}}。
        """
        return {s: crop_features(self.model, self.index[s], self.cfg.device) for s in names}
