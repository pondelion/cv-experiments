"""echo_bid(README の L10): ECHO-BID(Metz ら、arXiv 2507.17640。v1・v2 の題名が ECHO-BID、v3 は「Not All Starting Points Are
Equal」に改題)の学習のしかたで、F2 の DINOv3 の ViT-B/16 の全体を学習し直す。公式のコードは公開されていない。

論文に書いてあるもの(v1 の 3.3 節・v2 の 3.1.3 節と 3.2 節・v3 の 3 節。どの版も同じ):
    - 損失: オンラインの triplet の損失だけ。batch の中の一番難しい組(batch hardest)、ユークリッドの距離、マージン 0.35
    - 最適化: Adam、学習率 7.5e-6(v1・v2 は 7.5e-6〜1.25e-5 の範囲、v3 は 7.5e-6)、weight decay 1e-6
    - batch: 40 枚、1 物体あたり 4 枚(= 10 物体)
    - データ拡張: 左右の反転、色の揺らし、グレー化、ガウスのぼかし
    - 学習済みのモデルを、小さい学習率で、学習済みの値の近くで学習し直す(層の固定は書いていない = 全体を学習)
論文に書いていないので、この exp で決めたもの(README にも書く):
    - 土台と特徴: F2 と同じ DINOv3 の ViT-B/16(論文は EVA-02 Large。README の L10 の決まり)、最後の LayerNorm の後の CLS(768 次元)を
      そのまま特徴にする(head・BN を足さない。学習の前は F2 と全く同じ特徴になり、「学習済みの値の近くで探す」論文の考えに合う)
    - triplet の距離: 正規化しない特徴のユークリッドの距離(論文の「ユークリッドの距離」のまま)。一番遠い正例と一番近い負例
      (FastReID・TransReID と同じ batch-hard。losses/fastreid.hard_triplet)
    - 入力: 256 × 128(F2 と同じ。元の大きさの切り出しを bilinear で拡大・縮小)、ImageNet の平均・標準偏差で正規化
    - データ拡張の強さ: 左右の反転 0.5、色の揺らし(明るさ・コントラスト・彩度 0.4、色相 0.1)を確率 0.8、グレー化 0.2、
      ガウスのぼかし(カーネル 25 = 縦の約 1 割、σ 0.1〜2.0)を確率 0.5。SimCLR・DINO 系の標準の値
    - 学習率の変化: なし(一定。論文に warmup・減衰の記述がない)。AMP は bf16
    - 長さ: 5 エポック(1 エポック = 学習の切り出しを物体ごとに 4 枚ずつ並べて 1 回り、約 4,400 回の更新)。論文 v1 は「1 エポックで
      val の最高に届くことが多い」、v3 は「全部の学習で 2,600 回以上の更新」。最良の重みは毎エポックの val で選ぶ
    - サンプラー: 物体ごとに 4 枚ずつの塊を並べる(identity_sampler.EpochIdentitySampler。TransReID・CLIP-ReID と同じ)
形の記号: B = batch の切り出しの数、C = 特徴の次元(768)。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.crops import load_index
from mot.lib_common.reid.identity_sampler import EpochIdentitySampler
from mot.lib_common.reid.losses.fastreid import hard_triplet
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod, StepRunner

DINOV3 = "vit_base_patch16_dinov3.lvd1689m"
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Crops(Dataset):
    """切り出しを読み、変換する(物体の番号があれば組にする)。"""

    def __init__(self, files: list[str], labels: np.ndarray | None, transform):
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        x = self.transform(Image.open(self.files[i]).convert("RGB"))
        return x if self.labels is None else (x, int(self.labels[i]))


class EchoBIDRunner(StepRunner):
    """Adam(学習率一定)+ bf16 の 1 回の更新。"""

    def __init__(self, m: "EchoBID", lr: float, weight_decay: float):
        self.m = m
        self.opt = torch.optim.Adam([p for p in m.vit.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)

    def step(self, batch, it: int) -> tuple[float, dict]:
        """1 回の更新(batch-hard の triplet)。"""
        x, y = (t.to(self.m.cfg.device, non_blocking=True) for t in batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = self.m.vit.forward_features(x)[:, 0]
        loss = hard_triplet(f.float(), y, self.m.args.margin)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return float(loss.detach()), {}

    def end_epoch(self, epoch: int, it: int) -> None:
        """学習率は一定なので何もしない。"""

    def lr(self) -> float:
        """今の学習率。"""
        return self.opt.param_groups[0]["lr"]


class EchoBID(ReIDMethod):
    """ECHO-BID の学習のしかたで DINOv3 の ViT-B/16 の全体を学習し直す。"""

    @dataclass
    class Args:
        """方式の値(論文の値と、論文に書いていないのでこの exp で決めた値。モジュールの説明を参照)。

        Attributes:
            size: 入力の (縦, 横)。
            batch_size: batch の大きさ。
            num_instances: 1 物体あたりの切り出しの数。
            margin: triplet のマージン。
            jitter: 色の揺らしの (明るさ, コントラスト, 彩度, 色相)。
            jitter_prob・gray_prob・blur_prob・flip_prob: 各拡張の確率。
            blur_kernel: ぼかしのカーネルの大きさ。
            blur_sigma: ぼかしの σ の範囲。
            eval_batch: 評価の batch の大きさ。
            workers: 読み込みの並列の数。
        """
        size: tuple[int, int] = (256, 128)
        batch_size: int = 40
        num_instances: int = 4
        margin: float = 0.35
        jitter: tuple[float, float, float, float] = (0.4, 0.4, 0.4, 0.1)
        jitter_prob: float = 0.8
        gray_prob: float = 0.2
        blur_prob: float = 0.5
        blur_kernel: int = 25
        blur_sigma: tuple[float, float] = (0.1, 2.0)
        flip_prob: float = 0.5
        eval_batch: int = 128
        workers: int = 8

    defaults = MethodDefaults(optimizer="adam", lr=7.5e-6, weight_decay=1e-6, warmup=0, epochs=5, patience=10**9)

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        a = self.args
        crops = lambda s, st: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{st}_orig")  # noqa: E731
        train_index = {s: crops(s, cfg.train_stride) for s in ev.TRAIN_SETS}
        self.index = {s: crops(s, ev.EVAL_STRIDE) for s in eval_sets}
        keys = [(s, q, c, i) for s, d in train_index.items() for q, c, i in zip(d["seq"], d["cls"], d["id"])]
        ids = {k: n for n, k in enumerate(sorted(set(keys)))}
        labels = np.array([ids[k] for k in keys])
        files = [f for d in train_index.values() for f in d["files"]]
        size, norm = tuple(a.size), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        train_tf = T.Compose([T.Resize(size), T.RandomHorizontalFlip(p=a.flip_prob),
                              T.RandomApply([T.ColorJitter(*a.jitter)], p=a.jitter_prob), T.RandomGrayscale(p=a.gray_prob),
                              T.RandomApply([T.GaussianBlur(a.blur_kernel, sigma=tuple(a.blur_sigma))], p=a.blur_prob),
                              T.ToTensor(), norm])
        self.eval_tf = T.Compose([T.Resize(size), T.ToTensor(), norm])
        self.loader = DataLoader(Crops(files, labels, train_tf), batch_size=a.batch_size,
                                 sampler=EpochIdentitySampler(labels, a.batch_size, a.num_instances, cfg.seed),
                                 num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
        self.vit = timm.create_model(DINOV3, pretrained=True, num_classes=0, img_size=size)
        print(f"学習の切り出し {len(files)} 個、物体 {len(ids)} 個、1 エポック 約 {len(self.loader)} 回の更新", flush=True)

    def train_loader(self) -> DataLoader:
        """1 エポック分の batch。"""
        return self.loader

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> EchoBIDRunner:
        """学習率一定の Adam。"""
        return EchoBIDRunner(self, lr, weight_decay)

    def loss(self, batch):
        """使わない(学習は EchoBIDRunner が行う)。"""
        raise NotImplementedError

    def crop_transform(self):
        """評価の前処理(bilinear の拡大・縮小、ImageNet の正規化)。"""
        return self.eval_tf

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """CLS の特徴(bf16 で計算して fp32 に)。"""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.vit.forward_features(x)[:, 0].float()

    @torch.no_grad()
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴(CLS、fp32 にして返す。計算は bf16)。"""
        out = {}
        for s in names:
            d = self.index[s]
            feats = []
            for x in DataLoader(Crops(d["files"], None, self.eval_tf), batch_size=self.args.eval_batch, num_workers=self.args.workers):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feats.append(self.vit.forward_features(x.to(self.cfg.device))[:, 0].float().cpu())
            out[s] = {"feat": torch.cat(feats).numpy(), **{k: d[k] for k in ("seq", "frame", "id", "cls")}}
        return out
