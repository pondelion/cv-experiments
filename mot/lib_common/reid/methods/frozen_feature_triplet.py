"""frozen_feature_triplet(README の L0a、独自の基準): 学習なしの DINOv3 の ViT-B/16 の特徴を固定し、残差の形の MLP の head
(models/mlp_head.py)だけを triplet の損失(losses/triplet.py)で学習する。

組は pair_sampling.PairIndex(正例 = 15〜60 フレーム離れた同じ物体、負例 = 同じフレームの別の物体。選び方は mining)。
backbone は固定なので、切り出しの特徴を先に 1 回だけ計算して保存する(features.cached_features。{out_dir}/cache/dinov3_vitb/)。
形の記号: N = 切り出しの数、B = 問いの数、C = 特徴の次元。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.features import DINOv3Feature, cached_features
from mot.lib_common.reid.losses import triplet_loss
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod
from mot.lib_common.reid.models import ResidualMLPHead
from mot.lib_common.reid.pair_sampling import PairIndex

DINOV3 = "vit_base_patch16_dinov3.lvd1689m"


class FrozenFeatureTriplet(ReIDMethod):
    """固定した DINOv3 の特徴 + 残差の MLP の head を triplet で学習する。"""

    @dataclass
    class Args:
        """方式の値。

        Attributes:
            batch: 1 step の問いの数。
            margin: triplet のマージン(FastReID の既定と同じ)。
            mining: 組の選び方("random" / "hard" / "semihard")。
            hidden: MLP の中間の次元。
        """
        batch: int = 1024
        margin: float = 0.3
        mining: str = "semihard"
        hidden: int = 768

    defaults = MethodDefaults(optimizer="adamw", lr=1e-4, weight_decay=0.05, warmup=0, epochs=20)  # 1 エポック = 全部の問いを 1 回

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        dev = cfg.device
        cache = lambda s, st: Path(cfg.out_dir) / "cache" / "dinov3_vitb" / f"{s}_s{st}.npz"  # noqa: E731
        backbone = DINOv3Feature(DINOV3).to(dev)
        train = [cached_features(backbone, s, cfg.train_stride, cache(s, cfg.train_stride)) for s in ev.TRAIN_SETS]
        self.data = {s: cached_features(backbone, s, ev.EVAL_STRIDE, cache(s, ev.EVAL_STRIDE)) for s in eval_sets}
        del backbone
        torch.cuda.empty_cache()
        self.pairs = PairIndex(train, ev.GAPS)
        self.anchors = self.pairs.anchors()
        self.register_buffer("feat", torch.from_numpy(np.concatenate([d["feat"] for d in train])), persistent=False)  # (N, C)
        self.head = ResidualMLPHead(self.feat.shape[1], self.args.hidden)
        print(f"学習の切り出し {len(self.pairs)} 個、物体 {len(self.pairs.members)} 個、問い {len(self.anchors)} 個", flush=True)

    def train_loader(self) -> list[np.ndarray]:
        """1 エポック分の batch: 全部の問いを並べ替えて batch 個ずつに分ける。

        Returns:
            問いの番号 (B,) の並び。
        """
        return np.array_split(self.rng.permutation(self.anchors), len(self.anchors) // self.args.batch)

    def loss(self, idx: np.ndarray) -> tuple[torch.Tensor, dict]:
        """triplet の損失。

        Args:
            idx: 問いの番号 (B,)。

        Returns:
            (損失, {})。
        """
        p, a = self.pairs, self.args
        loss = triplet_loss(lambda ids: self.head(self.feat[ids]), idx, [p.positives(n) for n in idx],
                            [p.negatives(n) for n in idx], a.mining, a.margin, self.rng)
        return loss, {}

    def crop_transform(self):
        """F2 と同じ前処理(features.crop: bilinear で 256 × 128、ImageNet の正規化)。"""
        import torchvision.transforms as T
        from mot.lib_common.reid.features import MEAN, STD
        return T.Compose([T.Resize((256, 128)), T.ToTensor(), T.Normalize(MEAN.tolist(), STD.tolist())])

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """固定した DINOv3 の CLS に head を通した特徴(DINOv3 は保存する重みに入れないので、初めて呼ばれたときに作る)。"""
        if getattr(self, "_backbone", None) is None:
            object.__setattr__(self, "_backbone", DINOv3Feature(DINOV3).to(x.device))
        return self.head(self._backbone(x).float()).float()

    def embed(self, names: list[str]) -> dict:
        """head を通した評価のセットの特徴。

        Args:
            names: セットの名前の並び。

        Returns:
            {セット: {"feat", "seq", "frame", "id", "cls"}}。
        """
        dev = self.feat.device
        return {s: self.data[s] | {"feat": self.head(torch.from_numpy(self.data[s]["feat"]).to(dev)).float().cpu().numpy()}
                for s in names}
