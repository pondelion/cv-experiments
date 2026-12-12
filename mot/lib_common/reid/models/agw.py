"""FastReID の AGW(`configs/Base-AGW.yml` = Base-bagtricks + non-local + GeM。VLA-ReID の公式の段階 1 の encoder の作り)を
自作したもの。

公式との対応(SBS(models/sbs.py)との違いだけ):
    - pooling: GeM の p は固定の 3(公式の GeneralizedMeanPooling。SBS は p を学習する GeneralizedMeanPoolingP)
    - 特徴: BNNeck の前(NECK_FEAT: before)。triplet と評価・追跡はこの特徴、分類は BNNeck の後に Linear(bias なし、
      初期値は標準偏差 0.01 の正規。倍率 1)
    - backbone: ResNet-50(torchvision の ImageNet の重み)、最後の段の stride 1、non-local は SBS と同じ位置。VLA-ReID の公式は
      ResNeSt-50 を一から学習した(蜂のデータ)が、この exp はほかの方式と同じ ImageNet の ResNet-50 から始める(README)
    - 入力: 256 × 128(Base-bagtricks。VLA-ReID の 384 × 384 は蜂の正方形の切り出し向けの値)
形の記号: B = 切り出しの数、D = 特徴の次元(2048)、K = 学習の物体の数。
"""
import torch
import torch.nn.functional as F
from torch import nn

from mot.lib_common.reid.models.sbs import SBS

CROP_SIZE = (256, 128)


class AGW(nn.Module):
    """AGW(R50)の ReID のモデル。

    Args:
        num_classes: 分類の数(学習の物体の数。0 なら分類を持たない)。
        pretrained: ImageNet の重みから始める。
    """

    crop_size = CROP_SIZE

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        sbs = SBS(pretrained=pretrained, official_maxpool=True)  # stem・non-local・最後の stride 1 は SBS と同じ
        self.stem, self.layers, self.neck = sbs.stem, sbs.layers, sbs.neck  # neck の bias は学習しない(公式と同じ)
        self.dim = 2048
        self.weight = nn.Parameter(torch.empty(num_classes, self.dim)) if num_classes else None
        if self.weight is not None:
            nn.init.normal_(self.weight, std=0.01)

    def pool(self, x: torch.Tensor) -> torch.Tensor:
        """GeM(p = 3 固定。公式の GeneralizedMeanPooling(norm=3)、eps 1e-6)。

        Args:
            x: (B, C, H, W)。

        Returns:
            (B, C)。
        """
        return F.adaptive_avg_pool2d(x.clamp(min=1e-6).pow(3.0), 1).pow(1.0 / 3.0).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """特徴(BNNeck の前)を出す。

        Args:
            x: 切り出し (B, 3, 256, 128)(ImageNet の平均・標準偏差で正規化したもの)。

        Returns:
            (B, D)。
        """
        return self.pool(self.layers(self.stem(x)))

    def logits(self, feat: torch.Tensor) -> torch.Tensor:
        """分類の値(BNNeck の後に Linear。公式の EmbeddingHead の CLS_LAYER: Linear、SCALE 1)。

        Args:
            feat: forward の出力 (B, D)。

        Returns:
            (B, K)。
        """
        return F.linear(self.neck(feat), self.weight)
