"""固定した特徴の上に足す head(mot/exp00201 の L0a)。

形の記号: B = 切り出しの数、C = 入力の特徴の次元。
"""
import torch
from torch import nn


class ResidualMLPHead(nn.Module):
    """入力の特徴 + 2 層の MLP の出力(残差の形)。

    MLP の最後の層を 0 で初期化するので、学習の前は入力の特徴そのもの。乱数の MLP を通すだけで固定した特徴の並びが崩れる
    (exp00201 の調査で、F2 の val の mAP が 47.5 → 44.7)のを避け、学習で入力からの差だけを足す。

    Args:
        dim: 入力と埋め込みの次元(C)。
        hidden: 中間の次元。
    """

    def __init__(self, dim: int = 768, hidden: int = 768):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """埋め込みを出す。

        Args:
            x: 特徴 (B, C)。

        Returns:
            埋め込み (B, C)(正規化していない)。
        """
        return x + self.mlp(x)
