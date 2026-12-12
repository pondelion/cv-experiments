"""VLA-ReID(README の L11)の、フレームの候補の集合に対する見た目の部品(公式 holmescao/VLA-ReID の srie/)。

    - FCAE(srie/models/fcae.py、mode attn_pool): フレームの全部の検出の特徴から、みんなに共通の見た目の向き B を 1 つ作る
      (学習する問い q で、検出の特徴の key・value に注意をかけて足し、長さ 1 にする)
    - CAS(srie/models/cas.py): 特徴から B の成分を、次元ごとに学習する割合 α = sigmoid(θ) だけ引き、長さ 1 に戻す。
      θ の初期値は α ≈ 0.999(公式の alpha_init 1.0 を 1 − 1e-3 で切ったもの)
    - 損失(srie/losses/): 行の交差エントロピー(物体ごとに、フレームの検出の中から正しい検出を選ぶ)+ 0.1 × 列の交差エントロピー
      + 0.5 × L_common(残りの特徴どうしの cos の平均(低いほどよい)+ 0.1 × (1 − 検出の B への射影の大きさの平均))
形の記号: N = フレームの検出の数、T = 物体の数、D = 特徴の次元。
"""
import torch
import torch.nn.functional as F
from torch import nn


class FCAE(nn.Module):
    """フレームに共通の見た目の向きを作る(公式の FCAE、attn_pool、温度 1)。

    Args:
        dim: 特徴の次元。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.queries = nn.Parameter(torch.randn(1, dim) * dim ** -0.5)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """共通の向き。

        Args:
            z: 検出の特徴 (N, D)(長さ 1)。

        Returns:
            (1, D) の長さ 1 の向き(検出がなければ 0)。
        """
        if z.shape[0] == 0:
            return torch.zeros(1, self.dim, device=z.device, dtype=z.dtype)
        attn = torch.softmax(self.queries @ self.key(z).t() / self.dim ** 0.5, dim=1)  # (1, N)
        return F.normalize(attn @ self.value(z), dim=1)


class CAS(nn.Module):
    """共通の向きの成分を引く(公式の CAS、learnable)。

    Args:
        dim: 特徴の次元。
        alpha_init: α の初期値(0〜1 に切る)。
    """

    def __init__(self, dim: int, alpha_init: float = 1.0):
        super().__init__()
        a = min(max(alpha_init, 1e-3), 1 - 1e-3)
        self.alpha_logit = nn.Parameter(torch.full((dim,), float(torch.log(torch.tensor(a / (1 - a))))))

    def forward(self, x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """残りの特徴。

        Args:
            x: 特徴 (M, D)。
            b: 共通の向き (1, D)。

        Returns:
            (M, D) の長さ 1 の残り。
        """
        if x.shape[0] == 0:
            return x
        if b.numel() == 0:
            return F.normalize(x, dim=1)
        return F.normalize(x - torch.sigmoid(self.alpha_logit) * ((x @ b.t()) @ b), dim=1)


def set_scores(fcae: FCAE, cas: CAS, g: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """物体と検出の残りの類似度(公式の srie_scores)。

    Args:
        fcae・cas: 部品。
        g: 物体の特徴 (T, D)(長さ 1)。
        z: 検出の特徴 (N, D)(長さ 1)。

    Returns:
        (類似度 (T, N), {"B": 共通の向き, "Zr": 検出の残り})。
    """
    b = fcae(z)
    zr = cas(z, b)
    return cas(g, b) @ zr.t(), {"B": b, "Zr": zr}


def listwise_loss(s: torch.Tensor, targets: torch.Tensor, temperature: float, col_weight: float) -> dict:
    """行・列の交差エントロピー(公式の listwise_loss)。

    Args:
        s: 類似度 (T, N)。
        targets: 物体ごとの正しい検出の番号 (T,)。
        temperature: 温度。
        col_weight: 列の損失の重み。

    Returns:
        {"l_row", "l_col", "total"}。
    """
    l_row = F.cross_entropy(s / temperature, targets) if s.shape[0] else s.sum() * 0
    if col_weight > 0 and s.shape[0]:
        sel = (s / temperature).t()[targets]  # (T, T) 行 = 正しい検出、列 = 物体
        l_col = F.cross_entropy(sel, torch.arange(s.shape[0], device=s.device))
    else:
        l_col = s.sum() * 0
    return {"l_row": l_row, "l_col": l_col, "total": l_row + col_weight * l_col}


def common_regularizer(z: torch.Tensor, zr: torch.Tensor, b: torch.Tensor, w_sep: float = 1.0, w_anchor: float = 0.1) -> dict:
    """L_common(公式の common_regularizer)。

    Args:
        z: 検出の特徴 (N, D)。
        zr: 検出の残り (N, D)。
        b: 共通の向き (1, D)。
        w_sep・w_anchor: 2 つの項の重み。

    Returns:
        {"total", "sep", "anchor"}。
    """
    if z.shape[0] == 0:
        zero = z.sum() * 0
        return {"total": zero, "sep": zero, "anchor": zero}
    m = zr.shape[0]
    if m < 2:
        sep = zr.sum() * 0
    else:
        xn = F.normalize(zr, dim=1)
        sim = xn @ xn.t()
        sep = (sim.sum() - torch.diagonal(sim).sum()) / (m * (m - 1))
    anchor = 1.0 - (z @ b.t()).abs().amax(dim=1).mean() if b.numel() else z.sum() * 0
    return {"total": w_sep * sep + w_anchor * anchor, "sep": sep.detach(), "anchor": anchor.detach()}
