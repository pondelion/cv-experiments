"""triplet の損失: max(0, d(問い, 正例) - d(問い, 負例) + マージン)。d は L2 で正規化した埋め込みの距離(mot/exp00201 の L0a)。

組の選び方は 3 通り: random(候補からランダム)/ hard(一番遠い正例と一番近い負例。batch-hard と同じ考え)/
semihard(FaceNet: 正例はランダム、負例は正例より遠いものの中で一番近いもの。なければ一番近いもの)。
形の記号: B = 問いの数、kp・kn = 正例・負例の候補の数の最大、D = 埋め込みの次元。
"""
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F


def _pad(cands: list, fill: int = -1) -> np.ndarray:
    """長さの違う候補の並びを、足りない所を fill で埋めた表にする。

    Args:
        cands: 問いごとの候補の番号の並び。
        fill: 埋める値。

    Returns:
        (B, k) の表。
    """
    k = max(map(len, cands))
    return np.array([np.pad(np.asarray(c), (0, k - len(c)), constant_values=fill) for c in cands])


def triplet_loss(embed: Callable[[np.ndarray], torch.Tensor], idx: np.ndarray, pos_cands: list, neg_cands: list,
                 mining: str, margin: float, rng: np.random.Generator) -> torch.Tensor:
    """triplet の損失。

    Args:
        embed: 切り出しの番号の並び → 埋め込み (len, D)(正規化していない)。
        idx: 問いの番号 (B,)。
        pos_cands: 問いごとの正例の候補。
        neg_cands: 問いごとの負例の候補。
        mining: "random" / "hard" / "semihard"。
        margin: マージン。
        rng: 乱数。

    Returns:
        損失(スカラー)。
    """
    def emb(ids: np.ndarray) -> torch.Tensor:
        """正規化した埋め込み。

        Args:
            ids: 切り出しの番号の並び。

        Returns:
            埋め込み (len, D)。
        """
        return F.normalize(embed(ids), dim=1)

    ea = emb(idx)  # (B, D)
    if mining == "random":
        d_ap = (ea - emb(np.array([rng.choice(c) for c in pos_cands]))).norm(dim=1)
        d_an = (ea - emb(np.array([rng.choice(c) for c in neg_cands]))).norm(dim=1)
        return F.relu(d_ap - d_an + margin).mean()
    N = _pad(neg_cands)  # (B, kn)
    en = emb(np.maximum(N, 0).ravel()).view(len(idx), N.shape[1], -1)  # (B * kn, D) -> (B, kn, D)
    dn = (ea[:, None] - en).norm(dim=2).masked_fill(torch.from_numpy(N < 0).to(ea.device), 9)  # (B, kn) 候補でない所は遠く
    if mining == "hard":
        P = _pad(pos_cands)  # (B, kp)
        ep = emb(np.maximum(P, 0).ravel()).view(len(idx), P.shape[1], -1)  # (B * kp, D) -> (B, kp, D)
        dp = (ea[:, None] - ep).norm(dim=2).masked_fill(torch.from_numpy(P < 0).to(ea.device), -1)  # (B, kp)
        d_ap, d_an = dp.max(1).values, dn.min(1).values
    else:  # semihard
        d_ap = (ea - emb(np.array([rng.choice(c) for c in pos_cands]))).norm(dim=1)  # (B,)
        farther = dn.masked_fill(dn <= d_ap[:, None].detach(), 9).min(1).values
        d_an = torch.where(farther < 9, farther, dn.min(1).values)
    return F.relu(d_ap - d_an + margin).mean()
