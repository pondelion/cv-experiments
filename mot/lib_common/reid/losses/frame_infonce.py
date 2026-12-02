"""フレームの単位の InfoNCE(mot/exp00201 の L0b)。

batch は pair_sampling.FrameBatchSampler の並び(フレームごとに問い…、正例…)。フレームごとに、問い i と、そのフレームの全部の
正例 j の cos の類似度 / 温度を並べ、j = i を当てる交差エントロピー。ほかの問いの正例(同じ動画の時間の近い別の物体)が負例になる。
形の記号: B = 切り出しの数、n = 1 枚のフレームの問いの数、D = 埋め込みの次元。
"""
import torch
import torch.nn.functional as F


def frame_infonce(e: torch.Tensor, frame: torch.Tensor, is_pos: torch.Tensor, temperature: float) -> torch.Tensor:
    """フレームごとの InfoNCE をフレームで平均する。

    Args:
        e: 埋め込み (B, D)(正規化していない)。
        frame: 切り出しごとの batch の中のフレームの番号 (B,)。
        is_pos: 切り出しごとに正例なら 1、問いなら 0 (B,)。
        temperature: 温度。

    Returns:
        損失(スカラー)。
    """
    e = F.normalize(e, dim=1)
    losses = []
    for f in frame.unique():
        anc, pos = e[(frame == f) & (is_pos == 0)], e[(frame == f) & (is_pos == 1)]  # (n, D) 同じ順
        losses.append(F.cross_entropy(anc @ pos.T / temperature, torch.arange(len(anc), device=e.device)))
    return torch.stack(losses).mean()
