"""学習の切り出しの組の候補(追跡で見分ける必要がある組): 正例 = 同じ物体の一定のフレームの範囲の切り出し、負例 = 同じフレームの
別の物体の切り出し(mot/exp00201 の L0a の調査で、違う動画の負例・遠すぎる正例では学習が進まなかった)。

形の記号: N = 切り出しの数。
"""
import numpy as np


class PairIndex:
    """複数のセットの切り出しの一覧から、物体の番号とフレームごとの切り出しを作り、組の候補を返す。

    物体は (セット, 動画, クラス, ID) で区別する。

    Args:
        indexes: セットごとの {"seq", "frame", "id", "cls": (N_k,)} の並び(並べた順に番号を付ける)。
        gap_range: 正例のフレームの差の (下限, 上限)(評価の gap 15〜60)。
    """

    def __init__(self, indexes: list[dict], gap_range: tuple[int, int] = (15, 60)):
        keys = [f"{j}|{s}|{c}|{i}" for j, d in enumerate(indexes) for s, c, i in zip(d["seq"], d["cls"], d["id"])]
        _, self.obj = np.unique(keys, return_inverse=True)  # (N,) 物体の番号
        self.frame = np.concatenate([d["frame"] for d in indexes])  # (N,)
        self.fkey = [(j, s, int(f)) for j, d in enumerate(indexes) for s, f in zip(d["seq"], d["frame"])]
        self.gap_range = gap_range
        members, self.by_frame = {}, {}
        for n, o in enumerate(self.obj):
            members.setdefault(o, []).append(n)
            self.by_frame.setdefault(self.fkey[n], []).append(n)
        self.members = {o: np.array(m) for o, m in members.items()}

    def __len__(self) -> int:
        return len(self.obj)

    def positives(self, n: int) -> np.ndarray:
        """同じ物体の、gap_range のフレームの差の切り出し(正例の候補)。

        Args:
            n: 問いの切り出しの番号。

        Returns:
            候補の番号。
        """
        m = self.members[self.obj[n]]
        df = np.abs(self.frame[m] - self.frame[n])
        return m[(df >= self.gap_range[0]) & (df <= self.gap_range[1])]

    def negatives(self, n: int) -> list[int]:
        """同じフレームに写っている別の物体の切り出し(負例の候補)。

        Args:
            n: 問いの切り出しの番号。

        Returns:
            候補の番号。
        """
        return [m for m in self.by_frame[self.fkey[n]] if self.obj[m] != self.obj[n]]

    def anchors(self) -> np.ndarray:
        """正例と負例の両方の候補がある切り出し(問いにできるもの)。

        Returns:
            番号の並び。
        """
        return np.array([n for n in range(len(self)) if len(self.positives(n)) and self.negatives(n)])

    def anchor_frames(self) -> list[np.ndarray]:
        """正例の候補がある切り出しが 2 つ以上写っているフレームごとの、その切り出しの番号(フレームの単位の組を作るため)。

        Returns:
            フレームごとの番号の並び。
        """
        out = []
        for ns in self.by_frame.values():
            ok = [n for n in ns if len(self.positives(n))]
            if len(ok) >= 2:
                out.append(np.array(ok))
        return out


class FrameBatchSampler:
    """フレームの単位の組を出す DataLoader の batch_sampler(L0b の InfoNCE)。

    1 エポック = 使えるフレームを全部 1 回ずつ(並べ替えて frames 枚ずつまとめる)。フレームごとに、写っている物体(最大
    per_frame 個)を問いにし、それぞれの正例の候補から 1 つを選ぶ。出す要素は (切り出しの番号, batch の中のフレームの番号,
    正例か)(crops.CropDataset がそのまま返す。損失の側でフレームと問い・正例を分ける)。並びは、フレームごとに問い…、正例…の順。

    Args:
        pairs: PairIndex。
        frames: 1 step のフレームの数。
        per_frame: 1 枚のフレームの問いの数の上限。
        rng: 乱数。
    """

    def __init__(self, pairs: PairIndex, frames: int, per_frame: int, rng: np.random.Generator):
        self.pairs, self.frames, self.per_frame, self.rng = pairs, frames, per_frame, rng
        self.groups = pairs.anchor_frames()

    def __len__(self) -> int:
        return len(self.groups) // self.frames

    def __iter__(self):
        order = self.rng.permutation(len(self.groups))
        for i in range(len(self)):
            batch = []
            for j, g in enumerate(order[i * self.frames:(i + 1) * self.frames]):
                anc = self.rng.permutation(self.groups[g])[: self.per_frame]
                batch += [(int(n), j, 0) for n in anc] + [(int(self.rng.choice(self.pairs.positives(n))), j, 1) for n in anc]
            yield batch
