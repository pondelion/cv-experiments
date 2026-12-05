"""物体(ID)ごとに決まった数の切り出しを並べる sampler。公式ごとに並べ方が違うので 2 つある(どちらも公式と同じ番号の列に
なることを突き合わせて確かめた)。

IdentityBatchSampler(FastReID の NaiveIdentitySampler。L1 で使う。fastreid/data/samplers/triplet_sampler.py):
    1. まだ使える物体の中から、batch あたりの物体の数(batch の大きさ ÷ 1 物体の切り出しの数)を重複なしで選ぶ
    2. 選んだ物体ごとに、その物体の切り出しの並び(初めて選ばれたときに並べ替える。数が足りなければ重複ありで選び足す)の先頭から
       決まった数を取り出す。残りが決まった数より少なくなった物体は、このまわりでは使わない
    3. batch の大きさになったら出す。使える物体が足りなくなったら、全部の物体を戻して 1 から繰り返す(終わりのない並び)
    乱数は numpy の RandomState(seed)(公式の np.random.seed(seed) と同じ列)。

EpochIdentitySampler(TransReID・CLIP-ReID の RandomIdentitySampler。L5 で使う。CLIP-ReID の datasets/sampler.py):
    1. エポックの始めに、物体ごとに切り出しの並びを並べ替え(数が足りなければ重複ありで選び足す)、num_instances 個ずつの塊に分ける
       (余りは使わない)
    2. まだ塊が残っている物体から batch あたりの物体の数を重複なしで選び、それぞれの塊を 1 つずつ並べる。塊がなくなった物体は外す
    3. 物体が足りなくなったらエポックの終わり。切り出しの番号を 1 つずつ出す(DataLoader が batch の大きさずつまとめる)
    乱数は Python の random と numpy(公式は両方のグローバルの乱数。ここでは種を決めた専用のもの)。物体の順は最初に出てきた順
"""
import random
from collections.abc import Iterator

import numpy as np


class IdentityBatchSampler:
    """物体ごとに num_instances 個ずつの切り出しの番号の batch を、終わりなく出す。

    Args:
        labels: 切り出しごとの物体の番号 (N,)。
        batch_size: batch の切り出しの数。
        num_instances: 1 物体あたりの切り出しの数。
        seed: 乱数の種。
    """

    def __init__(self, labels: np.ndarray, batch_size: int, num_instances: int, seed: int):
        self.batch_size, self.num_instances = batch_size, num_instances
        self.pids_per_batch = batch_size // num_instances
        self.index: dict[int, list[int]] = {}
        for i, p in enumerate(labels.tolist()):
            self.index.setdefault(p, []).append(i)
        self.pids = sorted(self.index)
        self.seed = seed

    def __iter__(self) -> Iterator[list[int]]:
        """batch(切り出しの番号の並び)を終わりなく出す。"""
        rs = np.random.RandomState(self.seed)
        while True:
            avl = list(self.pids)
            pools: dict[int, list[int]] = {}
            batch: list[int] = []
            while len(avl) >= self.pids_per_batch:
                for p in rs.choice(avl, self.pids_per_batch, replace=False).tolist():
                    if p not in pools:
                        idxs = list(self.index[p])
                        if len(idxs) < self.num_instances:
                            idxs = rs.choice(idxs, size=self.num_instances, replace=True).tolist()
                        rs.shuffle(idxs)
                        pools[p] = idxs
                    pool = pools[p]
                    batch.extend(pool.pop(0) for _ in range(self.num_instances))
                    if len(pool) < self.num_instances:
                        avl.remove(p)
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []


class EpochIdentitySampler:
    """1 エポック分、物体ごとに num_instances 個ずつ並べた切り出しの番号を出す(DataLoader の sampler に渡す)。

    Args:
        labels: 切り出しごとの物体の番号 (N,)。
        batch_size: batch の切り出しの数。
        num_instances: 1 物体あたりの切り出しの数。
        seed: 乱数の種。
    """

    def __init__(self, labels: np.ndarray, batch_size: int, num_instances: int, seed: int):
        self.num_instances = num_instances
        self.pids_per_batch = batch_size // num_instances
        self.index: dict[int, list[int]] = {}
        for i, p in enumerate(labels.tolist()):
            self.index.setdefault(p, []).append(i)
        self.pids = list(self.index)  # 最初に出てきた順(公式の dict の keys の順)
        self.py_rng, self.np_rng = random.Random(seed), np.random.RandomState(seed)
        # 公式の 1 エポックの長さの見積もり(len)
        self.length = sum(max(len(v), num_instances) - max(len(v), num_instances) % num_instances for v in self.index.values())

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator[int]:
        """1 エポック分の切り出しの番号を出す。"""
        chunks: dict[int, list[list[int]]] = {}
        for p in self.pids:
            idxs = list(self.index[p])
            if len(idxs) < self.num_instances:
                idxs = self.np_rng.choice(idxs, size=self.num_instances, replace=True)
            self.py_rng.shuffle(idxs)
            chunks[p] = [list(idxs[k:k + self.num_instances]) for k in range(0, len(idxs) - self.num_instances + 1, self.num_instances)]
        avl = list(self.pids)
        out: list[int] = []
        while len(avl) >= self.pids_per_batch:
            for p in self.py_rng.sample(avl, self.pids_per_batch):
                out.extend(int(i) for i in chunks[p].pop(0))
                if not chunks[p]:
                    avl.remove(p)
        return iter(out)
