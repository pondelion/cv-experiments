"""k-reciprocal の Jaccard の距離(Zhong ら CVPR 2017 の re-ranking。Cluster Contrast(L6)の擬似ラベルの集団分けに使う)。

公式(alibaba/cluster-contrast-reid の clustercontrast/utils/faiss_rerank.py の compute_jaccard_distance)と同じ計算を、
N × N の密な行列を作らずに行う(公式は密な行列を 3 つ作るので、学習の切り出し 17.7 万個では 1 つ 124 GB になり載らない)。
計算の順と型(float32)は公式と同じにし、公式の関数と同じ入力で値を突き合わせて確かめた。
    1. 各切り出しの近い順の k1 個(L2 の距離。自分を含む。公式は faiss、ここは torch で全部の組を測る)
    2. k-reciprocal の近傍(互いに k1 近傍)を、半分の k(round(k1 / 2))の近傍で、2/3 以上重なるものを足して広げる
    3. 広げた近傍への重み V = softmax(-(2 - 2 cos))(その行の近傍の中で)
    4. 近い順の k2 個の行の V の平均(query expansion)
    5. Jaccard の距離 = 1 - Σ min(V_i, V_j) / (2 - Σ min(V_i, V_j))(負は 0)。V が重ならない組は 1
返すのは、距離が max_dist 以下(既定は 1 未満)の組だけを持つ疎な行列(CSR)。DBSCAN は近傍の半径(eps)以下の組しか使わないので、
max_dist = eps にしても集団分けの結果は同じで、メモリが小さい。
形の記号: N = 切り出しの数、D = 特徴の次元。
"""
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


def knn_rank(feats: torch.Tensor, k: int, chunk: int = 4096) -> np.ndarray:
    """各行の L2 の距離の近い順の k 個の番号(自分を含む。公式の faiss の search と同じ)。

    Args:
        feats: 特徴 (N, D)(GPU に置くと速い)。
        k: 近傍の数。
        chunk: 一度に測る行の数。

    Returns:
        (N, k) の int64。
    """
    sq = feats.pow(2).sum(1)
    out = []
    for s in range(0, feats.shape[0], chunk):
        q = feats[s:s + chunk]
        d = sq[s:s + chunk, None] + sq[None, :] - 2 * q @ feats.t()  # (chunk, N) の L2 の距離の 2 乗
        out.append(d.topk(k, dim=1, largest=False).indices.cpu())
    return torch.cat(out).numpy()


def _k_reciprocal(rank: np.ndarray, i: int, k: int) -> np.ndarray:
    """i の k-reciprocal の近傍(公式の k_reciprocal_neigh)。"""
    fwd = rank[i, :k + 1]
    bwd = rank[fwd, :k + 1]
    return fwd[np.where(bwd == i)[0]]


def jaccard_distance(feats: torch.Tensor, k1: int = 30, k2: int = 6, max_dist: float | None = None,
                     verbose: bool = True) -> sp.csr_matrix:
    """k-reciprocal の Jaccard の距離(距離が max_dist 以下の組だけを持つ疎な行列。None なら 1 未満の全部)。

    Args:
        feats: L2 で正規化した特徴 (N, D)(float32)。
        k1: 近傍の数。
        k2: query expansion の近傍の数。
        max_dist: 持つ距離の上限(含む)。
        verbose: 時間を出す。

    Returns:
        (N, N) の CSR(float32)。
    """
    t0 = time.time()
    n = feats.shape[0]
    rank = knn_rank(feats, k1)
    nn_k1 = [_k_reciprocal(rank, i, k1) for i in range(n)]
    nn_half = [_k_reciprocal(rank, i, int(np.around(k1 / 2))) for i in range(n)]
    fcpu = feats.float().cpu()
    v_idx, v_val = [], []  # V の行ごとの (列の番号, 値)
    for i in range(n):
        kr = nn_k1[i]
        ex = kr
        for c in kr:
            ck = nn_half[c]
            if len(np.intersect1d(ck, kr)) > 2 / 3 * len(ck):
                ex = np.append(ex, ck)
        ex = np.unique(ex)
        dist = 2 - 2 * torch.mm(fcpu[i].unsqueeze(0).contiguous(), fcpu[ex].t())
        v_idx.append(ex)
        v_val.append(F.softmax(-dist, dim=1).view(-1).numpy())
    del nn_k1, nn_half
    V = sp.csr_matrix((np.concatenate(v_val), np.concatenate(v_idx), np.cumsum([0] + [len(x) for x in v_idx])), shape=(n, n),
                      dtype=np.float32)
    if k2 != 1:  # query expansion: 近い順の k2 個の行の平均(公式と同じく float32 で行の順に足して割る)
        rows = []
        for i in range(n):
            acc = np.zeros(n, dtype=np.float32)
            for r in rank[i, :k2]:
                s, e = V.indptr[r], V.indptr[r + 1]
                acc[V.indices[s:e]] += V.data[s:e]
            rows.append(sp.csr_matrix(acc / np.float32(k2)))
        V = sp.vstack(rows).tocsr()
    Vc = V.tocsc()
    tmp = np.zeros(n, dtype=np.float32)
    j_rows, j_cols, j_vals = [], [], []
    for i in range(n):
        s, e = V.indptr[i], V.indptr[i + 1]
        cols, vals = V.indices[s:e], V.data[s:e]
        order = np.argsort(cols)  # 公式は列の番号の小さい順に足す
        touched = []
        for k, vk in zip(cols[order], vals[order]):
            cs, ce = Vc.indptr[k], Vc.indptr[k + 1]
            js, vj = Vc.indices[cs:ce], Vc.data[cs:ce]
            o = np.argsort(js)
            js, vj = js[o], vj[o]
            tmp[js] = tmp[js] + np.minimum(vk, vj)
            touched.append(js)
        if touched:
            js = np.unique(np.concatenate(touched))
            tm = tmp[js]
            d = 1 - tm / (2 - tm)
            d[d < 0] = 0.0
            keep = d < 1 if max_dist is None else d <= max_dist
            j_rows.append(np.full(int(keep.sum()), i))
            j_cols.append(js[keep])
            j_vals.append(d[keep].astype(np.float32))
            tmp[js] = 0
    J = sp.csr_matrix((np.concatenate(j_vals), (np.concatenate(j_rows), np.concatenate(j_cols))), shape=(n, n), dtype=np.float32)
    if verbose:
        print(f"Jaccard の距離: {n} 個、{J.nnz} 組、{time.time() - t0:.0f} 秒", flush=True)
    return J
