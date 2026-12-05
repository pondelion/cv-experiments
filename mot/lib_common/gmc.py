"""カメラの動きの補正(CMC / GMC): 前のフレームから今のフレームへの、画像全体の動き(相似変換に近いアフィン変換 2 × 3)を求める。

BoT-SORT の公式(NirAharon/BoT-SORT の tracker/gmc.py の GMC、method="sparseOptFlow"・downscale=2)と同じ計算を自作したもの
(公式の GMC と同じフレームで変換が一致することを確かめた)。Deep OC-SORT(U2)の公式の既定の CMC(method="file")は、この計算の
結果を保存したファイル(BoT-SORT の GMC_files。MOT17・DanceTrack だけ)を読む。ここでは 3 つのデータで同じに使うため、画像から計算する。
    1. 灰色にして縦横 1/2 に縮小し、角の点を最大 1,000 個見つける(goodFeaturesToTrack、quality 0.01・最小の距離 1・block 3)
    2. 前のフレームの角の点を、今のフレームへ光の流れ(calcOpticalFlowPyrLK)で追い、追えた点の組から RANSAC で相似変換を推定する
       (estimateAffinePartial2D)。平行移動は縮小した分を 2 倍に戻す。点が 4 個以下なら単位の変換
    3. 最初のフレームは単位の変換
結果は動画ごとに保存して使い回す(重い計算なので 1 回だけ)。
"""
from pathlib import Path

import cv2
import numpy as np


def sparse_flow_affines(image_paths: list, downscale: int = 2, max_corners: int = 1000) -> np.ndarray:
    """フレームごとの、前のフレームからのアフィン変換。

    Args:
        image_paths: フレームの画像のパスの並び(時間の順)。
        downscale: 縮小の倍率。
        max_corners: 角の点の最大の数。

    Returns:
        (T, 2, 3) の float64。
    """
    params = dict(maxCorners=max_corners, qualityLevel=0.01, minDistance=1, blockSize=3, useHarrisDetector=False, k=0.04)
    out, prev, prev_kp = [], None, None
    for p in image_paths:
        raw = cv2.imread(str(p))
        h, w = raw.shape[:2]
        frame = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        if downscale > 1:
            frame = cv2.resize(frame, (w // downscale, h // downscale))
        kp = cv2.goodFeaturesToTrack(frame, mask=None, **params)
        H = np.eye(2, 3)
        if prev is not None:
            matched, status, _ = cv2.calcOpticalFlowPyrLK(prev, frame, prev_kp, None)
            good = status.reshape(-1).astype(bool)
            pp, cp = prev_kp[good], matched[good]
            if pp.shape[0] > 4:
                H, _ = cv2.estimateAffinePartial2D(pp, cp, cv2.RANSAC)
                if downscale > 1:
                    H[0, 2] *= downscale
                    H[1, 2] *= downscale
        out.append(H)
        prev, prev_kp = frame.copy(), kp
    return np.stack(out)


def cached_affines(image_paths: list, cache: Path) -> np.ndarray:
    """保存してあれば読み、なければ計算して保存する。

    Args:
        image_paths: フレームの画像のパスの並び。
        cache: 保存先(.npy)。

    Returns:
        (T, 2, 3)。
    """
    if cache.exists():
        a = np.load(cache)
        if len(a) == len(image_paths):
            return a
    a = sparse_flow_affines(image_paths)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, a)
    return a
