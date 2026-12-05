"""正解の枠の切り出しを、先に JPEG で保存する(lib_common/reid/crops.py。画像を学習する方式(L0b・L1 など)のため)。

保存: runs/crops/{セット}_s{stride}/。大きさは SBS の入力の 384 × 128。--orig なら元の大きさのまま runs/crops/{セット}_s{stride}_orig/
(L1 の FastReID は、公式どおりに読み込みのときにデータ拡張と拡大・縮小をするため)。
使い方(このフォルダで): ../../.venv/bin/python make_crops.py --sets mot17_train dancetrack_train kitti_mots_train --stride 2
"""
import argparse
import time

import common
from mot.lib_common.reid.crops import save_crops


def main() -> None:
    """指定したセットの切り出しを保存する。"""
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--stride", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--orig", action="store_true", help="元の大きさのまま保存する")
    a = p.parse_args()
    for s in a.sets:
        t0 = time.time()
        out = common.RUNS_DIR / "crops" / (f"{s}_s{a.stride}" + ("_orig" if a.orig else ""))
        n = save_crops(s, a.stride, out, size=None if a.orig else (384, 128), workers=a.workers)
        print(f"{s}: 切り出し {n} 個、{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
