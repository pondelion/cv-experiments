"""exp00201: 見た目の特徴を学習する(mot/lib_common/reid/train.py の共通の学習のループ。方式は --method、方式の I/F は
mot/lib_common/reid/methods/base.py)。

--method の名前と README の記号: frozen_feature_triplet = L0a、samevideo_infonce = L0b、fastreid_sbs = L1、qdtrack = L2、
walker = L3、clip_reid = L5、cluster_contrast = L6、path_consistency = L8、echo_bid = L10、vla_reid = L11
(全部は mot/lib_common/reid/methods/__init__.py)。
方式ごとの値は --args key=value(値は JSON として読む。例 --args margin=0.3 mining='"semihard"')。
使い方(このフォルダで):
    ../../.venv/bin/python -u train.py --method frozen_feature_triplet --name l0a_dinov3_vitb_mlp_triplet
    ../../.venv/bin/python -u train.py --method samevideo_infonce --name l0b_sbs_r50_samevideo_infonce
    ../../.venv/bin/python -u train.py --method fastreid_sbs --name l1_fastreid_sbs_r50
    ../../.venv/bin/python -u train.py --method path_consistency --name l8_path_consistency
    (samevideo_infonce は先に make_crops.py で切り出しを保存する。fastreid_sbs は make_crops.py --orig の元の大きさの切り出し)
    L8 の追跡は run_tracker.py --tracker path_consistency --pc-model {名前}
"""
import argparse
import dataclasses
import json

import common
from mot.lib_common.reid.train import ReIDTrainConfig, evaluate_best, train_reid


def main() -> None:
    """引数で ReIDTrainConfig の項目を上書きして学習する(名前の - は _ に読み替える)。"""
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--args", nargs="*", default=[], help="方式の Args の上書き key=value(値は JSON)")
    p.add_argument("--eval-only", action="store_true", help="学習せず、保存した最良の重みで val・test を測り直す")
    for f in dataclasses.fields(ReIDTrainConfig):
        if f.name in ("name", "out_dir", "results_dir", "args"):
            continue
        if isinstance(f.default, bool):
            p.add_argument("--" + f.name.replace("_", "-"), action="store_true")
        else:
            p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    a = p.parse_args()
    over = {k: v for k, v in vars(a).items() if v is not None and v is not False and k not in ("name", "args", "eval_only")}
    method_args = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.args)}
    cfg = ReIDTrainConfig(name=a.name, out_dir=str(common.RUNS_DIR), results_dir=str(common.RESULTS_DIR), args=method_args, **over)
    res = evaluate_best(cfg) if a.eval_only else train_reid(cfg)
    print(res["val_select"], res["test_select"], flush=True)


if __name__ == "__main__":
    main()
