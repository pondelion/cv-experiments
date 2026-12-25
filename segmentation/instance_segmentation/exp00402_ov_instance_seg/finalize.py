"""学習は終わったが、最後の評価(val で選んだ重みでの lvis_val・lvis_test)の途中で落ちた run の、最後の評価だけをやり直す。

学習の記録(runs/{名前}/train_log.jsonl)から途中の評価の記録と最良のエポックを読み、best.pt で lib_common/train.py の
evaluate_final を行い、学習の最後と同じ形の results/{名前}.json を書く(学習の最後の処理と同じ。学習はし直さない)。

使い方(このフォルダで):
    ../../../.venv/bin/python -u finalize.py --name ov_p2_fcclip_cnxtl_lvis10k_ep40
"""
import argparse
import json
import os
from dataclasses import asdict

import torch

import common
from lib_common import REPO_ROOT
from lib_common.datasets import load_set
from segmentation.instance_segmentation.lib_common.evaluate import save_metrics
from segmentation.instance_segmentation.lib_common.train import TrainConfig, build_model, class_image_counts, evaluate_final


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    a = p.parse_args()
    run = common.RUNS_DIR / a.name
    cfg = TrainConfig(**json.loads((run / "config.json").read_text()))
    records = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]
    history = [r["eval"] for r in records if "eval" in r]
    # 最良のエポック: 学習のときと同じ決め方(途中の評価の mask AP が、それまでの最大以上になった最後のエポック)
    best_epoch = None
    for i, h in enumerate(history):
        if h["segm"]["AP"] >= max(x["segm"]["AP"] for x in history[:i + 1]):
            best_epoch = h["epoch"]
    img_per_s = [r["img_per_s"] for r in records if "img_per_s" in r][-1]  # 学習の最後の記録の、始めからの平均の速さ
    model = build_model(cfg, len(load_set(cfg.eval_sets[0])["categories"]))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cuda"))
    config = {k: os.path.relpath(v, REPO_ROOT) if isinstance(v, str) and v.startswith(str(REPO_ROOT)) else v
              for k, v in asdict(cfg).items()}
    result = {"name": cfg.name, "config": config, "history": history, "best_epoch": best_epoch,
              "train_img_per_s": img_per_s, "eval": evaluate_final(model, cfg),
              "train_class_images": class_image_counts(cfg.train_json)}
    save_metrics(common.RESULTS_DIR / f"{cfg.name}.json", result)


if __name__ == "__main__":
    main()
