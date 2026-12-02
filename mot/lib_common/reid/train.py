"""ReID の特徴の学習の共通のループ(mot/exp00201 の「特徴の学習のしかた(L)」)。

方式は methods/ の ReIDMethod(I/F は methods/base.py)で、ReIDTrainConfig.method の名前で選ぶ。方式ごとの値は args(dict)で
方式の Args を上書きする。ここで共通に行うこと:
    - 最適化(方式の既定。設定で上書きできる)と学習率の変化(step ごと。warmup で 0.1 倍 → 1 倍、その後 cosine で 0)
    - エポックごとに学習し、val の役のセットを評価して(evaluate.py の「評価の決まり」)、選択の値が最良の重みを保存する
    - early stop: patience エポックのあいだ最良を更新しなければ止める
    - 最後に最良の重みで val と test の役のセットを評価する(evaluate_best)。記録にはどれも時刻を付ける
保存: {out_dir}/train/{名前}/(config.json・best.pt・train_log.jsonl)、{results_dir}/reid_{名前}.json。
"""
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.methods import METHODS, ReIDMethod


@dataclass
class ReIDTrainConfig:
    """ReID の特徴の学習の共通の設定(0・空・負の値は方式の既定を使う)。"""
    name: str
    out_dir: str  # exp の runs/(cache/・crops/ もここ)
    results_dir: str  # exp の results/
    method: str = "frozen_feature_triplet"  # methods.METHODS の名前
    args: dict = field(default_factory=dict)  # 方式の Args の上書き
    train_stride: int = 2  # 学習の切り出しのフレームの間隔
    epochs: int = 0
    patience: int = 5  # early stop: val の値が最良を更新しなくてよいエポックの数
    test_every: int = 1  # 学習の途中で test の役のセットを測る間隔(エポック。推移の記録用。最良の重みの選択には使わない)
    optimizer: str = ""  # "adam" / "adamw"
    lr: float = 0.0
    weight_decay: float = -1.0
    warmup: int = -1  # step の数
    max_vram_gb: float = 14.0
    device: str = "cuda"
    seed: int = 0


def log_write(f, rec: dict) -> None:
    """記録を 1 つ書く(時刻を付け、画面にも出す)。

    Args:
        f: 記録のファイル。
        rec: 記録。
    """
    rec["time"] = datetime.now().isoformat(timespec="seconds")
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def evaluate_sets(m: ReIDMethod, names: list[str]) -> dict:
    """方式を eval にして評価する(前後で GPU のメモリを空ける)。

    Args:
        m: 方式。
        names: セットの名前の並び。

    Returns:
        evaluate.evaluate の返り値。
    """
    torch.cuda.empty_cache()
    m.eval()
    with torch.no_grad():
        res = ev.evaluate(m.embed(names))
    torch.cuda.empty_cache()
    return res


def train_one_epoch(m: ReIDMethod, opt: torch.optim.Optimizer, sched, epoch: int, log, t0: float) -> float:
    """1 エポック分学習する。

    Args:
        m: 方式。
        opt: 最適化。
        sched: 学習率の変化(step ごとに進める)。
        epoch: 今のエポック(1 始まり)。
        log: 記録のファイル。
        t0: 学習を始めた時刻。

    Returns:
        このエポックの損失の平均。
    """
    m.train()
    losses = []
    for i, batch in enumerate(m.train_loader(), 1):
        loss, extra = m.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if i % 200 == 0:
            log_write(log, {"epoch": epoch, "iter": i, "loss": round(float(np.mean(losses[-200:])), 4),
                            "lr": sched.get_last_lr()[0], **extra, "elapsed_s": round(time.time() - t0, 1)})
    return float(np.mean(losses))


def train_reid(cfg: ReIDTrainConfig) -> dict:
    """学習し、val で最良の重みを選んで、その重みで評価した結果を保存する。

    Args:
        cfg: 設定。

    Returns:
        結果({results_dir}/reid_{名前}.json と同じもの)。
    """
    torch.cuda.set_per_process_memory_fraction(cfg.max_vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(cfg.seed)
    m = METHODS[cfg.method](cfg, ev.VAL_SETS + ev.TEST_SETS, np.random.default_rng(cfg.seed)).to(cfg.device)
    d = m.defaults
    epochs, warmup = cfg.epochs or d.epochs, cfg.warmup if cfg.warmup >= 0 else d.warmup
    total = epochs * len(m.train_loader())
    opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg.optimizer or d.optimizer](
        m.param_groups(), lr=cfg.lr or d.lr, weight_decay=cfg.weight_decay if cfg.weight_decay >= 0 else d.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (0.1 + 0.9 * s / warmup) if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    out = Path(cfg.out_dir) / "train" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg) | {"method_args": asdict(m.args), "defaults": asdict(d)},
                                                indent=1, ensure_ascii=False))
    log = open(out / "train_log.jsonl", "w")

    def eval_record(epoch: int) -> dict:
        """val を測り、test_every のエポックには test も測って、記録の値にする。

        Args:
            epoch: 今のエポック(0 は学習の前)。

        Returns:
            {"val_select", "val_r1_mAP_mINP_gap15", ["test_select", "test_r1_mAP_mINP_gap15"]}。
        """
        test = epoch % cfg.test_every == 0 or epoch == epochs
        res = evaluate_sets(m, ev.VAL_SETS + (ev.TEST_SETS if test else []))
        rec = {"val_select": round(ev.select_value(res, "val"), 2), "val_r1_mAP_mINP_gap15": ev.summary(res, "val")}
        if test:
            rec |= {"test_select": round(ev.select_value(res, "test"), 2), "test_r1_mAP_mINP_gap15": ev.summary(res, "test")}
        return rec

    log_write(log, {"epoch": 0, **eval_record(0)})  # 学習の前
    best, best_epoch, t0 = -float("inf"), 0, time.time()
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(m, opt, sched, epoch, log, t0)
        rec = eval_record(epoch)
        v = rec["val_select"]
        log_write(log, {"epoch": epoch, "loss": round(loss, 4), **rec, "elapsed_s": round(time.time() - t0, 1)})
        if v > best:
            best, best_epoch = v, epoch
            torch.save({"model": m.state_dict(), "epoch": epoch}, out / "best.pt")
        elif epoch - best_epoch >= cfg.patience:
            log_write(log, {"early_stop": epoch})
            break

    result = evaluate_best(cfg, m)
    log_write(log, {"done": True, "best_epoch": best_epoch, "val_select": round(best, 2)})
    return result


def evaluate_best(cfg: ReIDTrainConfig, m: ReIDMethod | None = None) -> dict:
    """最良の重み(best.pt)で val と test の役のセットを評価し、{results_dir}/reid_{名前}.json に保存する。

    Args:
        cfg: 設定(学習のときと同じもの)。
        m: 学習に使った方式(None なら作り直す。保存した重みだけを測り直すとき)。

    Returns:
        結果。
    """
    if m is None:
        torch.cuda.set_per_process_memory_fraction(cfg.max_vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        m = METHODS[cfg.method](cfg, ev.VAL_SETS + ev.TEST_SETS, np.random.default_rng(cfg.seed)).to(cfg.device)
    ck = torch.load(Path(cfg.out_dir) / "train" / cfg.name / "best.pt")
    m.load_state_dict(ck["model"])
    res = evaluate_sets(m, ev.VAL_SETS + ev.TEST_SETS)
    result = {"feature": cfg.name, "method": cfg.method, "stride": ev.EVAL_STRIDE, "gaps": list(ev.GAPS), "best_epoch": ck["epoch"],
              "val_select": round(ev.select_value(res, "val"), 2), "test_select": round(ev.select_value(res, "test"), 2),
              "sets": res}
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.results_dir) / f"reid_{cfg.name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result
