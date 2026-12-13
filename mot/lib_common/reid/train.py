"""ReID の特徴の学習の共通のループ(mot/exp00201 の「特徴の学習のしかた(L)」)。

方式は methods/ の ReIDMethod(I/F は methods/base.py)で、ReIDTrainConfig.method の名前で選ぶ。方式ごとの値は args(dict)で
方式の Args を上書きする。ここで共通に行うこと:
    - 最適化(方式の既定。設定で上書きできる)と学習率の変化(step ごと。warmup で 0.1 倍 → 1 倍、その後 cosine で 0)。
      方式が make_runner で StepRunner を返したら、1 step の学習とエポックの終わりの処理はそれに任せる(公式の手順を使う方式)
    - エポックごとに学習し、val_every エポックごとに val の役のセットを評価して(evaluate.py の「評価の決まり」)、選択の値が
      最良の重みを保存する。test の役のセットは学習の途中では測らない(test_every で指定したときだけ)
    - early stop: patience エポック(方式の既定。設定で上書きできる)のあいだ最良を更新しなければ止める
    - 最後に最良の重みで val と test の役のセットを評価する(evaluate_best)。記録にはどれも時刻を付ける
保存: {out_dir}/train/{名前}/(config.json・best.pt・train_log.jsonl)、{results_dir}/reid_{名前}.json。
"""
import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.methods import METHODS, ReIDMethod
from mot.lib_common.reid.methods.base import StepRunner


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
    patience: int = 0  # early stop: val の値が最良を更新しなくてよいエポックの数
    val_every: int = 1  # val の役のセットを測る間隔(エポック。最後のエポックは必ず測る。最良の重みは測ったエポックから選ぶ)
    # 学習の途中で test の役のセットを測る間隔(エポック。0 = 測らない)。test は時間がかかる(5.3 万個)ので、既定は学習の最後に
    # 最良の重みで 1 回だけ測る(evaluate_best)。val の全部(2.1 万個)は L1 の ResNet-50 で 23 秒(特徴 16・指標 7。実測)
    test_every: int = 0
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


class StandardRunner(StepRunner):
    """共通の手順: 最適化 1 つ + step ごとの学習率の変化(方式が make_runner で何も返さないとき)。

    Args:
        m: 方式。
        opt: 最適化。
        sched: 学習率の変化(step ごとに進める)。
    """

    def __init__(self, m: ReIDMethod, opt: torch.optim.Optimizer, sched):
        self.m, self.opt, self.sched = m, opt, sched

    def step(self, batch, it: int) -> tuple[float, dict]:
        """1 step 学習する(m.loss → 逆伝播 → 最適化 → 学習率を 1 step 進める)。"""
        loss, extra = self.m.loss(batch)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.sched.step()
        return float(loss.detach()), extra

    def end_epoch(self, epoch: int, it: int) -> None:
        """何もしない(学習率は step ごとに進める)。"""

    def lr(self) -> float:
        """今の学習率。"""
        return self.sched.get_last_lr()[0]


def train_one_epoch(m: ReIDMethod, runner: StepRunner, epoch: int, it: int, log, t0: float) -> tuple[float, int]:
    """1 エポック分学習する。

    Args:
        m: 方式。
        runner: 1 step の学習。
        epoch: 今のエポック(1 始まり)。
        it: ここまでの step の数。
        log: 記録のファイル。
        t0: 学習を始めた時刻。

    Returns:
        (このエポックの損失の平均, ここまでの step の数)。
    """
    m.train()
    losses = []
    for i, batch in enumerate(m.train_loader(), 1):
        loss, extra = runner.step(batch, it)
        it += 1
        losses.append(loss)
        if i % 200 == 0:
            log_write(log, {"epoch": epoch, "iter": i, "loss": round(float(np.mean(losses[-200:])), 4),
                            "lr": runner.lr(), **extra, "elapsed_s": round(time.time() - t0, 1)})
    runner.end_epoch(epoch, it)
    return float(np.mean(losses)), it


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
    patience = cfg.patience or d.patience
    lr, wd = cfg.lr or d.lr, cfg.weight_decay if cfg.weight_decay >= 0 else d.weight_decay
    total = epochs * len(m.train_loader())
    runner = m.make_runner(lr, wd, epochs, len(m.train_loader()))
    if runner is None:
        opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg.optimizer or d.optimizer](
            m.param_groups(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (0.1 + 0.9 * s / warmup) if s < warmup else
                                                  0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
        runner = StandardRunner(m, opt, sched)
    out = Path(cfg.out_dir) / "train" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg) | {"method_args": asdict(m.args), "defaults": asdict(d)},
                                                indent=1, ensure_ascii=False))
    log = open(out / "train_log.jsonl", "w")

    def eval_record(epoch: int) -> dict:
        """val を測り、test_every(0 なら測らない)のエポックには test も測って、記録の値にする。

        Args:
            epoch: 今のエポック(0 は学習の前)。

        Returns:
            {"val_select", "val_r1_mAP_mINP_gap15", ["test_select", "test_r1_mAP_mINP_gap15"]}。
        """
        test = cfg.test_every > 0 and epoch > 0 and epoch % cfg.test_every == 0
        res = evaluate_sets(m, ev.VAL_SETS + (ev.TEST_SETS if test else []))
        rec = {"val_select": round(ev.select_value(res, "val"), 2), "val_r1_mAP_mINP_gap15": ev.summary(res, "val")}
        m.eval()
        with torch.no_grad():
            own = m.own_select()  # 方式の公式の選び方があれば、それで選ぶ(共通の値は val_reid_select に残す)
        torch.cuda.empty_cache()
        if own is not None:
            rec = {"val_select": round(own["value"], 2), "val_reid_select": rec["val_select"], "val_own": own,
                   "val_r1_mAP_mINP_gap15": rec["val_r1_mAP_mINP_gap15"]}
        if test:
            rec |= {"test_select": round(ev.select_value(res, "test"), 2), "test_r1_mAP_mINP_gap15": ev.summary(res, "test")}
        return rec

    log_write(log, {"epoch": 0, **eval_record(0)})  # 学習の前
    best, best_epoch, t0, it = -float("inf"), 0, time.time(), 0
    for epoch in range(1, epochs + 1):
        loss, it = train_one_epoch(m, runner, epoch, it, log, t0)
        if epoch % cfg.val_every != 0 and epoch != epochs:  # val を測らないエポック(最良の重みの候補にしない)
            log_write(log, {"epoch": epoch, "loss": round(loss, 4), "elapsed_s": round(time.time() - t0, 1)})
            continue
        rec = eval_record(epoch)
        v = rec["val_select"]
        log_write(log, {"epoch": epoch, "loss": round(loss, 4), **rec, "elapsed_s": round(time.time() - t0, 1)})
        if v > best:
            best, best_epoch = v, epoch
            torch.save({"model": m.state_dict(), "epoch": epoch}, out / "best.pt")
        elif epoch - best_epoch >= patience:
            log_write(log, {"early_stop": epoch})
            break

    result = evaluate_best(cfg, m)
    log_write(log, {"done": True, "best_epoch": best_epoch, "val_select": round(best, 2)})
    return result


def load_trained(out_dir: str, name: str, device: str = "cuda") -> ReIDMethod:
    """学習した方式を、保存した設定(config.json)と最良の重み(best.pt)から作り直す(追跡の段階で特徴を出すため)。

    Args:
        out_dir: exp の runs/。
        name: 学習の名前(runs/train/{名前}/)。
        device: 置き場。

    Returns:
        eval にした方式。
    """
    run = Path(out_dir) / "train" / name
    saved = json.loads((run / "config.json").read_text())
    cfg = ReIDTrainConfig(**{f.name: saved[f.name] for f in fields(ReIDTrainConfig) if f.name in saved} | {"out_dir": out_dir,
                                                                                                           "device": device})
    m = METHODS[cfg.method](cfg, [], np.random.default_rng(cfg.seed)).to(device)
    m.load_state_dict(torch.load(run / "best.pt", map_location=device)["model"])
    return m.eval()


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
