"""qdtrack(README の L2): QDTrack(Pang ら、CVPR 2021。公式 SysCV/qdtrack の configs/mot17/qdtrack-frcnn_r50_fpn_4e_mot17.py)
の準密な対照学習で、切り出しの埋め込みのモデルを学習する。

公式と同じにしたもの(部品は quasi_dense.py):
    - 2 つのフレーム(key と前後 10 フレームの ref)の候補を、正解に割り当て(IoU 0.7 以上が正例、0.5 未満が負例)、
      1 フレーム 256 個まで(正例は半分まで・物体ごとに均等、負例は正例の 3 倍まで)選ぶ。正解の枠も候補に足す
    - key は正例だけ、ref は選んだ全部の埋め込みを出し、key の正例と同じ物体(同じ ID)の ref の正例を正解にする
    - 損失: MultiPosCrossEntropyLoss(内積、重み 0.25。正解のある行の数で平均)+ L2Loss(cos、重み 1.0)。組ごとに出して平均
    - 最適化: SGD(lr 0.02、momentum 0.9、weight decay 1e-4)、勾配の大きさの上限 35、warmup 1,000 回(lr を 1/1000 倍から直線で)、
      全体の 0.75 の位置(公式は 4 エポックのエポック 3 の後)で lr を 0.1 倍。1 回の更新は 16 組(公式の 8 GPU × 2 枚)。fp32
    - モデル: ImageNet の ResNet-50(stem と 1 段目は学習しない、BN は固定)+ QDTrack の埋め込みの head(256 次元)
この exp の決まりで公式と違うもの(README にも書く):
    - 候補の枠は固定した検出器の保存した検出(公式は RPN の候補)。全体の画像の FPN + RoIAlign の代わりに、候補ごとの切り出し
      (256 × 128)を ResNet-50 に通す(quasi_dense.py の説明)。検出器の損失はない(検出器は固定)
    - key のフレームは学習の切り出しと同じく 3 データセットの train の役のセットの 2 フレームおき(正解のあるフレーム)
    - 拡大・縮小・切り取りの拡張は使わない(切り出しを固定の大きさにする形では意味を持たない)
1 回の更新の切り出しは数千個になり一度に GPU に載らないので、勾配なしで埋め込みを全部出して損失の埋め込みについての勾配を
求め、小分けにもう一度計算してその勾配を流す(BN は固定・dropout なしなので、一度に計算するのと同じ勾配)。
形の記号: P = key の正例の数、R = ref の選んだ候補の数、D = 埋め込みの次元(256)。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.crops import load_index
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod, StepRunner
from mot.lib_common.reid.proposals import load_frame_gt, load_proposals
from mot.lib_common.reid.quasi_dense import (CROP_SIZE, PairArgs, PairDataset, QDEmbedModel, collate, l2_aux,
                                             multi_pos_ce)
from mot.lib_common.sets import load_sequences

from PIL import Image


class EvalCrops(Dataset):
    """評価の切り出し(元の大きさ)を 256 × 128 に拡大・縮小して、0〜255 の tensor にする。"""

    def __init__(self, files: list[str], transform):
        self.files, self.transform = files, transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.transform(Image.open(self.files[i]).convert("RGB"))


class PairEpochs:
    """エポックごとに乱数を変えて PairDataset の DataLoader を作り直す(worker を持ち越さない)。"""

    def __init__(self, ds: PairDataset, batch_size: int, workers: int, seed: int):
        self.ds, self.bs, self.workers, self.seed, self.epoch = ds, batch_size, workers, seed, 0

    def __len__(self) -> int:
        return len(self.ds) // self.bs

    def __iter__(self):
        self.ds.epoch = self.epoch
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        yield from DataLoader(self.ds, batch_size=self.bs, shuffle=True, drop_last=True, num_workers=self.workers,
                              collate_fn=collate, generator=g, pin_memory=False)


class QuasiDenseMethod(ReIDMethod):
    """QDTrack・Walker で共通: 2 フレームの組のデータ、埋め込みのモデル、評価、2 段の勾配の計算。"""

    pair_args = PairArgs()

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        a = self.args
        cache = Path(cfg.out_dir) / "cache"
        gt = {s: load_frame_gt(s) for s in ev.TRAIN_SETS}
        if a.train_boxes == "det":
            props = {s: load_proposals(s, cache) for s in ev.TRAIN_SETS}
        else:  # 正解の枠だけ(PairDataset は正解の枠を候補に足すので、予測の枠の候補を空にする)
            assert a.train_boxes == "gt", a.train_boxes
            props = {s: {q.name: [np.zeros((0, 6), np.float32)] * q.num_frames for q in load_sequences(s)} for s in ev.TRAIN_SETS}
        keys = [(s, q.name, t) for s in ev.TRAIN_SETS for q in load_sequences(s)
                for t in range(0, q.num_frames, cfg.train_stride) if t in gt[s].get(q.name, {})]
        self.pairs = PairDataset(keys, props, gt, self.pair_args, cfg.seed)
        self.loader = PairEpochs(self.pairs, a.batch_size, a.workers, cfg.seed)
        self.index = {s: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{ev.EVAL_STRIDE}_orig") for s in eval_sets}
        self.eval_tf = T.Compose([T.Resize(CROP_SIZE), T.PILToTensor(), T.ConvertImageDtype(torch.float32),
                                  T.Lambda(lambda x: x * 255)])
        self.model = QDEmbedModel(pretrained=True)
        print(f"key のフレーム {len(keys)} 枚、1 エポック {len(self.loader)} 回の更新", flush=True)

    def train_loader(self) -> PairEpochs:
        """1 エポック分の batch(組の並び)。"""
        return self.loader

    def loss(self, batch):
        """使わない(学習は runner が行う)。"""
        raise NotImplementedError

    def pair_loss(self, key: dict, ref: dict, ek: torch.Tensor, er: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """1 組の損失(方式ごとに書く)。

        Args:
            key・ref: PairDataset の 1 組の key・ref。
            ek: key の埋め込み(QDTrack は正例だけ、Walker は選んだ全部)。
            er: ref の選んだ全部の埋め込み。

        Returns:
            (損失, 記録する値)。
        """
        raise NotImplementedError

    def key_rows(self, key: dict) -> int:
        """key の埋め込みを出す切り出しの数(QDTrack は正例だけ)。"""
        return key["n_pos"]

    def batch_loss(self, batch: list[dict], embeds: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """batch の全部の組の損失の平均(公式と同じく組ごとに出して平均する)。

        Args:
            batch: 組の並び。
            embeds: 切り出しの順(組ごとに key → ref)に並べた埋め込み。

        Returns:
            (損失, 記録する値の平均)。
        """
        losses, logs, o = [], {}, 0
        for p in batch:
            nk, nr = self.key_rows(p["key"]), len(p["ref"]["boxes"])
            ek, er = embeds[o:o + nk], embeds[o + nk:o + nk + nr]
            o += nk + nr
            loss, log = self.pair_loss(p["key"], p["ref"], ek, er)
            losses.append(loss)
            for k, v in log.items():
                logs[k] = logs.get(k, 0.0) + v / len(batch)
        return torch.stack(losses).mean(), {k: round(v, 4) for k, v in logs.items()}

    def batch_crops(self, batch: list[dict]) -> torch.Tensor:
        """batch の全部の切り出し(組ごとに key の key_rows 個 → ref の全部)。"""
        return torch.cat([t for p in batch for t in (p["key"]["crops"][:self.key_rows(p["key"])], p["ref"]["crops"])])

    def crop_transform(self):
        """評価の前処理(bilinear で 256 × 128、0〜255)。"""
        return self.eval_tf

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """埋め込み(fp32)。"""
        return self.model(x).float()

    @torch.no_grad()
    def embed(self, names: list[str]) -> dict:
        """評価のセットの埋め込み。"""
        out = {}
        for s in names:
            d = self.index[s]
            feats = [self.model(x.to(self.cfg.device)).float().cpu()
                     for x in DataLoader(EvalCrops(d["files"], self.eval_tf), batch_size=self.args.eval_batch,
                                         num_workers=self.args.workers)]
            out[s] = {"feat": torch.cat(feats).numpy(), **{k: d[k] for k in ("seq", "frame", "id", "cls")}}
        return out


class QuasiDenseRunner(StepRunner):
    """1 回の更新: 勾配なしで全部の埋め込み → 埋め込みについての損失の勾配 → 小分けにもう一度計算して勾配を流す。

    最適化・学習率の変化は方式の make_runner で渡す(SGD + warmup + 段階の減衰、または cosine)。

    Args:
        m: 方式。
        opt: 最適化。
        lr_at: (step の番号, エポック) → 学習率の倍率。
        clip: 勾配の大きさの上限(0 = なし)。
        chunk: 1 回に通す切り出しの数。
    """

    def __init__(self, m: QuasiDenseMethod, opt: torch.optim.Optimizer, lr_at, clip: float, chunk: int):
        self.m, self.opt, self.lr_at, self.clip, self.chunk = m, opt, lr_at, clip, chunk
        self.base = [g["lr"] for g in opt.param_groups]
        self.epoch = 0

    def step(self, batch, it: int) -> tuple[float, dict]:
        """1 回の更新。"""
        f = self.lr_at(it, self.epoch)
        for g, b in zip(self.opt.param_groups, self.base):
            g["lr"] = b * f
        dev = self.m.cfg.device
        x = self.m.batch_crops(batch).to(dev, non_blocking=True)  # (M, 3, H, W) の 0〜255
        with torch.no_grad():
            e = torch.cat([self.m.model(x[i:i + self.chunk].float()) for i in range(0, len(x), self.chunk)])
        e.requires_grad_(True)
        loss, log = self.m.batch_loss(batch, e)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = e.grad
        for i in range(0, len(x), self.chunk):
            self.m.model(x[i:i + self.chunk].float()).backward(grad[i:i + self.chunk])
        if self.clip > 0:
            torch.nn.utils.clip_grad_norm_([p for p in self.m.parameters() if p.requires_grad], self.clip)
        self.opt.step()
        log["crops"] = len(x)
        return float(loss.detach()), log

    def end_epoch(self, epoch: int, it: int) -> None:
        """エポックの数を進める(段階の減衰はエポックで決まる)。"""
        self.epoch = epoch

    def lr(self) -> float:
        """今の学習率。"""
        return self.opt.param_groups[0]["lr"]


class QDTrack(QuasiDenseMethod):
    """QDTrack の準密な対照学習。"""

    @dataclass
    class Args:
        """方式の値(公式の値。モジュールの説明を参照)。

        Attributes:
            batch_size: 1 回の更新の組の数。
            momentum: SGD の momentum。
            clip: 勾配の大きさの上限。
            warmup_iters: warmup の回数。
            warmup_ratio: warmup の最初の学習率の倍率。
            step_frac: 学習率を 0.1 倍にする位置(全部の更新の回数に対する割合。公式は 4 エポックのエポック 3 の後 = 0.75)。
            loss_track_weight: MultiPosCrossEntropyLoss の重み。
            loss_aux_weight: L2Loss の重み。
            chunk: 1 回に GPU に通す切り出しの数(結果は変わらない)。
            eval_batch: 評価の batch の大きさ。
            workers: 読み込みの並列の数。
            train_boxes: 学習の候補の枠。"det" = 保存した検出(予測の枠)+ 正解の枠、"gt" = 正解の枠だけ。
        """
        batch_size: int = 16
        momentum: float = 0.9
        clip: float = 35.0
        warmup_iters: int = 1000
        warmup_ratio: float = 1.0 / 1000
        step_frac: float = 0.75
        loss_track_weight: float = 0.25
        loss_aux_weight: float = 1.0
        chunk: int = 64
        eval_batch: int = 256
        workers: int = 6
        train_boxes: str = "det"

    # 長さ: 1 本 3 時間の上限(README)に合わせ、公式の 4 エポックを 3 エポックにする(1 エポック約 1,200 回 × 2〜3 秒、GPU を分け
    # 合った状態の実測)。学習率を下げる位置は公式と同じ割合(全体の 0.75)、warmup は公式と同じ 1,000 回(L1 と同じ扱い)
    defaults = MethodDefaults(optimizer="sgd", lr=0.02, weight_decay=1e-4, warmup=0, epochs=3, patience=10**9)

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> QuasiDenseRunner:
        """SGD + 直線の warmup(step ごと)+ 段階の減衰(mmcv の LrUpdaterHook と同じ形。位置は全体に対する割合)。"""
        a = self.args
        opt = torch.optim.SGD([p for p in self.parameters() if p.requires_grad], lr=lr, momentum=a.momentum,
                              weight_decay=weight_decay)
        step_at = int(a.step_frac * epochs * steps_per_epoch)

        def lr_at(it: int, epoch: int) -> float:
            f = 0.1 if it >= step_at else 1.0
            if it < a.warmup_iters:
                f *= 1 - (1 - it / a.warmup_iters) * (1 - a.warmup_ratio)
            return f

        return QuasiDenseRunner(self, opt, lr_at, a.clip, a.chunk)

    def pair_loss(self, key: dict, ref: dict, ek: torch.Tensor, er: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """MultiPosCrossEntropyLoss(内積)+ L2Loss(cos)。正解は key の正例と同じ物体の ref の正例(公式の get_track_targets)。"""
        dev = ek.device
        match = torch.as_tensor(key["match"][key["gt_inds"]], device=dev)  # key の正例 → ref の正解の番号 (P,)
        target = torch.zeros(len(ek), len(er), device=dev)
        if len(ek) and ref["n_pos"]:
            target[:, :ref["n_pos"]] = (match[:, None] == torch.as_tensor(ref["gt_inds"], device=dev)[None]).float()
        weight = (target.sum(1) > 0).float()
        l_track = multi_pos_ce(ek @ er.t(), target, weight, float(weight.sum()))
        l_aux = l2_aux(F.normalize(ek, dim=1) @ F.normalize(er, dim=1).t(), target)
        a = self.args
        return a.loss_track_weight * l_track + a.loss_aux_weight * l_aux, {"loss_track": float(l_track.detach()),
                                                                            "loss_aux": float(l_aux.detach())}
