"""clip_reid(README の L5): CLIP-ReID(Li ら AAAI 2023。公式 Syliz517/CLIP-ReID の configs/person/vit_clipreid.yml)を、
公式の 2 段の学習の手順どおりに学習する。

    - モデル: models/clip_reid.py(CLIP の ViT-B/16。入力 256 × 128、平均・標準偏差 0.5 で正規化)
    - 1 段目(文の学習): 画像の encoder は固定。学習の全部の切り出しを、データ拡張なし(bilinear の拡大・縮小だけ)で画像の
      encoder に通した射影の特徴を最初に 1 回だけ作って持っておく。物体ごとの prompt の埋め込み(cls_ctx)だけを、画像 → 文と
      文 → 画像の 2 つの対照の損失(SupConLoss、温度 1、同じ物体を正例)の和で学習する。batch 64(特徴を無作為に並べ替えて
      先頭から。余りも 1 つの batch)、Adam(lr 3.5e-4・weight decay 1e-4)、学習率はエポックごとに warmup(1e-5 から)の後
      cosine で 1e-6 へ。AMP(fp16)
    - 2 段目(画像の学習): 文の encoder と prompt は固定し、全部の物体の文の特徴を 1 回だけ作る。画像の encoder・BNNeck・分類を、
      0.25 ×(2 つの分類の、ラベルの平滑化 0.1 つきの交差エントロピーの和)+ 1.0 ×(3 つの特徴の batch-hard の triplet(マージン
      0.3)の和)+ 1.0 ×(射影の特徴と全部の物体の文の特徴の内積を logits にした、ラベルの平滑化つきの交差エントロピー)で学習する。
      batch 64 = 16 物体 × 4 枚(identity_sampler.EpochIdentitySampler)、Adam(lr 5e-6・weight decay 1e-4、bias は lr 2 倍)、
      学習率はエポックごとに warmup(0.1 倍から)、決めたエポックで 0.1 倍。AMP(fp16)
    - 学習の長さ: 公式(1 段目 120 エポック・warmup 5、2 段目 60 エポック・warmup 10・減衰 30・50)を、この exp の 1 本 3 時間の上限に
      合わせて全部 0.23 倍(1 段目 28・1、2 段目 14・2・7・12。学習率の変化の形は同じ)
    - データ拡張(2 段目): bicubic で 256 × 128 に拡大・縮小 → 左右の反転(0.5)→ 周りに 10 画素の黒の余白をつけて切り取る →
      正規化 → ランダムな消去(確率 0.5、消した所は乱数の画素。timm の RandomErasing)。元の大きさの切り出し(make_crops.py --orig)を読む
    - 評価: bilinear で拡大・縮小し、BNNeck の前の 2 つの特徴をつないだもの(fp32)
1 段目は 2 段目の最初の step の前に全部行う(共通のループのエポック = 2 段目のエポック)。
形の記号: B = batch の切り出しの数、N = 学習の切り出しの数、K = 学習の物体の数、C = 特徴の次元。
"""
import time
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from timm.data.random_erasing import RandomErasing
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader, Dataset

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.crops import load_index
from mot.lib_common.reid.identity_sampler import EpochIdentitySampler
from mot.lib_common.reid.losses.fastreid import hard_triplet
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod, StepRunner
from mot.lib_common.reid.models.clip_reid import CLIPReID


def supcon(a: torch.Tensor, b: torch.Tensor, la: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
    """公式の SupConLoss(温度 1): a の各行について、b の同じ物体の列の log の確率の平均の符号を変えた値を平均する。

    Args:
        a: (B, C)。
        b: (M, C)。
        la: a の物体の番号 (B,)。
        lb: b の物体の番号 (M,)。

    Returns:
        損失(スカラー)。
    """
    mask = (la[:, None] == lb[None, :]).float()  # (B, M)
    logits = a @ b.t()
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.log(torch.exp(logits).sum(1, keepdim=True))
    return -((mask * log_prob).sum(1) / mask.sum(1)).mean()


class Crops(Dataset):
    """元の大きさの切り出しを読み、変換して、物体の番号と組にする。

    Args:
        files: 切り出しのパスの並び。
        labels: 物体の番号 (N,)(評価は None)。
        transform: 変換。
    """

    def __init__(self, files: list[str], labels: np.ndarray | None, transform):
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        x = self.transform(Image.open(self.files[i]).convert("RGB"))
        return x if self.labels is None else (x, int(self.labels[i]))


class CLIPReIDRunner(StepRunner):
    """公式の 2 段の学習(1 段目は最初の step の前に全部行う)。

    Args:
        m: 方式(CLIPReIDMethod)。
        lr: 2 段目の学習率。
        weight_decay: 2 段目の weight decay。
    """

    def __init__(self, m: "CLIPReIDMethod", lr: float, weight_decay: float):
        self.m, self.a, self.lr2, self.wd2 = m, m.args, lr, weight_decay
        self.opt = self.sched = self.text_feats = None
        self.scaler = torch.amp.GradScaler("cuda")

    def stage1(self) -> None:
        """1 段目: 画像の特徴を作り、prompt の埋め込みだけを学習する(公式の do_train_stage1)。"""
        a, model, dev = self.a, self.m.model, self.m.cfg.device
        t0 = time.time()
        feats, labels = [], []
        with torch.no_grad():  # 公式は学習の形のまま特徴を作る(画像の encoder に BN・dropout はないので同じ)
            for x, y in self.m.stage1_loader:
                with torch.autocast("cuda", dtype=torch.float16):
                    f = model.image_features(((x.to(dev) - 0.5) / 0.5))[2]
                feats.append(f)
                labels.append(y.to(dev))
        feats, labels = torch.cat(feats), torch.cat(labels)  # (N, 512) の fp16、(N,)
        print(f"1 段目: 画像の特徴 {tuple(feats.shape)} {feats.dtype}、{time.time() - t0:.0f} 秒", flush=True)
        opt = torch.optim.Adam([{"params": [model.cls_ctx], "lr": a.stage1_lr, "weight_decay": a.stage1_weight_decay}])
        sched = CosineLRScheduler(opt, t_initial=a.stage1_epochs, lr_min=a.stage1_lr_min, cycle_decay=0.1,
                                  warmup_lr_init=a.stage1_warmup_lr_init, warmup_t=a.stage1_warmup_epochs, cycle_limit=1,
                                  t_in_epochs=True)
        scaler = torch.amp.GradScaler("cuda")
        n, bs = feats.shape[0], a.batch_size
        for epoch in range(1, a.stage1_epochs + 1):
            sched.step(epoch)
            losses = []
            perm = torch.randperm(n).to(dev)  # 公式と同じく CPU の乱数で並べ替える
            for i in range(n // bs + 1):
                b = perm[i * bs:(i + 1) * bs]
                if len(b) == 0:  # 割り切れるときの空の batch(公式は空でも計算するが、損失が NaN になるので飛ばす)
                    continue
                opt.zero_grad()
                y, f = labels[b], feats[b]
                with torch.autocast("cuda", dtype=torch.float16):
                    t = model.text_features(y)
                loss = supcon(f, t, y, y) + supcon(t, f, y, y)  # 公式と同じく autocast の外(fp16 のまま)で計算する
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(float(loss.detach()))
            if epoch % 10 == 0 or epoch == 1:
                print(f"1 段目 エポック {epoch}: 損失 {np.mean(losses):.4f} lr {opt.param_groups[0]['lr']:.3e} "
                      f"{time.time() - t0:.0f} 秒", flush=True)
        # 2 段目: 文の側を固定し、全部の物体の文の特徴を作る
        for p in model.text_params():
            p.requires_grad_(False)
        k = model.cls_ctx.shape[0]
        with torch.no_grad():
            tf = []
            for s in range(0, k, bs):
                with torch.autocast("cuda", dtype=torch.float16):
                    tf.append(model.text_features(torch.arange(s, min(k, s + bs), device=dev)))
            self.text_feats = torch.cat(tf)  # (K, 512) の fp16
        groups = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            bias = "bias" in name
            groups.append({"params": [p], "lr": self.lr2 * (a.bias_lr_factor if bias else 1.0), "weight_decay": self.wd2})
        self.opt = torch.optim.Adam(groups)
        base = [gr["lr"] for gr in groups]
        # 公式の WarmupMultiStepLR(エポックごと。2 段目のエポック e では last_epoch = e)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda e: (
            (a.warmup_factor * (1 - e / a.warmup_epochs) + e / a.warmup_epochs) if e < a.warmup_epochs else 1.0)
            * a.gamma ** bisect_right(a.steps, e))
        assert [gr["lr"] for gr in self.opt.param_groups] == [b * a.warmup_factor for b in base]
        self.sched.step()  # 2 段目のエポック 1 の始め(公式は各エポックの始めに scheduler.step())

    def step(self, batch, it: int) -> tuple[float, dict]:
        """2 段目の 1 step(公式の do_train_stage2 の 1 回)。最初の step の前に 1 段目を全部行う。"""
        if self.opt is None:
            self.stage1()
        model, dev = self.m.model, self.m.cfg.device
        x, y = (t.to(dev, non_blocking=True) for t in batch)
        self.opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16):
            scores, feats, proj = model(x)
            logits = proj @ self.text_feats.t()  # (B, K)
            l_id = sum(F.cross_entropy(s, y, label_smoothing=self.a.ce_eps) for s in scores)
            l_tri = sum(hard_triplet(f, y, self.a.triplet_margin) for f in feats)
            l_i2t = F.cross_entropy(logits, y, label_smoothing=self.a.ce_eps)
            loss = self.a.id_weight * l_id + self.a.triplet_weight * l_tri + self.a.i2t_weight * l_i2t
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        acc = float((logits.argmax(1) == y).float().mean())
        return float(loss.detach()), {"loss_id": round(float(l_id.detach()), 4), "loss_tri": round(float(l_tri.detach()), 4),
                                      "loss_i2t": round(float(l_i2t.detach()), 4), "i2t_acc": round(acc, 4)}

    def end_epoch(self, epoch: int, it: int) -> None:
        """次のエポックの学習率にする(公式は各エポックの始めに scheduler.step())。"""
        self.sched.step()

    def lr(self) -> float:
        """今の(bias でない組の)学習率。"""
        return min(g["lr"] for g in self.opt.param_groups) if self.opt else float("nan")


class CLIPReIDMethod(ReIDMethod):
    """CLIP-ReID を公式の 2 段の手順で学習する。"""

    @dataclass
    class Args:
        """方式の値(既定は公式の configs/person/vit_clipreid.yml)。

        Attributes:
            size: 入力の (縦, 横)。
            batch_size: 両方の段の batch の大きさ。
            num_instances: 2 段目の 1 物体あたりの切り出しの数。
            flip_prob・padding・rea_prob: 2 段目のデータ拡張。
            stage1_lr・stage1_weight_decay・stage1_epochs・stage1_warmup_epochs・stage1_warmup_lr_init・stage1_lr_min: 1 段目の最適化。
            bias_lr_factor: 2 段目の bias の学習率の倍率。
            warmup_epochs・warmup_factor・steps・gamma: 2 段目の学習率の変化(エポック)。
            id_weight・triplet_weight・i2t_weight: 2 段目の損失の重み。
            ce_eps: ラベルの平滑化の量。
            triplet_margin: triplet のマージン。
            eval_batch: 評価の batch の大きさ。
            workers: 読み込みの並列の数。
        """
        size: tuple[int, int] = (256, 128)
        batch_size: int = 64
        num_instances: int = 4
        flip_prob: float = 0.5
        padding: int = 10
        rea_prob: float = 0.5
        stage1_lr: float = 3.5e-4
        stage1_weight_decay: float = 1e-4
        # 学習の長さで決まる値は、公式(1 段目 120 エポック・warmup 5、2 段目 60 エポック・warmup 10・減衰 30・50)を、1 本 3 時間の
        # 上限に合わせて 0.23 倍にした(公式の長さでは 1 段目 0.079 秒 × 2,761 回 × 120 + 2 段目 0.125 秒 × 2,737 回 × 60 = 約 13 時間)
        stage1_epochs: int = 28
        stage1_warmup_epochs: int = 1
        stage1_warmup_lr_init: float = 1e-5
        stage1_lr_min: float = 1e-6
        bias_lr_factor: float = 2.0
        warmup_epochs: int = 2
        warmup_factor: float = 0.1
        steps: tuple[int, ...] = (7, 12)
        gamma: float = 0.1
        id_weight: float = 0.25
        triplet_weight: float = 1.0
        i2t_weight: float = 1.0
        ce_eps: float = 0.1
        triplet_margin: float = 0.3
        eval_batch: int = 64
        workers: int = 8

    # 2 段目の公式の値(Adam・lr 5e-6・weight decay 1e-4)。エポックは公式 60 の 0.23 倍(上の Args を参照)。early stop しない
    defaults = MethodDefaults(optimizer="adam", lr=5e-6, weight_decay=1e-4, warmup=0, epochs=14, patience=10**9)

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        a = self.args
        crops = lambda s, st: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{st}_orig")  # noqa: E731
        train_index = {s: crops(s, cfg.train_stride) for s in ev.TRAIN_SETS}
        self.index = {s: crops(s, ev.EVAL_STRIDE) for s in eval_sets}
        keys = [(s, q, c, i) for s, d in train_index.items() for q, c, i in zip(d["seq"], d["cls"], d["id"])]
        ids = {k: n for n, k in enumerate(sorted(set(keys)))}  # 物体(セット・動画・クラス・ID)→ 番号
        labels = np.array([ids[k] for k in keys])
        files = [f for d in train_index.values() for f in d["files"]]
        words = ["vehicle" if k[2] == "car" else "person" for k in sorted(ids, key=ids.get)]  # 物体ごとの prompt の語
        size = tuple(a.size)
        train_tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.RandomHorizontalFlip(p=a.flip_prob),
                              T.Pad(a.padding), T.RandomCrop(size), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3),
                              RandomErasing(probability=a.rea_prob, mode="pixel", max_count=1, device="cpu")])
        self.eval_tf = T.Compose([T.Resize(size), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        plain = T.Compose([T.Resize(size), T.ToTensor()])  # 1 段目の特徴(正規化は GPU で)
        self.loader = DataLoader(Crops(files, labels, train_tf), batch_size=a.batch_size,
                                 sampler=EpochIdentitySampler(labels, a.batch_size, a.num_instances, cfg.seed),
                                 num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
        self.stage1_loader = DataLoader(Crops(files, labels, plain), batch_size=a.batch_size, shuffle=True,
                                        num_workers=a.workers, pin_memory=True)
        self.model = CLIPReID(len(ids), words, size)
        print(f"学習の切り出し {len(files)} 個、物体 {len(ids)} 個(person {words.count('person')}・vehicle "
              f"{words.count('vehicle')})、1 エポック 約 {len(self.loader)} step", flush=True)

    def train_loader(self) -> DataLoader:
        """2 段目の 1 エポック分の batch。

        Returns:
            ((切り出し (B, 3, H, W), 物体の番号 (B,)) を出す DataLoader)。
        """
        return self.loader

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> CLIPReIDRunner:
        """公式の 2 段の学習の手順。"""
        return CLIPReIDRunner(self, lr, weight_decay)

    def loss(self, batch):
        """使わない(学習は CLIPReIDRunner が行う)。"""
        raise NotImplementedError

    def crop_transform(self):
        """評価の前処理(bilinear の拡大・縮小、平均・標準偏差 0.5 で正規化)。"""
        return self.eval_tf

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """BNNeck の前の 2 つの特徴をつないだもの(fp32)。"""
        return self.model(x).float()

    @torch.no_grad()
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴(BNNeck の前の 2 つをつないだもの、fp32)。

        Args:
            names: セットの名前の並び。

        Returns:
            {セット: {"feat", "seq", "frame", "id", "cls"}}。
        """
        out = {}
        for s in names:
            d = self.index[s]
            feats = [self.model(x.to(self.cfg.device)).float().cpu()
                     for x in DataLoader(Crops(d["files"], None, self.eval_tf), batch_size=self.args.eval_batch,
                                         num_workers=self.args.workers)]
            out[s] = {"feat": torch.cat(feats).numpy(), **{k: d[k] for k in ("seq", "frame", "id", "cls")}}
        return out
