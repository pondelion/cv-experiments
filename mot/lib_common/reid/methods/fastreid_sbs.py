"""fastreid_sbs(README の L1): FastReID の SBS(公式の configs/Base-SBS.yml、backbone は R50)を、公式の学習の手順どおりに学習する。

公式(JDAI-CV/fast-reid)の設定と処理を自作で再現したもの。BoT-SORT・Deep OC-SORT・TrackTrack の ReID のモデルの学習のしかた。
    - モデル: models/sbs.py の SBS(R50 + non-local + GeM + BNNeck。stem の max pooling は公式の形)。分類の重み (K, 2048) は
      平均 0・標準偏差 0.01 の正規分布で初期化
    - 損失: CircleSoftmax(scale 64・margin 0.35)の logits の、ラベルの平滑化(0.1)つきの交差エントロピー + BNNeck の後の特徴の
      batch-hard の triplet(マージン 0 = soft margin)。2 つの和(losses/fastreid.py)
    - batch: 64 枚 = 4 物体 × 16 枚(identity_sampler.py。公式の NaiveIdentitySampler と同じ並べ方)。1 エポック = 学習の
      切り出しの数 ÷ 64 step(公式の iters_per_epoch)
    - データ拡張(公式の build_transforms の順): AutoAugment(original の方針、確率 0.1。timm のもの。公式と同じ出力になることを
      確かめた)→ 384 × 128 に bicubic で拡大・縮小 → 周りに 10 画素の黒の余白をつけて 384 × 128 を切り取る → 左右の反転(0.5)→
      0〜255 の値のまま tensor に → ランダムな消去(確率 0.5、消した所は ImageNet の平均の色)。評価は bicubic の拡大・縮小だけ。
      そのため切り出しは元の大きさのもの(make_crops.py --orig)を読む
    - 最適化: Adam(lr 3.5e-4、weight decay 5e-4 を全部のパラメータに)、AMP(fp16 + GradScaler)
    - 学習率: 最初の warmup_iters 回で 0.1 倍から 1 倍へ直線で上げ(AMP で step を飛ばした回は進めない。公式と同じ)、delay_epochs
      までそのまま、その後 cosine で 7e-7 へ(エポックごと)
    - backbone の固定: 最初の freeze_iters 回の更新は backbone を更新せず(head だけ学習)、backbone の BN も推論の形にする(公式の
      FREEZE_ITERS・FREEZE_LAYERS)
    - 学習の長さ: 公式(60 エポック・warmup 2,000 回・delay 30・固定 1,000 回)を、この exp の 1 本 3 時間の上限に合わせて全部 0.5 倍
      (30 エポック・1,000 回・15・500 回。学習率の変化の形は同じ)
評価は BNNeck の後の特徴(公式の NECK_FEAT: after)を fp32 で出す。
形の記号: B = batch の切り出しの数、K = 学習の物体の数、D = 特徴の次元(2048)。
"""
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from timm.data.auto_augment import auto_augment_transform
from torch import nn
from torch.utils.data import DataLoader, Dataset

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.crops import load_index
from mot.lib_common.reid.identity_sampler import IdentityBatchSampler
from mot.lib_common.reid.losses.fastreid import circle_logits, hard_triplet, label_smooth_ce
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod, StepRunner
from mot.lib_common.reid.models import SBS

PIXEL_MEAN = [0.485 * 255, 0.456 * 255, 0.406 * 255]  # 公式の MODEL.PIXEL_MEAN(0〜255 の値に対するもの)
PIXEL_STD = [0.229 * 255, 0.224 * 255, 0.225 * 255]


def to_tensor_255(img: Image.Image) -> torch.Tensor:
    """PIL の画像を、0〜255 の値のままの float の tensor にする(公式の ToTensor)。

    Args:
        img: RGB の画像。

    Returns:
        (3, H, W) の float32。
    """
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float()  # (H, W, 3) -> (3, H, W)


def build_transforms(train: bool, size: tuple[int, int], a) -> T.Compose:
    """公式の build_transforms(SBS の設定)と同じ順のデータ拡張。

    Args:
        train: 学習のとき。
        size: (縦, 横)。
        a: 方式の Args(確率・余白)。

    Returns:
        PIL の画像 → (3, H, W) の 0〜255 の float の変換。
    """
    resize = T.Resize(size, interpolation=T.InterpolationMode.BICUBIC)
    if not train:
        return T.Compose([resize, to_tensor_255])
    aa = auto_augment_transform("original", dict(translate_const=57, img_mean=(128, 128, 128)))  # 公式の _HPARAMS_DEFAULT
    return T.Compose([T.RandomApply([aa], p=a.autoaug_prob), resize, T.Pad(a.padding, padding_mode="constant"),
                      T.RandomCrop(size), T.RandomHorizontalFlip(p=a.flip_prob), to_tensor_255,
                      T.RandomErasing(p=a.rea_prob, value=PIXEL_MEAN)])


class LabeledCrops(Dataset):
    """元の大きさの切り出しを読み、データ拡張をして、物体の番号と組にする。

    Args:
        files: 切り出しのパスの並び。
        labels: 切り出しごとの物体の番号 (N,)(評価のときは None)。
        transform: 変換。
    """

    def __init__(self, files: list[str], labels: np.ndarray | None, transform):
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int] | torch.Tensor:
        x = self.transform(Image.open(self.files[i]).convert("RGB"))
        return x if self.labels is None else (x, int(self.labels[i]))


class EpochView:
    """終わりのない batch の並びを、決まった step の数ずつの「エポック」に切って見せる(公式は step の数で学習の長さを決める)。

    Args:
        loader: 終わりのない batch を出す DataLoader。
        steps: 1 エポックの step の数。
    """

    def __init__(self, loader: DataLoader, steps: int):
        self.loader, self.steps, self.it = loader, steps, None

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator:
        if self.it is None:
            self.it = iter(self.loader)
        for _ in range(self.steps):
            yield next(self.it)


class FreezeAdam(torch.optim.Adam):
    """最初の freeze_iters 回の更新では、"freeze" の組のパラメータを更新しない Adam(公式の maybe_add_freeze_layer)。

    更新の回数は、実際に step が呼ばれた回だけ数える(AMP で飛ばした回は数えない。公式と同じ)。

    Args:
        groups: パラメータの組(各組に "freeze": bool)。
        freeze_iters: 固定する更新の回数。
        **kw: Adam の引数。
    """

    def __init__(self, groups: list[dict], freeze_iters: int, **kw):
        super().__init__(groups, **kw)
        self.freeze_iters, self.count = freeze_iters, 0

    @torch.no_grad()
    def step(self, closure=None):
        if self.count >= self.freeze_iters:
            return super().step(closure)
        self.count += 1
        held = []
        for g in self.param_groups:
            if g["freeze"]:
                for p in g["params"]:
                    if p.grad is not None:
                        held.append((p, p.grad))
                        p.grad = None
        out = super().step(closure)
        for p, grad in held:
            p.grad = grad
        return out


class FastReIDRunner(StepRunner):
    """公式の 1 step の学習(AMP・backbone の固定・warmup)とエポックごとの cosine。

    Args:
        m: 方式(FastReIDSBS)。
        lr: 学習率。
        weight_decay: weight decay。
        epochs: エポックの数。
        steps_per_epoch: 1 エポックの step の数。
    """

    def __init__(self, m: "FastReIDSBS", lr: float, weight_decay: float, epochs: int, steps_per_epoch: int):
        a = m.args
        self.m, self.a = m, a
        self.backbone = [m.model.stem, m.model.layers]  # 公式の "backbone"(non-local を含む)。GeM・BNNeck・分類は head
        bb = {id(p) for mod in self.backbone for p in mod.parameters()}
        params = [p for p in m.parameters() if p.requires_grad]
        groups = [{"params": [p for p in params if id(p) in bb], "freeze": True},
                  {"params": [p for p in params if id(p) not in bb], "freeze": False}]
        self.opt = FreezeAdam(groups, a.freeze_iters, lr=lr, weight_decay=weight_decay)
        # 公式の build_lr_scheduler と同じ順に作る(cosine → warmup。warmup が最初の学習率を 0.1 倍にする)
        t_max = epochs - max(math.ceil(a.warmup_iters / steps_per_epoch), a.delay_epochs)
        self.cos = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=t_max, eta_min=a.eta_min_lr)
        wi, wf = a.warmup_iters, a.warmup_factor
        self.warm = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda i: 1.0 if i >= wi else wf * (1 - i / wi) + i / wi)
        self.scaler = torch.amp.GradScaler("cuda")

    def step(self, batch, it: int) -> tuple[float, dict]:
        """1 step 学習する(公式の AMPTrainer.run_step と、LayerFreeze・LRScheduler の hook)。"""
        frozen = it < self.a.freeze_iters
        for mod in self.backbone:  # 固定のあいだは backbone の BN を推論の形に(エポックの始めの train() のあとも保つ)
            mod.train(not frozen)
        scale = self.scaler.get_scale()
        loss, extra = self.m.loss(batch)
        self.opt.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        if it + 1 <= self.a.warmup_iters and scale == self.scaler.get_scale():
            self.warm.step()
        return float(loss.detach()), extra

    def end_epoch(self, epoch: int, it: int) -> None:
        """warmup が終わり、delay のエポックを過ぎたら cosine を 1 つ進める(公式の after_epoch)。"""
        if it > self.a.warmup_iters and epoch > self.a.delay_epochs:
            self.cos.step()

    def lr(self) -> float:
        """今の学習率。"""
        return self.opt.param_groups[0]["lr"]


class FastReIDSBS(ReIDMethod):
    """FastReID の SBS を公式の手順で学習する。"""

    @dataclass
    class Args:
        """方式の値(既定は公式の Base-SBS.yml)。

        Attributes:
            batch_size: batch の切り出しの数(IMS_PER_BATCH)。
            num_instances: 1 物体あたりの切り出しの数(NUM_INSTANCE)。
            autoaug_prob: AutoAugment をかける確率。
            padding: 余白の画素の数。
            flip_prob: 左右の反転の確率。
            rea_prob: ランダムな消去の確率。
            circle_scale: CircleSoftmax の倍率。
            circle_margin: CircleSoftmax のマージン。
            ce_eps: ラベルの平滑化の量。
            triplet_margin: triplet のマージン(0 = soft margin)。
            warmup_iters: warmup の step の数。
            warmup_factor: warmup の最初の倍率。
            delay_epochs: cosine を始める前のエポックの数。
            eta_min_lr: cosine の最後の学習率。
            freeze_iters: backbone を固定する更新の回数。
            eval_batch: 評価の batch の大きさ(TEST.IMS_PER_BATCH)。
            workers: 読み込みの並列の数。
        """
        batch_size: int = 64
        num_instances: int = 16
        autoaug_prob: float = 0.1
        padding: int = 10
        flip_prob: float = 0.5
        rea_prob: float = 0.5
        circle_scale: float = 64.0
        circle_margin: float = 0.35
        ce_eps: float = 0.1
        triplet_margin: float = 0.0
        # 学習の長さで決まる値は、公式(60 エポック・warmup 2,000 回・delay 30・固定 1,000 回)を、この exp の 1 本 3 時間の上限に
        # 合わせて 0.5 倍にした(30 エポック。学習率の変化の形は同じ)
        warmup_iters: int = 1000
        warmup_factor: float = 0.1
        delay_epochs: int = 15
        eta_min_lr: float = 7e-7
        freeze_iters: int = 500
        eval_batch: int = 128
        workers: int = 8

    # 公式の SOLVER(Adam・lr 3.5e-4・weight decay 5e-4)。エポックは公式 60 の 0.5 倍(1 本 3 時間の上限。1 回 0.12 秒 × 2,759 回 ×
    # 30 = 2.9 時間)。公式は途中で止めないので early stop しない
    defaults = MethodDefaults(optimizer="adam", lr=3.5e-4, weight_decay=5e-4, warmup=0, epochs=30, patience=10**9)

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        a = self.args
        crops = lambda s, st: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{st}_orig")  # noqa: E731
        train_index = {s: crops(s, cfg.train_stride) for s in ev.TRAIN_SETS}
        self.index = {s: crops(s, ev.EVAL_STRIDE) for s in eval_sets}
        keys = [(s, q, c, i) for s, d in train_index.items() for q, c, i in zip(d["seq"], d["cls"], d["id"])]
        ids = {k: n for n, k in enumerate(sorted(set(keys)))}  # 物体(セット・動画・クラス・ID)→ 分類の番号
        labels = np.array([ids[k] for k in keys])
        files = [f for d in train_index.values() for f in d["files"]]
        size = SBS.crop_size
        sampler = IdentityBatchSampler(labels, a.batch_size, a.num_instances, cfg.seed)
        loader = DataLoader(LabeledCrops(files, labels, build_transforms(True, size, a)), batch_sampler=sampler,
                            num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
        self.loader = EpochView(loader, len(files) // a.batch_size)
        self.eval_tf = build_transforms(False, size, a)
        self.model = SBS(pretrained=True, official_maxpool=True)
        self.weight = nn.Parameter(torch.empty(len(ids), self.model.dim))
        nn.init.normal_(self.weight, std=0.01)
        self.register_buffer("mean", torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(PIXEL_STD).view(1, 3, 1, 1), persistent=False)
        print(f"学習の切り出し {len(files)} 個、物体 {len(ids)} 個、1 エポック {len(self.loader)} step", flush=True)

    def train_loader(self) -> EpochView:
        """1 エポック分の batch。

        Returns:
            ((切り出し (B, 3, H, W) の 0〜255, 物体の番号 (B,)) を出すもの)。
        """
        return self.loader

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> FastReIDRunner:
        """公式の学習の手順。"""
        return FastReIDRunner(self, lr, weight_decay, epochs, steps_per_epoch)

    def loss(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """CircleSoftmax の交差エントロピー + triplet(公式と同じく fp16 の autocast の中で計算する)。

        Args:
            batch: (切り出し (B, 3, H, W) の 0〜255, 物体の番号 (B,))。

        Returns:
            (損失, {"loss_cls", "loss_triplet", "cls_acc"})。
        """
        x, y = (t.to(self.cfg.device, non_blocking=True) for t in batch)
        with torch.autocast("cuda", dtype=torch.float16):
            feat = self.model((x - self.mean) / self.std)  # (B, D) BNNeck の後
            logits = circle_logits(feat, self.weight, y, self.args.circle_scale, self.args.circle_margin)  # (B, K)
            l_cls = label_smooth_ce(logits, y, self.args.ce_eps)
            l_tri = hard_triplet(feat, y, self.args.triplet_margin)
        with torch.no_grad():  # 公式の cls_accuracy(倍率をかけた cos の最大が正解か)
            acc = float((torch.nn.functional.linear(nn.functional.normalize(feat.float()),
                                                    nn.functional.normalize(self.weight.float())).argmax(1) == y).float().mean())
        return l_cls + l_tri, {"loss_cls": round(float(l_cls.detach()), 4), "loss_triplet": round(float(l_tri.detach()), 4),
                               "cls_acc": round(acc, 4)}

    def crop_transform(self):
        """評価の前処理(bicubic の拡大・縮小、0〜255 の tensor)。"""
        return self.eval_tf

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """BNNeck の後の特徴(fp32)。"""
        return self.model((x - self.mean) / self.std).float()

    @torch.no_grad()
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴(BNNeck の後、fp32)。

        Args:
            names: セットの名前の並び。

        Returns:
            {セット: {"feat", "seq", "frame", "id", "cls"}}。
        """
        out = {}
        for s in names:
            d = self.index[s]
            feats = [self.model((x.to(self.cfg.device) - self.mean) / self.std).float().cpu()
                     for x in DataLoader(LabeledCrops(d["files"], None, self.eval_tf), batch_size=self.args.eval_batch,
                                         num_workers=self.args.workers)]
            out[s] = {"feat": torch.cat(feats).numpy(), **{k: d[k] for k in ("seq", "frame", "id", "cls")}}
        return out
