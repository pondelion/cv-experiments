"""cluster_contrast(README の L6): Cluster Contrast(Dai ら ACCV 2022。公式 alibaba/cluster-contrast-reid の
examples/cluster_contrast_train_usl.py と run_code.sh)を、公式の手順どおりに **ID の正解を使わずに** 学習する。

    - モデル: ResNet-50(torchvision の ImageNet の重み = timm の resnet50.tv_in1k、最後の段の stride 1)+ GeM(p を学習、初期値 3)
      + BN(bias は学習しない)。出力は L2 で正規化した 2,048 次元(学習・評価とも)
    - エポックごと: 学習の全部の切り出しを評価の変換(bicubic の拡大・縮小だけ)で特徴にし、k-reciprocal の Jaccard の距離
      (k1 30・k2 6。jaccard.py)を DBSCAN(eps 0.6・min_samples 4、距離は前もって計算したもの)で集団に分け、集団を仮の ID にする
      (どの集団にも入らない切り出しはそのエポックでは使わない)。集団ごとの特徴の平均を正規化してメモリの初期値にする
    - 損失: 正規化した特徴と、全部の集団のメモリの内積 ÷ 温度 0.05 の交差エントロピー。逆伝播のときに、batch の切り出しごとに
      その集団のメモリを momentum 0.1 で更新して正規化する(公式の CM。use_hard なし)
    - batch: 256 枚。仮の ID を無作為に並べ、ID ごとに 1 枚 + 同じ ID の別の 15 枚(足りなければ重複あり)
      (公式の RandomMultipleGallerySamplerNoCam。この exp のデータにはカメラの区別がないので --no-cam の形)
    - データ拡張: bicubic で 256 × 128 → 左右の反転(0.5)→ 10 画素の黒の余白をつけて切り取る → 正規化 → ランダムな消去
      (確率 0.5、面積 2〜40%、縦横比 0.3〜3.3、ImageNet の平均の値で埋める。公式の transforms.RandomErasing)
    - 最適化: Adam(lr 3.5e-4・weight decay 5e-4)、step_size エポックごとに 0.1 倍、1 エポック = iters 回の更新。fp32
    - 学習の長さ: 公式(50 エポック・20 エポックごと)を、この exp の 1 本 3 時間の上限に合わせて 0.22 倍(11 エポック・4 エポックごと)
この exp で決めたこと: 1 エポックの更新の回数は、公式が大きいデータ(MSMT17・VeRi-776)に使う 400 にした(Market-1501 は 200)。
形の記号: B = batch の切り出しの数、N = 学習の切り出しの数、C = 集団の数、D = 特徴の次元(2048)。
"""
import math
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.crops import load_index
from mot.lib_common.reid.jaccard import jaccard_distance
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod, StepRunner
from mot.lib_common.reid.models.sbs import GeM

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class RandomErasingZhong:
    """ランダムな消去(Zhong ら。公式の clustercontrast/utils/data/transforms.RandomErasing と同じ手順)。

    Args:
        probability: 消す確率。
        sl・sh: 消す面積の割合の下限・上限。
        r1: 縦横比の下限(上限は 1 / r1)。
        mean: 埋める値(チャネルごと)。
    """

    def __init__(self, probability: float = 0.5, sl: float = 0.02, sh: float = 0.4, r1: float = 0.3, mean=(0.4914, 0.4822, 0.4465)):
        self.probability, self.sl, self.sh, self.r1, self.mean = probability, sl, sh, r1, mean

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.uniform(0, 1) >= self.probability:
            return img
        for _ in range(100):
            area = img.shape[1] * img.shape[2]
            target = random.uniform(self.sl, self.sh) * area
            aspect = random.uniform(self.r1, 1 / self.r1)
            h, w = int(round(math.sqrt(target * aspect))), int(round(math.sqrt(target / aspect)))
            if w < img.shape[2] and h < img.shape[1]:
                x1, y1 = random.randint(0, img.shape[1] - h), random.randint(0, img.shape[2] - w)
                for c in range(img.shape[0]):
                    img[c, x1:x1 + h, y1:y1 + w] = self.mean[c]
                return img
        return img


class NoCamSampler:
    """公式の RandomMultipleGallerySamplerNoCam: ID を無作為に並べ、ID ごとに 1 枚 + 同じ ID の別の num_instances - 1 枚。

    Args:
        labels: 切り出しごとの仮の ID (M,)。
        num_instances: 1 ID あたりの数。
        seed: 乱数の種(torch・random・numpy の専用の乱数。公式はグローバルの乱数)。
    """

    def __init__(self, labels: np.ndarray, num_instances: int, seed: int):
        self.k = num_instances
        self.pid_index: dict[int, list[int]] = {}
        for i, p in enumerate(labels.tolist()):
            if p >= 0:
                self.pid_index.setdefault(p, []).append(i)
        self.pids = list(self.pid_index)
        self.g, self.py, self.np = torch.Generator().manual_seed(seed), random.Random(seed), np.random.RandomState(seed)

    def __len__(self) -> int:
        return len(self.pids) * self.k

    def __iter__(self) -> Iterator[int]:
        ret = []
        for kid in torch.randperm(len(self.pids), generator=self.g).tolist():
            index = self.pid_index[self.pids[kid]]
            i = self.py.choice(index)
            ret.append(i)
            sel = [j for j, v in enumerate(index) if v != i]  # 公式の No_index
            if not sel:
                continue
            ind = self.np.choice(sel, size=self.k - 1, replace=len(sel) < self.k)
            ret.extend(index[kk] for kk in ind)
        return iter(ret)


class _CM(torch.autograd.Function):
    """メモリとの内積。逆伝播のときに、batch の順にメモリを momentum で更新して正規化する(公式の CM)。"""

    @staticmethod
    def forward(ctx, inputs, targets, features, momentum):
        ctx.features, ctx.momentum = features, momentum
        ctx.save_for_backward(inputs, targets)
        return inputs.mm(features.t())

    @staticmethod
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors
        grad = grad_outputs.mm(ctx.features) if ctx.needs_input_grad[0] else None
        for x, y in zip(inputs, targets):
            ctx.features[y] = ctx.momentum * ctx.features[y] + (1.0 - ctx.momentum) * x
            ctx.features[y] /= ctx.features[y].norm()
        return grad, None, None, None


class ReIDResNet(nn.Module):
    """公式の models.resnet.ResNet(num_features=0・norm=True・dropout=0・num_classes=0・pooling_type='gem')。"""

    def __init__(self):
        super().__init__()
        r = timm.create_model("resnet50.tv_in1k", pretrained=True)
        r.layer4[0].conv2.stride = (1, 1)
        r.layer4[0].downsample[0].stride = (1, 1)
        self.base = nn.Sequential(r.conv1, r.bn1, r.act1, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.gap = GeM()
        self.feat_bn = nn.BatchNorm1d(2048)
        self.feat_bn.bias.requires_grad_(False)
        nn.init.constant_(self.feat_bn.weight, 1)
        nn.init.constant_(self.feat_bn.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """L2 で正規化した特徴 (B, 2048)。"""
        return F.normalize(self.feat_bn(self.gap(self.base(x))))


class Crops(Dataset):
    """切り出しを読み、変換する(仮の ID があれば組にする)。"""

    def __init__(self, files: list[str], labels: np.ndarray | None, transform):
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        x = self.transform(Image.open(self.files[i]).convert("RGB"))
        return x if self.labels is None else (x, int(self.labels[i]))


class ClusterEpochs:
    """1 エポック分の batch。反復の始めに集団分けをし直す(公式は各エポックの始めに擬似ラベルを作る)。

    Args:
        m: 方式(ClusterContrast)。
    """

    def __init__(self, m: "ClusterContrast"):
        self.m = m

    def __len__(self) -> int:
        return self.m.args.iters

    def __iter__(self) -> Iterator:
        loader = self.m.recluster()
        it = iter(loader)
        for _ in range(self.m.args.iters):
            try:
                b = next(it)
            except StopIteration:  # 公式の IterLoader: 足りなくなったら並べ直して続ける
                it = iter(loader)
                b = next(it)
            yield b


class ClusterContrastRunner(StepRunner):
    """公式の 1 回の更新(fp32)と、エポックごとの StepLR。"""

    def __init__(self, m: "ClusterContrast", lr: float, weight_decay: float):
        self.m = m
        params = [{"params": [p]} for p in m.model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        self.sched = torch.optim.lr_scheduler.StepLR(self.opt, step_size=m.args.step_size, gamma=0.1)

    def step(self, batch, it: int) -> tuple[float, dict]:
        """1 回の更新(公式の ClusterContrastTrainer.train の 1 回)。"""
        x, y = (t.to(self.m.cfg.device, non_blocking=True) for t in batch)
        f = F.normalize(self.m.model(x), dim=1)  # 公式の ClusterMemory.forward も正規化してから内積をとる
        loss = F.cross_entropy(_CM.apply(f, y, self.m.memory, self.m.args.momentum) / self.m.args.temp, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.detach()), {"clusters": int(self.m.memory.shape[0])}

    def end_epoch(self, epoch: int, it: int) -> None:
        """StepLR を進める(公式はエポックの終わりに lr_scheduler.step())。"""
        self.sched.step()

    def lr(self) -> float:
        """今の学習率。"""
        return self.opt.param_groups[0]["lr"]


class ClusterContrast(ReIDMethod):
    """Cluster Contrast(ID の正解を使わない)。"""

    @dataclass
    class Args:
        """方式の値(既定は公式の run_code.sh・引数の既定)。

        Attributes:
            size: 入力の (縦, 横)。
            batch_size: batch の大きさ。
            num_instances: 1 ID あたりの数。
            iters: 1 エポックの更新の回数。
            eps: DBSCAN の近傍の半径。
            k1・k2: Jaccard の距離の近傍の数。
            momentum: メモリの更新の momentum。
            temp: 温度。
            step_size: 学習率を 0.1 倍にするエポックの間隔。
            eval_batch: 特徴を作るときの batch の大きさ。
            workers: 読み込みの並列の数。
        """
        size: tuple[int, int] = (256, 128)
        batch_size: int = 256
        num_instances: int = 16
        iters: int = 400
        eps: float = 0.6
        k1: int = 30
        k2: int = 6
        momentum: float = 0.1
        temp: float = 0.05
        step_size: int = 4  # 公式 20 エポック(50 エポックの 2/5)を、エポックの数に合わせて 0.22 倍
        eval_batch: int = 256
        workers: int = 8

    # 公式の Adam(lr 3.5e-4・weight decay 5e-4)。エポックは公式 50 の 0.22 倍(1 本 3 時間の上限。1 エポック = 特徴 17.7 万枚
    # (1,320 枚/秒で 2.2 分)+ Jaccard の距離(CPU で約 9 分)+ 更新 400 回(約 4 分の見込み)= 約 16 分)
    defaults = MethodDefaults(optimizer="adam", lr=3.5e-4, weight_decay=5e-4, warmup=0, epochs=11, patience=10**9)

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        a = self.args
        crops = lambda s, st: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{st}_orig")  # noqa: E731
        self.files = [f for s in ev.TRAIN_SETS for f in crops(s, cfg.train_stride)["files"]]  # ID の正解は使わない
        self.index = {s: crops(s, ev.EVAL_STRIDE) for s in eval_sets}
        size = tuple(a.size)
        norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.train_tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.RandomHorizontalFlip(p=0.5),
                                   T.Pad(10), T.RandomCrop(size), T.ToTensor(), norm,
                                   RandomErasingZhong(probability=0.5, mean=IMAGENET_MEAN)])
        self.test_tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
        self.model = ReIDResNet()
        self.register_buffer("memory", torch.zeros(0, 2048), persistent=False)
        self.epoch = 0
        self.loader = ClusterEpochs(self)
        print(f"学習の切り出し {len(self.files)} 個(ID の正解は使わない)、1 エポック {a.iters} 回の更新", flush=True)

    @torch.no_grad()
    def file_features(self, files: list[str]) -> torch.Tensor:
        """切り出しのファイルの並びを、評価の変換で特徴にする(L2 で正規化したもの、fp32、GPU。集団分けと評価で使う)。

        Args:
            files: 切り出しのパスの並び。

        Returns:
            (N, D)。
        """
        was = self.model.training
        self.model.eval()
        out = [self.model(x.to(self.cfg.device)) for x in DataLoader(Crops(files, None, self.test_tf), batch_size=self.args.eval_batch,
                                                                     num_workers=self.args.workers, pin_memory=True)]
        self.model.train(was)
        return torch.cat(out)

    def recluster(self) -> DataLoader:
        """擬似ラベルを作り直し、メモリを集団の特徴の平均で初期化して、このエポックの DataLoader を返す(公式の main_worker の前半)。

        Returns:
            (切り出し (B, 3, H, W), 仮の ID (B,)) を出す DataLoader。
        """
        from sklearn.cluster import DBSCAN  # 公式と同じく scikit-learn の DBSCAN

        a, t0 = self.args, time.time()
        feats = self.file_features(self.files)  # (N, D)
        dist = jaccard_distance(feats, k1=a.k1, k2=a.k2, max_dist=a.eps)  # DBSCAN が使う半径の中の組だけ持つ
        labels = DBSCAN(eps=a.eps, min_samples=4, metric="precomputed", n_jobs=-1).fit_predict(dist)
        num = len(set(labels.tolist())) - (1 if -1 in labels else 0)
        centers = torch.stack([feats[torch.from_numpy(labels == c).to(feats.device)].mean(0) for c in range(num)])  # 集団の番号の順
        self.memory = F.normalize(centers, dim=1)
        keep = labels != -1
        files = [f for f, k in zip(self.files, keep) if k]
        lab = labels[keep]
        self.epoch += 1
        print(f"エポック {self.epoch}: 集団 {num} 個、使う切り出し {len(files)} / {len(self.files)} 個、{time.time() - t0:.0f} 秒", flush=True)
        return DataLoader(Crops(files, lab, self.train_tf), batch_size=a.batch_size,
                          sampler=NoCamSampler(lab, a.num_instances, self.cfg.seed + self.epoch),
                          num_workers=a.workers, pin_memory=True, drop_last=True)

    def train_loader(self) -> ClusterEpochs:
        """1 エポック分の batch(反復の始めに集団分けをし直す)。"""
        return self.loader

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> ClusterContrastRunner:
        """公式の手順。"""
        return ClusterContrastRunner(self, lr, weight_decay)

    def loss(self, batch):
        """使わない(学習は ClusterContrastRunner が行う)。"""
        raise NotImplementedError

    def crop_transform(self):
        """評価の前処理(bicubic の拡大・縮小、ImageNet の正規化)。"""
        return self.test_tf

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """L2 で正規化した特徴。"""
        return self.model(x)

    @torch.no_grad()
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴(L2 で正規化したもの)。

        Args:
            names: セットの名前の並び。

        Returns:
            {セット: {"feat", "seq", "frame", "id", "cls"}}。
        """
        return {s: {"feat": self.file_features(self.index[s]["files"]).cpu().numpy(),
                    **{k: self.index[s][k] for k in ("seq", "frame", "id", "cls")}} for s in names}
