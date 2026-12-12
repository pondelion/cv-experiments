"""vla_reid(README の L11): VLA-ReID(Qin ら、arXiv 2607.17157。公式 holmescao/VLA-ReID)の 2 段の学習。

公式の手順(README の 5.2・5.3 と srie/tools/train_srie_episode.py):
    - 段階 1: FastReID の AGW(models/agw.py)を、ID の分類(ラベルの平滑化 0.1)+ triplet(マージン 0 = soft margin、
      重み付きの例の選び方)で学習する。Adam(lr 0.0014、weight decay 5e-4)、batch 256(1 物体 4 枚)、warmup 1,000 回
      (0.1 倍から直線)、エポック 40・90 で lr を 0.1 倍、全部で 120 エポック。段階 2 はエポック 60 の重みから始める。fp32
    - 段階 2(動画の単位のエピソード): 1 つのエピソード = 1 つのフレーム。検出 = そのフレームの正解の物体の切り出し、物体 =
      同じ ID の過去の切り出し(新しい方から、5 フレーム以上空けて 8 個まで、150 フレームより古いものは使わない)を 4 個おきに
      選んで(= 1 番目と 5 番目)平均したもの。検出の特徴は勾配なしで出し、物体の側だけ encoder に勾配を流す。FCAE・CAS の後の
      類似度で、行・列の交差エントロピー(温度 0.1、列の重み 0.1)+ 0.5 × L_common(srie.py)。物体は 6 個ずつの組で損失を
      出して勾配を足し、エピソードごとに 1 回更新する。AdamW(encoder 1e-4、FCAE・CAS 1e-3、weight decay 1e-4)。BN は固定。
      680 エピソード × 3 エポック
    - 追跡: TrackTrack の見た目の項だけを、FCAE・CAS の後の類似度を照合ごとに 0〜1 にした距離に置き換える(trackers/tracktrack.py
      の set_relative)
この exp の決まりで公式と違うもの(README にも書く):
    - 公式は蜂のデータ(BEE24)向けで、切り出しの前処理(SAM3 で背景を消して向きをそろえる)・正方形の入力(384 × 384)・反転と
      ランダムな消去なし・一からの学習(ResNeSt-50)はその向けの設定。この exp は人・車なので、FastReID の AGW の既定(256 × 128、
      反転・余白をつけた切り取り・ランダムな消去、ImageNet の ResNet-50 から)にする
    - 長さ: 1 本 3 時間の上限に合わせ、段階 1 を公式と同じ割合で縮める(Args の stage1_total_epochs。lr を下げる位置と段階 2 を
      始める位置は公式と同じ割合 40/120・90/120・60/120)
    - エピソード: 公式は作ったエピソードの先頭の 800 個(動画の順)を使い、末尾の 120 個を確かめ用にした。この exp は 3 データセットの
      全部のフレームから 680 個を一様に選ぶ(先頭からだと 1 本の動画だけになるため)。確かめはほかの方式と同じ val で行う。
      切り出しは学習の切り出し(2 フレームおき)を使う
段階 1 は共通のループの最初の step の前に全部行う(共通のループのエポック = 段階 2 のエポック。CLIP-ReID と同じ形)。
形の記号: B = batch の切り出しの数、N = フレームの検出の数、T = 物体の数、D = 特徴の次元(2048)。
"""
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid.crops import load_index
from mot.lib_common.reid.identity_sampler import IdentityBatchSampler
from mot.lib_common.reid.losses.fastreid import label_smooth_ce, weighted_triplet
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod, StepRunner
from mot.lib_common.reid.methods.fastreid_sbs import PIXEL_MEAN, PIXEL_STD, EpochView, LabeledCrops, build_transforms
from mot.lib_common.reid.models.agw import AGW
from mot.lib_common.reid.srie import CAS, FCAE, common_regularizer, listwise_loss, set_scores


def choose_history(history: list[tuple[int, str]], frame: int, max_age: int, gap: int, length: int) -> list[str]:
    """物体の過去の切り出しを選ぶ(公式の build_srie_video_dataset.choose_history)。

    Args:
        history: (フレーム, 切り出しのパス) の並び(古い順)。
        frame: 今のフレーム。
        max_age: 使う古さの上限(フレーム)。
        gap: 選んだものどうしの間の下限(フレーム)。
        length: 選ぶ数の上限。

    Returns:
        新しい順のパスの並び。
    """
    out, last = [], None
    for f, path in reversed(history):
        if f >= frame or frame - f > max_age:
            continue
        if last is not None and last - f < gap:
            continue
        out.append(path)
        last = f
        if len(out) >= length:
            break
    return out


def load_crop(path: str, size: tuple[int, int]) -> np.ndarray:
    """切り出しを読み、bilinear で拡大・縮小する(公式の load_crop_rgb_255。0〜255 の RGB、(3, H, W))。"""
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != size:
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)


class VLARunner(StepRunner):
    """段階 1(最初の step の前に全部)と段階 2(エピソードごとに 1 回の更新)。

    Args:
        m: 方式。
        lr: 段階 2 の encoder の学習率。
        weight_decay: 段階 2 の weight decay。
    """

    def __init__(self, m: "VLAReID", lr: float, weight_decay: float):
        self.m, self.a = m, m.args
        self.opt = torch.optim.AdamW([{"params": list(m.model.parameters()), "lr": lr},
                                      {"params": list(m.fcae.parameters()) + list(m.cas.parameters()), "lr": self.a.srie_lr}],
                                     weight_decay=weight_decay)
        self.done_stage1 = False

    def stage1(self) -> None:
        """段階 1: AGW の ID の分類 + triplet(公式の FastReID の学習。段階 2 を始める位置まで)。"""
        m, a, dev = self.m, self.a, self.m.cfg.device
        loader = m.stage1_loader
        its = len(loader)
        total = a.stage1_total_epochs
        run = round(total * a.stage1_init_frac)
        steps = [round(total * s) for s in a.stage1_steps_frac]
        opt = torch.optim.Adam(m.model.parameters(), lr=a.stage1_lr, weight_decay=a.stage1_weight_decay)
        mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (PIXEL_MEAN, PIXEL_STD))
        m.model.train()
        t0, it = time.time(), 0
        for epoch in range(run):
            losses = []
            for x, y in loader:
                f = 0.1 ** sum(epoch >= s for s in steps)  # エポックで段階の減衰(公式の MultiStepLR)
                if it < a.stage1_warmup_iters:  # 公式の WarmupLR(直線、0.1 倍から)
                    w = it / a.stage1_warmup_iters
                    f *= a.stage1_warmup_factor * (1 - w) + w
                for g in opt.param_groups:
                    g["lr"] = a.stage1_lr * f
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                n_micro = len(x) // a.stage1_micro
                total_loss = 0.0
                for xs, ys in zip(x.split(a.stage1_micro), y.split(a.stage1_micro)):  # 公式の 8 GPU × 32 枚と同じ単位
                    feat = m.model((xs - mean) / std)
                    loss = label_smooth_ce(m.model.logits(feat), ys, a.ce_eps) + weighted_triplet(feat, ys, a.triplet_margin)
                    (loss / n_micro).backward()  # DDP の勾配の平均と同じ
                    total_loss += float(loss.detach()) / n_micro
                opt.step()
                losses.append(total_loss)
                it += 1
            print(f"段階 1 エポック {epoch + 1}/{run}(全体 {total}): 損失 {np.mean(losses):.4f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{its} 回 {time.time() - t0:.0f} 秒", flush=True)
        del opt
        torch.cuda.empty_cache()

    def step(self, batch, it: int) -> tuple[float, dict]:
        """段階 2 の 1 エピソード(公式の run_episode、train=True)。最初の step の前に段階 1 を全部行う。"""
        if not self.done_stage1:
            self.stage1()
            self.done_stage1 = True
        m, a = self.m, self.a
        m.freeze_bn()
        det = m.encode(batch["dets"], grad=False)  # (N, D) 長さ 1
        self.opt.zero_grad(set_to_none=True)
        comp, n_groups = {}, 0
        for gs in range(0, len(batch["tracklets"]), a.tracklet_batch_size):
            group = batch["tracklets"][gs:gs + a.tracklet_batch_size]
            rows = [F.normalize(m.encode(h, grad=True).mean(0, keepdim=True), dim=1)[0] for h, _ in group]
            g = torch.stack(rows)  # (T, D)
            targets = torch.tensor([t for _, t in group], device=det.device)
            s, aux = set_scores(m.fcae, m.cas, g, det)
            lw = listwise_loss(s, targets, a.temperature, a.col_weight)
            cr = common_regularizer(det, aux["Zr"], aux["B"])
            loss = lw["total"] + a.common_weight * cr["total"]
            if torch.isfinite(loss):
                loss.backward()
            for k, v in (("l_row", lw["l_row"]), ("l_col", lw["l_col"]), ("l_common", cr["total"])):
                comp[k] = comp.get(k, 0.0) + float(v.detach())
            comp["top1"] = comp.get("top1", 0.0) + float((s.argmax(1) == targets).float().mean())
            n_groups += 1
        self.opt.step()
        comp = {k: round(v / max(1, n_groups), 4) for k, v in comp.items()}
        return comp.get("l_row", 0.0), comp

    def end_epoch(self, epoch: int, it: int) -> None:
        """学習率は一定(公式の段階 2)。"""

    def lr(self) -> float:
        """今の encoder の学習率。"""
        return self.opt.param_groups[0]["lr"]


class Episodes:
    """段階 2 のエピソードの並び(公式と同じく、最初に 1 回だけ混ぜた順で毎エポック同じ順に回る)。"""

    def __init__(self, episodes: list[dict]):
        self.episodes = episodes

    def __len__(self) -> int:
        return len(self.episodes)

    def __iter__(self):
        yield from self.episodes


class VLAReID(ReIDMethod):
    """VLA-ReID の 2 段の学習。"""

    @dataclass
    class Args:
        """方式の値(公式の値と、この exp で決めた値。モジュールの説明を参照)。

        Attributes:
            batch_size・num_instances: 段階 1 の batch(1 物体あたりの切り出しの数)。
            stage1_micro: 段階 1 の 1 回に GPU に通す数(公式は 8 GPU × 32 枚。BN・損失は GPU ごとの 32 枚で計算し、勾配を平均する。
                同じ単位で 8 回に分けて勾配を足す)。
            flip_prob・padding・rea_prob: 段階 1 のデータ拡張(FastReID の Base-bagtricks の既定)。
            ce_eps: ラベルの平滑化。
            triplet_margin: triplet のマージン(0 = soft margin)。
            stage1_lr・stage1_weight_decay・stage1_warmup_iters・stage1_warmup_factor: 段階 1 の最適化。
            stage1_total_epochs: 段階 1 の学習率の変化を決める全体のエポックの数(公式 120 を縮めた値)。
            stage1_steps_frac: lr を 0.1 倍にする位置(全体に対する割合。公式 40/120・90/120)。
            stage1_init_frac: 段階 2 を始める位置(公式はエポック 60/120)。段階 1 はここまで学習する。
            episodes: 段階 2 のエピソードの数。
            history_len・history_gap・history_max_age・history_stride: 物体の過去の切り出しの選び方。
            tracklet_batch_size: 1 回に損失を出す物体の数。
            temperature・col_weight・common_weight: 段階 2 の損失。
            srie_lr: FCAE・CAS の学習率。
            eval_batch: 評価の batch の大きさ。
            workers: 読み込みの並列の数。
        """
        batch_size: int = 256
        stage1_micro: int = 32
        num_instances: int = 4
        autoaug_prob: float = 0.0
        flip_prob: float = 0.5
        padding: int = 10
        rea_prob: float = 0.5
        ce_eps: float = 0.1
        triplet_margin: float = 0.0
        stage1_lr: float = 0.0014
        stage1_weight_decay: float = 0.0005
        stage1_warmup_iters: int = 1000
        stage1_warmup_factor: float = 0.1
        # 公式の 120 を 1 本 3 時間の上限に合わせて 0.47 倍(実際に回すのは段階 2 を始める位置までの 28 エポック = 1 エポック 689 回 ×
        # 約 0.3〜0.45 秒で 1.6〜2.4 時間。段階 2 は 680 × 3 回 × 約 0.2 秒で 7 分。GPU を分け合った状態の実測)
        stage1_total_epochs: int = 56
        stage1_steps_frac: tuple[float, float] = (40 / 120, 90 / 120)
        stage1_init_frac: float = 60 / 120
        episodes: int = 680
        history_len: int = 8
        history_gap: int = 5
        history_max_age: int = 150
        history_stride: int = 4
        tracklet_batch_size: int = 6
        temperature: float = 0.1
        col_weight: float = 0.1
        common_weight: float = 0.5
        srie_lr: float = 1e-3
        eval_batch: int = 256
        workers: int = 8

    defaults = MethodDefaults(optimizer="adamw", lr=1e-4, weight_decay=1e-4, warmup=0, epochs=3, patience=10**9)

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        a = self.args
        crops = lambda s, st: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{st}_orig")  # noqa: E731
        train_index = {s: crops(s, cfg.train_stride) for s in ev.TRAIN_SETS}
        self.index = {s: crops(s, ev.EVAL_STRIDE) for s in eval_sets}
        keys = [(s, q, c, i) for s, d in train_index.items() for q, c, i in zip(d["seq"], d["cls"], d["id"])]
        ids = {k: n for n, k in enumerate(sorted(set(keys)))}
        labels = np.array([ids[k] for k in keys])
        files = [f for d in train_index.values() for f in d["files"]]
        self.size = AGW.crop_size
        loader = DataLoader(LabeledCrops(files, labels, build_transforms(True, self.size, a)),
                            batch_sampler=IdentityBatchSampler(labels, a.batch_size, a.num_instances, cfg.seed),
                            num_workers=a.workers, pin_memory=True)
        self.stage1_loader = EpochView(loader, len(files) // a.batch_size)
        self.eval_tf = build_transforms(False, self.size, a)
        self.model = AGW(len(ids), pretrained=True)
        self.fcae, self.cas = FCAE(self.model.dim), CAS(self.model.dim)
        self.register_buffer("mean", torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(PIXEL_STD).view(1, 3, 1, 1), persistent=False)
        self.episodes = Episodes(self.build_episodes(train_index, cfg.seed))
        print(f"段階 1: 切り出し {len(files)} 個、物体 {len(ids)} 個、1 エポック {len(self.stage1_loader)} 回、"
              f"{round(a.stage1_total_epochs * a.stage1_init_frac)} エポック。段階 2: エピソード {len(self.episodes)} 個", flush=True)

    def build_episodes(self, train_index: dict, seed: int) -> list[dict]:
        """全部のフレームのエピソードを作り、一様に episodes 個を選んで混ぜる。

        Args:
            train_index: {セット: 学習の切り出しの一覧}。
            seed: 乱数の種。

        Returns:
            [{"dets": 検出の切り出しのパスの並び, "tracklets": [(過去の切り出しのパスの並び, 正しい検出の番号)]}]。
        """
        a, out = self.args, []
        for s, d in train_index.items():
            by_seq: dict[str, dict[int, list[int]]] = {}
            for k, (q, f) in enumerate(zip(d["seq"], d["frame"])):
                by_seq.setdefault(str(q), {}).setdefault(int(f), []).append(k)
            for q, frames in by_seq.items():
                hist: dict[tuple, list[tuple[int, str]]] = {}
                for f in sorted(frames):
                    ks = frames[f]
                    tracklets = []
                    for j, k in enumerate(ks):
                        h = choose_history(hist.get((d["cls"][k], d["id"][k]), []), f, a.history_max_age, a.history_gap,
                                           a.history_len)[::a.history_stride]
                        if h:
                            tracklets.append((h, j))
                    if tracklets:
                        out.append({"dets": [d["files"][k] for k in ks], "tracklets": tracklets})
                    for k in ks:
                        hist.setdefault((d["cls"][k], d["id"][k]), []).append((f, d["files"][k]))
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(out), min(self.args.episodes, len(out)), replace=False)
        print(f"段階 2: エピソードの候補 {len(out)} 個から {len(chosen)} 個", flush=True)
        return [out[i] for i in chosen]

    def freeze_bn(self) -> None:
        """BN を推論の形に(公式の freeze_batch_norm・heads.eval)。"""
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()

    def encode(self, paths: list[str], grad: bool) -> torch.Tensor:
        """切り出しの特徴(長さ 1。公式の encode_paths_with_grad・no_grad)。"""
        x = torch.from_numpy(np.stack([load_crop(p, self.size) for p in paths])).to(self.cfg.device)
        with torch.set_grad_enabled(grad):
            return F.normalize(self.model((x - self.mean) / self.std), dim=1)

    def train_loader(self) -> Episodes:
        """段階 2 のエピソード(1 つ = 1 回の更新)。"""
        return self.episodes

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> VLARunner:
        """段階 1 + 段階 2。"""
        return VLARunner(self, lr, weight_decay)

    def loss(self, batch):
        """使わない(学習は VLARunner が行う)。"""
        raise NotImplementedError

    def crop_transform(self):
        """評価の前処理(bicubic で 256 × 128、0〜255)。"""
        return self.eval_tf

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """長さ 1 の特徴(BNNeck の前。FCAE・CAS は追跡の側で使う)。"""
        return F.normalize(self.model((x - self.mean) / self.std).float(), dim=1)

    def set_relative(self):
        """追跡の側の見た目の類似度の関数(trackers/tracktrack.py の TrackTrackConfig.set_relative)。"""
        dev = self.cfg.device

        @torch.no_grad()
        def score(g: np.ndarray, z: np.ndarray) -> np.ndarray:
            gt, zt = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (g, z))
            return set_scores(self.fcae, self.cas, gt, zt)[0].double().cpu().numpy()

        return score

    @torch.no_grad()
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴(長さ 1)。"""
        out = {}
        for s in names:
            d = self.index[s]
            feats = [self.features(x.to(self.cfg.device)).cpu()
                     for x in DataLoader(LabeledCrops(d["files"], None, self.eval_tf), batch_size=self.args.eval_batch,
                                         num_workers=self.args.workers)]
            out[s] = {"feat": torch.cat(feats).numpy(), **{k: d[k] for k in ("seq", "frame", "id", "cls")}}
        return out
