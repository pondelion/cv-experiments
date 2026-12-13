"""path_consistency(README の L8): Path Consistency(Lu ら CVPR 2024、公式 amazon-science/path-consistency)の学習。

ID の正解を使わない。部品(モデル・切り出し・損失)は reid/path_consistency.py。公式の学習の手順(train.py・utils/data_tools.py):
    - 1 回の更新 = 1 本の動画から一様に選んだ 48 フレームの clip(batch 1。動画は一様に選び、始まりのフレームも一様)。clip の
      全部の検出の切り出しと、DA の切り出しを 1 回の順伝播に通す
    - 損失 = PCL + TCL + mreg + 0.5 × DA。Adam(lr 1e-4、weight decay 0)、学習率は一定。逆伝播の後、更新の前に null の距離の値を
      0 以上に切る
    - 1 エポックの更新の数 = 動画のフレームの数の合計 ÷ 64(公式の TrainDataLoader)
    - 学習の前の準備(公式の script/preprocess_mot17.py): 検出から小さすぎる枠を除き、動きの追跡(ByteTrack、公式の既定の値)で
      仮の軌跡を作り、フレームの検出ごとの近い順を求める
この exp の決まりで公式と違うもの(README にも書く):
    - 学習の枠(Args.train_boxes): 公式の MOT17 は Tracktor で直した公開の検出。この exp は 2 通りを学習する。"det" は exp00003 の
      保存した検出の確信度 0.1 超(ByteTrack の公式の確信度の低い検出の下限。この exp の追跡の手法が使う検出の全部)、"gt" は正解の
      枠(確信度 1。ID は使わない)。KITTI MOTS は人と車を別々の動画として扱う(追跡もクラスごと)
    - 学習の動画: 3 データセットの train の役のセット(公式は MOT17 の train と test の全部の動画。ID の正解を使わないため)
    - 長さ: 1 本 3 時間の上限に合わせて、公式の 150 エポックを縮める(defaults.epochs。学習率は一定なので形は変わらない)
    - 最良の重みの選び方: 公式は train の動画の正解の ID で測った照合の正しさ(1〜8 フレーム離れた組)で選ぶ。この exp は同じ
      値を val の役のセットの正解の枠と ID で測って選ぶ(own_select)。共通の決まりの値(val の ReID の mAP。特徴は CNN の
      64 次元)も記録する
    - 切り出しの拡大・縮小と PCL の計算のしかた(値は同じ): reid/path_consistency.py の説明を参照
追跡(trackers/path_consistency.py)の照合の確率は window_alignment で出す(フレームの中の self-attention の後の特徴はフレームごとに
決まるので、動画のフレームごとに 1 回だけ計算し、窓ごとには照合の点だけを計算する。公式の、窓ごとに全部を通す計算と同じ値)。
形の記号: T = clip のフレームの数、N = フレームの検出の数、D = 特徴の次元。
"""
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mot.lib_common.reid import evaluate as ev
from mot.lib_common.reid import path_consistency as pc
from mot.lib_common.reid.crops import load_index
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod, StepRunner
from mot.lib_common.reid.proposals import load_frame_gt, load_proposals
from mot.lib_common.sets import load_sequences
from mot.lib_common.trackers.bytetrack import ByteTrackConfig, ByteTracker

OWN_GAP, OWN_STRIDE = 8, 24  # own_select: 1〜8 フレーム離れた組、始まりのフレームは 24 フレームおき(評価の時間を抑えるため)

def read_rgb(path) -> np.ndarray:
    """画像を RGB の uint8 (H, W, 3) で読む。"""
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def model_inputs(boxes: np.ndarray, scores: np.ndarray, H: int, W: int, min_score: float) -> np.ndarray:
    """モデルに入れる検出の印(確信度 > min_score で、小さすぎない枠)。

    Args:
        boxes: (N, 4) の (左上の x, 左上の y, 幅, 高さ)。
        scores: (N,)。
        H・W: 画像の大きさ。
        min_score: 確信度の下限。

    Returns:
        (N,) の bool。
    """
    return np.array([s > min_score and pc.keep_box(b, H, W) for b, s in zip(boxes, scores)], bool).reshape(-1)


def naive_paths(dets: list[np.ndarray], person: bool) -> list[dict]:
    """動きの追跡(ByteTrack、公式の既定の値)で仮の軌跡を作る(公式の compute_naive_path・byte_track.track_one_video)。

    Args:
        dets: フレームごとの (n, 5) の (左上の x, 左上の y, 幅, 高さ, 確信度)。
        person: 人なら True(公式の、横長(幅 ÷ 高さ > 1.6)の枠を除く決まりを使う。車には使わない)。

    Returns:
        [{フレーム: 検出の番号}]。
    """
    tracker = ByteTracker(ByteTrackConfig(), fps=30.0)  # 公式は動画の fps によらず 30(frame_rate の既定)
    paths: dict[int, dict] = {}
    for t, d in enumerate(dets):
        for tr in tracker.update(d[:, :4], d[:, 4], [{"bid": j} for j in range(len(d))]):
            w, h = d[tr.extra["bid"], 2:4]  # 公式は照合した検出の枠で、面積と縦横比を見る
            if w * h > 100 and not (person and w / h > 1.6):
                paths.setdefault(tr.track_id, {})[t] = tr.extra["bid"]
    return list(paths.values())


@dataclass
class Video:
    """学習の 1 本の動画(KITTI MOTS はクラスごとに別の動画)。"""
    name: str
    paths: list  # フレームごとの画像のパス
    H: int
    W: int
    dets: list  # フレームごとの (n, 5)
    naive: list  # 仮の軌跡
    rank: dict  # {フレーム: (n, n) の近い順}
    M: int  # 途中のフレームの候補の数


def frame_tensors(img: np.ndarray | None, d: np.ndarray, H: int, W: int, shifts: np.ndarray | None) -> tuple:
    """1 フレームの検出の入力(公式の get_input_batch の 1 フレーム分)。

    Args:
        img: 画像(検出がなければ None)。
        d: (n, 5) の検出。
        H・W: 画像の大きさ。
        shifts: DA の中心のずれ (n, 2)(None なら DA なし)。

    Returns:
        (枠と確信度 (n, 5), 切り出し (n, 3, 64, 64) の uint8, [DA の枠と確信度, DA の切り出し])。
    """
    n = len(d)
    box = np.zeros((n, 5), np.float32)
    crops = np.zeros((n, 3, pc.CROP, pc.CROP), np.uint8)
    da_box, da_crops = box.copy(), crops.copy()
    for j in range(n):
        b = d[j, :4]
        box[j] = [(b[0] + b[2] / 2) / W, (b[1] + b[3] / 2) / H, b[2] / W, b[3] / H, d[j, 4]]
        crops[j] = pc.crop_letterbox(img, b, 1).transpose(2, 0, 1)
        if shifts is not None:
            q, sb = pc.shifted_crop(pc.crop_letterbox(img, b, 2), b, H, W, shifts[j])
            da_box[j] = [sb[0] / W, sb[1] / H, sb[2] / W, sb[3] / H, d[j, 4]]
            da_crops[j] = q.transpose(2, 0, 1)
    return (box, crops) + ((da_box, da_crops) if shifts is not None else ())


class Clips(Dataset):
    """1 エポック分の clip(1 つ = 1 回の更新。乱数は (種, エポック, 番号) で決める)。

    Args:
        videos: 学習の動画。
        n: 1 エポックの clip の数。
        clip_len: clip のフレームの数。
        cs・cs_min: DA の中心のずれの範囲。
        seed: 乱数の種。
    """

    def __init__(self, videos: list[Video], n: int, clip_len: int, cs: float, cs_min: float, seed: int):
        self.videos = [v for v in videos if len(v.dets) > clip_len]  # 公式は clip より長い動画だけ(assert)
        self.n, self.clip_len, self.cs, self.cs_min, self.seed, self.epoch = n, clip_len, cs, cs_min, seed, 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng([self.seed, self.epoch, i])
        while True:  # 検出のない clip は選び直す(公式と同じ)
            v = self.videos[rng.integers(len(self.videos))]
            start = int(rng.integers(len(v.dets) - self.clip_len))
            frames = list(range(start, start + self.clip_len))
            if sum(len(v.dets[f]) for f in frames) > 0:
                break
        N = max(len(v.dets[f]) for f in frames)
        T = self.clip_len
        out = {"boxes": np.zeros((T, N, 5), np.float32), "images": np.zeros((T, N, 3, pc.CROP, pc.CROP), np.uint8),
               "nbbox": np.zeros(T, np.int64)}
        out |= {"da_" + k: np.zeros_like(x) for k, x in out.items()}
        for i, f in enumerate(frames):
            d = v.dets[f]
            n = len(d)
            if n == 0:
                continue
            s = rng.uniform(self.cs_min, self.cs, (n, 2)) * rng.choice([1, -1], (n, 2))  # 公式の Dataset._sample
            box, crops, da_box, da_crops = frame_tensors(read_rgb(v.paths[f]), d, v.H, v.W, s)
            out["boxes"][i, :n], out["images"][i, :n], out["nbbox"][i] = box, crops, n
            out["da_boxes"][i, :n], out["da_images"][i, :n], out["da_nbbox"][i] = da_box, da_crops, n
        out["samples"] = pc.pcl_samples(v.naive, frames, {f: len(v.dets[f]) for f in frames}, v.rank)
        out["frame_loc"] = {f: i for i, f in enumerate(frames)}
        out["M"] = v.M
        return out


class Epochs:
    """エポックごとに乱数を変えて Clips を回す。"""

    def __init__(self, clips: Clips, workers: int):
        self.clips, self.workers = clips, workers

    def __len__(self) -> int:
        return len(self.clips)

    def __iter__(self):
        self.clips.epoch += 1
        yield from DataLoader(self.clips, batch_size=None, shuffle=False, num_workers=self.workers, pin_memory=True,
                              persistent_workers=False, prefetch_factor=4)


class PCRunner(StepRunner):
    """公式の学習の 1 step(zero_grad → 順伝播 → 損失 → 逆伝播 → null の値を 0 以上に切る → Adam)。"""

    def __init__(self, m: "PathConsistency", lr: float, weight_decay: float):
        self.m, self.a = m, m.args
        self.opt = torch.optim.Adam(m.model.parameters(), lr=lr, weight_decay=weight_decay)

    def step(self, batch: dict, it: int) -> tuple[float, dict]:
        m, a, dev = self.m, self.a, self.m.cfg.device
        g = lambda k: torch.as_tensor(batch[k]).to(dev, non_blocking=True).unsqueeze(0)  # noqa: E731
        self.opt.zero_grad(set_to_none=True)
        prob = m.model(g("boxes"), g("images"), g("nbbox"), da=(g("da_boxes"), g("da_images"), g("da_nbbox")))
        logp = torch.log(torch.clamp(prob, min=1e-6))
        parts = {"dacl": (a.da_weight, pc.da_loss(m.model.da_score, m.model.da_pad)),
                 "pcl": (a.pcl_weight, pc.pcl_loss(logp[0], batch["samples"], batch["frame_loc"], batch["M"], a.G, a.ift, a.max_s)),
                 "tcl": (a.tcl_weight, pc.tcl_loss(prob)),
                 "mreg": (a.mreg_weight, pc.mreg_loss(prob, a.mreg_null_weight))}
        loss = sum(w * v for w, v in parts.values())
        loss.backward()
        m.model.null_offset.data.clamp_(min=0)
        self.opt.step()
        return float(loss.detach()), {k: round(float(v.detach()), 4) for k, (_, v) in parts.items()}

    def end_epoch(self, epoch: int, it: int) -> None:
        """学習率は一定(公式)。"""

    def lr(self) -> float:
        return self.opt.param_groups[0]["lr"]


class EvalCrops(Dataset):
    """評価の切り出し(元の大きさの JPEG)を 64 × 64 の黒の正方形の真ん中に置いたもの(公式の scale 1 の切り出しと同じ形)。"""

    def __init__(self, files: list[str]):
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> np.ndarray:
        img = read_rgb(self.files[i])
        h, w = img.shape[:2]
        return pc.crop_letterbox(img, np.array([0.0, 0.0, w, h]), 1).transpose(2, 0, 1)


class PathConsistency(ReIDMethod):
    """Path Consistency の学習。"""

    @dataclass
    class Args:
        """方式の値(公式の configs/mot.yaml の値と、この exp で決めた値)。

        Attributes:
            clip_len: clip のフレームの数。
            min_score: モデルに入れる検出の確信度の下限(この exp で決めた値。モジュールの説明)。
            G・ift・max_s: PCL の経路の数・途中で監督する位置の数・歩幅の上限。
            pcl_weight・tcl_weight・mreg_weight・mreg_null_weight・da_weight: 損失の重み。
            cs・cs_min: DA の中心のずれの範囲(幅・高さに対する割合)。
            frames_per_iter: 1 エポックの更新の数 = フレームの数の合計 ÷ この値(公式の TrainDataLoader の 64)。
            eval_batch・workers: 評価の batch・読み込みの並列の数。
            train_boxes: 学習の枠。"det" = 保存した検出(予測の枠。確信度 > min_score)、"gt" = 正解の枠(確信度 1。ID は使わない)。
        """
        clip_len: int = 48
        min_score: float = 0.1
        G: int = 25
        ift: int = 4
        max_s: int = 64
        pcl_weight: float = 1.0
        tcl_weight: float = 1.0
        mreg_weight: float = 1.0
        mreg_null_weight: float = 0.0
        da_weight: float = 0.5
        cs: float = 0.075
        cs_min: float = 0.025
        frames_per_iter: int = 64
        eval_batch: int = 512
        workers: int = 6
        train_boxes: str = "det"

    # 公式の 150 エポックを、1 本 3 時間の上限に合わせて 0.3 倍(1 エポック 665 回 × 約 0.30 秒 = 約 3.3 分。GPU をほかの学習と
    # 分け合った状態の実測。45 エポックで約 2.5 時間 + 評価)。学習率は一定なので、縮めるのはエポックの数だけ
    defaults = MethodDefaults(optimizer="adam", lr=1e-4, weight_decay=0.0, warmup=0, epochs=45, patience=10**9)

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__(cfg, eval_sets, rng)
        a = self.args
        self.model = pc.PathConsistencyModel(a.clip_len)
        self.index = {s: load_index(Path(cfg.out_dir) / "crops" / f"{s}_s{ev.EVAL_STRIDE}_orig") for s in eval_sets}
        self._loader = None

    def _build(self) -> None:
        """学習の動画と clip の並びを作る(学習のときだけ。追跡の段階では作らない)。"""
        a, t0 = self.args, time.time()
        videos = []
        for s in ev.TRAIN_SETS:
            if a.train_boxes == "det":
                props = load_proposals(s, Path(self.cfg.out_dir) / "cache")
            else:  # 正解の枠(確信度 1。ID は使わない)を、保存した検出と同じ形 (N, 6) にする
                assert a.train_boxes == "gt", a.train_boxes
                gt = load_frame_gt(s)
                empty = (np.zeros((0, 4), np.float32), None, np.zeros(0, np.int64))
                props = {q.name: [np.c_[b, np.ones(len(b)), c].astype(np.float32) for b, _, c in
                                  (gt.get(q.name, {}).get(t, empty) for t in range(q.num_frames))] for q in load_sequences(s)}
            classes = (0, 1) if s.startswith("kitti") else (0,)
            for seq in load_sequences(s):
                paths = seq.image_paths()
                for c in classes:
                    dets = []
                    for p in props[seq.name]:
                        p = p[p[:, 5] == c]
                        dets.append(p[model_inputs(p[:, :4], p[:, 4], seq.height, seq.width, a.min_score), :5])
                    n_box, n_frames = sum(len(d) for d in dets), sum(len(d) > 0 for d in dets)
                    M = max(1, int(math.sqrt(n_box / max(1, n_frames)) * 2))  # 公式の _default_M_gen
                    rank = {f: pc.distance_rank(d) for f, d in enumerate(dets) if len(d)}
                    videos.append(Video(f"{s}/{seq.name}/{c}", paths, seq.height, seq.width, dets, naive_paths(dets, c == 0),
                                        rank, M))
        total = sum(len(v.dets) for v in videos)
        clips = Clips(videos, math.ceil(total / a.frames_per_iter), a.clip_len, a.cs, a.cs_min, self.cfg.seed)
        self._loader = Epochs(clips, a.workers)
        print(f"学習の動画 {len(videos)} 本(clip を選ぶもの {len(clips.videos)} 本)、フレーム {total}、1 エポック {len(clips)} 回、"
              f"仮の軌跡 {sum(len(v.naive) for v in videos)} 本、準備 {time.time() - t0:.0f} 秒", flush=True)

    def train_loader(self) -> Epochs:
        if self._loader is None:
            self._build()
        return self._loader

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> PCRunner:
        return PCRunner(self, lr, weight_decay)

    def loss(self, batch):
        """使わない(学習は PCRunner が行う)。"""
        raise NotImplementedError

    @torch.no_grad()
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴(CNN の 64 次元)。"""
        out = {}
        for s in names:
            d = self.index[s]
            feats = [self.model.image_features(x.to(self.cfg.device)).float().cpu()
                     for x in DataLoader(EvalCrops(d["files"]), batch_size=self.args.eval_batch, num_workers=self.args.workers)]
            out[s] = {"feat": torch.cat(feats).numpy(), **{k: d[k] for k in ("seq", "frame", "id", "cls")}}
        return out

    def own_select(self) -> dict:
        """最良の重みを選ぶ値(公式の train.py の eval_pred の 1〜8 フレームの照合の正しさに合わせたもの)。

        val の役のセットの正解の枠を入れ、OWN_STRIDE フレームおきのフレーム t と、その 1〜8 フレーム後のフレームの組で、後の
        フレームの物体ごとに、照合の点(null を含む。null には距離の値を足す)が最も高い t の物体を選び、同じ ID なら正解とする。
        t にいない物体は数えない。データは共通の決まりと同じ 3 つ(MOT17 の歩行者・DanceTrack の歩行者・KITTI MOTS の車)。

        Returns:
            {"value": 3 つの正しさ(%)の平均, "{データ}_{クラス}": 正しさ(%)}。
        """
        null = self.model.null_add().cpu()  # (T, T)
        out = {}
        for (d, cname), s in zip(ev.SELECT, ev.VAL_SETS):
            c = 0 if cname == "pedestrian" else 1
            gt = load_frame_gt(s)
            hits = []
            for seq in load_sequences(s):
                fr, paths = gt.get(seq.name, {}), seq.image_paths()
                starts = range(0, seq.num_frames - OWN_GAP, OWN_STRIDE)
                need = sorted({t + k for t in starts for k in range(OWN_GAP + 1)})
                dets, ids = [], []
                for t in need:
                    b, i, cl = fr.get(t, (np.zeros((0, 4), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)))
                    b, i = b[cl == c], i[cl == c]
                    keep = model_inputs(b, np.ones(len(b)), seq.height, seq.width, self.args.min_score)
                    dets.append(np.c_[b[keep], np.ones(keep.sum())].astype(np.float32))
                    ids.append(i[keep])
                emb = [e.float().cpu() for e in self.frame_embeddings([paths[t] for t in need], dets, seq.height, seq.width)]
                pos = {t: j for j, t in enumerate(need)}
                for t in starts:
                    ea, ia = emb[pos[t]], ids[pos[t]]
                    for k in range(1, OWN_GAP + 1):
                        eb, ib = emb[pos[t + k]], ids[pos[t + k]]
                        both = np.isin(ib, ia)
                        if len(ia) == 0 or not both.any():
                            continue
                        score = eb[1:] @ ea.t()  # (後のフレームの物体, 1 + t の物体)。列 0 は null
                        score[:, 0] += null[0, k]
                        pred = score.argmax(1).numpy() - 1  # -1 は null
                        hits.extend(pred[j] >= 0 and ia[pred[j]] == ib[j] for j in np.nonzero(both)[0])
            out[f"{d}_{cname}"] = round(100 * float(np.mean(hits)), 2)
        out["value"] = float(np.mean([out[f"{d}_{c}"] for d, c in ev.SELECT]))
        return out

    # ------------------------------------------------------------ 追跡の段階

    @torch.no_grad()
    def frame_embeddings(self, paths: list, dets: list[np.ndarray], H: int, W: int, batch: int = 32) -> list:
        """動画のフレームごとの照合の MLP の出力(self-attention の後。先頭は null)。

        Args:
            paths: フレームごとの画像のパス。
            dets: フレームごとの (n, 5) のモデルに入れる検出。
            H・W: 画像の大きさ。
            batch: 1 回に通すフレームの数。

        Returns:
            フレームごとの (n + 1, D) の float32 の tensor(装置の上)。
        """
        dev = self.cfg.device
        loader = DataLoader(_FrameInputs(paths, dets, H, W), batch_size=None, num_workers=self.args.workers, prefetch_factor=4)
        out, buf = [], []

        def flush():
            N = max(1, max(len(b[0]) for b in buf))  # 検出のないフレームだけの batch でも 1 つは埋める(使わない印を付ける)
            boxes = torch.zeros(len(buf), 1, N, 5, device=dev)
            imgs = torch.zeros(len(buf), 1, N, 3, pc.CROP, pc.CROP, device=dev)
            nb = torch.zeros(len(buf), 1, dtype=torch.long, device=dev)
            for i, (bx, cr) in enumerate(buf):
                n = len(bx)
                boxes[i, 0, :n], imgs[i, 0, :n], nb[i, 0] = torch.as_tensor(bx), torch.as_tensor(cr).float(), n
            sa, _ = self.model.frame_features(self.model.image_features(imgs), boxes, nb)
            e = self.model.cnet(sa[:, 0])  # (B, N + 1, D)
            out.extend(e[i, :len(b[0]) + 1] for i, b in enumerate(buf))
            buf.clear()

        for item in loader:
            buf.append(item)
            if len(buf) == batch:
                flush()
        if buf:
            flush()
        return out

    @torch.no_grad()
    def window_alignment(self, emb: list, t: int) -> tuple[np.ndarray, np.ndarray] | None:
        """フレーム t で終わる窓の照合の確率(公式の compute_sliding_window_alignment と _simplify_model_outputs の後、null を除いた形)。

        Args:
            emb: frame_embeddings の返り値。
            t: 窓の最後のフレーム(0 始まり)。

        Returns:
            (fw (T, Nmax, n): 窓のフレーム i の検出 b が t の検出と同じ確率(t の中で null を含めて softmax)、
             bw (T, Nmax, n): t の検出が窓のフレーム i の検出 b と同じ確率(i の中で null を含めて softmax))。
            窓に検出がなければ None。
        """
        T = self.args.clip_len
        window = [t - T + 1 + i for i in range(T)]  # 0 より前のフレームは検出なし(公式と同じ)
        es = [emb[f] if f >= 0 else None for f in window]
        if all(e is None or len(e) == 1 for e in es):
            return None
        last = es[-1]
        n = len(last) - 1
        Nmax = max(len(e) - 1 for e in es if e is not None)
        null = self.model.null_add()  # (T, T)
        fw = np.zeros((T, Nmax, n), np.float32)
        bw = np.zeros((T, Nmax, n), np.float32)
        for i, e in enumerate(es):
            if e is None or len(e) == 1:
                continue
            k = len(e) - 1
            s = e[1:] @ last.t()  # (k, n + 1) 窓の i の検出 → t の物体
            s[:, 0] += null[i, T - 1]
            fw[i, :k] = torch.softmax(s, -1)[:, 1:].cpu().numpy()
            s = last[1:] @ e.t()  # (n, k + 1) t の検出 → 窓の i の物体
            s[:, 0] += null[T - 1, i]
            bw[i, :k] = torch.softmax(s, -1)[:, 1:].t().cpu().numpy()
        return fw, bw


class _FrameInputs(Dataset):
    """追跡の段階のフレームごとの入力(枠と確信度、切り出し)。"""

    def __init__(self, paths: list, dets: list[np.ndarray], H: int, W: int):
        self.paths, self.dets, self.H, self.W = paths, dets, H, W

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple:
        d = self.dets[i]
        if len(d) == 0:
            return np.zeros((0, 5), np.float32), np.zeros((0, 3, pc.CROP, pc.CROP), np.uint8)
        return frame_tensors(read_rgb(self.paths[i]), d, self.H, self.W, None)
