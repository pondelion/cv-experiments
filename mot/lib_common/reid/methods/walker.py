"""walker(README の L3): Walker(Segu ら、ECCV 2024、arXiv 2409.17221)の、物体の ID を使わない自己教師ありの学習で、
L2 と同じ切り出しの埋め込みのモデルを学習する。公式のコードは公開されていない(mattiasegu/walker は README だけ)ので、論文の
3 節・付録 A〜B・表 5 から作る。

論文に書いてあるもの:
    - 時間の見た目のグラフ: key のフレーム t と、前後 k̂ = 10 フレームの ref のフレーム。節は候補の枠の埋め込み。key・ref とも、
      基準の枠との IoU が 0.7 より大きいものを正例、0.3 未満を負例にする。基準の枠は、正解の枠がある設定(dense)では正解の枠
      (ID は使わない)。この exp の学習のセットには全部のフレームに正解の枠があるので dense の設定にする
    - 移る確率: A(i, j) = softmax_j(cos(q_i, q_j) / τ)、τ = 0.05(学習)。key の正例 → ref の全部(前向き)、ref の全部 →
      key の全部(後ろ向き)。2 歩の歩き Ā = A_fwd A_bwd
    - 集団: C(q_i) = {q_j : IoU(q_j, q_i) ≥ 0.7}(同じフレームの中)。歩きの正例は始めの節の集団 Y_i+、負例はそれ以外
    - L_cycle(式 4): Σ_i log(1 + Σ_{l∈Y+} Σ_{j∈Y−} exp(Ā(i, j) − Ā(i, l)))(QDTrack の MultiPosCrossEntropyLoss と同じ形)
    - 集団の前向きの割り当て(式 5〜8): ref の節 j の点 Σ_{i∈Y, l∈Y} A_fwd(i, j) A_bwd(j, l) の最大の節 z の集団を Z にする。
      集団の歩きで戻る確率(1/|Y|) Σ_{i∈Y} Σ_{l∈Y} Ā(i, l) が β_cycle = 0.8 以上の集団だけを使い、確率の高い集団から順に、まだ
      割り当てていない ref の集団に割り当てる(1 つの ref の集団は 1 つの key の集団にだけ)
    - L_forward(式 9〜10): Σ (A_fwd(i, j) − 1[j ∈ Z_i])²。負例は正例の 3 倍の数だけ使う
    - 全体: λ1 L_cycle + λ2 L_forward、λ1 = 1.0・λ2 = 2.0(表 5 の MOT17・DanceTrack の値)
    - 学習: batch 16、学習率 0.00025、1 エポックの warmup の後に cosine で下げる
論文に書いていないので、この exp で決めたもの(README にも書く):
    - 候補の選び方: 論文の「正例 128・負例 128」と「負例は正例の 3 倍」が食い違うので、L2 と同じ QDTrack の選び方(1 フレーム
      256 個まで、正例は半分まで、負例は正例の 3 倍まで)にする(どちらの記述にも合う)
    - L_cycle は始めの節の数で平均し、L_forward は QDTrack の L2Loss の形(負例は誤差の大きいものから正例の 3 倍、平均は使った
      要素の数)で、余白(margin)は 0
    - 最適化: SGD(momentum 0.9、nesterov、weight decay 5e-4。論文の検出器 YOLOX の公式の既定)、warmup は 0 から直線、
      cosine は 0 まで
    - モデル・データ拡張・ref のフレームの選び方・key のフレームは L2 と同じ(検出器は固定。検出器の損失はない)
形の記号: P = key の正例の数、Nk = key の選んだ全部の数、R = ref の選んだ全部の数、D = 埋め込みの次元(256)。
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mot.lib_common.reid.methods.base import MethodDefaults
from mot.lib_common.reid.methods.qdtrack import QuasiDenseMethod, QuasiDenseRunner
from mot.lib_common.reid.proposals import box_iou
from mot.lib_common.reid.quasi_dense import PairArgs, l2_aux, multi_pos_ce


class Walker(QuasiDenseMethod):
    """Walker の ID なしの学習(時間の見た目のグラフの上の歩き)。"""

    pair_args = PairArgs(pos_iou=0.7, neg_iou=0.3)  # 論文の α1・α2(正例は 0.7 より大きい。0.7 ちょうどの差は無視できる)

    @dataclass
    class Args:
        """方式の値(論文の値と、この exp で決めた値。モジュールの説明を参照)。

        Attributes:
            batch_size: 1 回の更新の組の数。
            tau: 移る確率の温度。
            beta_cycle: 使う集団の、歩きで戻る確率の下限。
            cluster_iou: 集団の IoU の下限。
            lambda_cycle・lambda_forward: 損失の重み。
            momentum: SGD の momentum。
            warmup_frac: warmup の長さ(全部の更新の回数に対する割合。論文は 12 エポックのうち 1 エポック)。
            chunk: 1 回に GPU に通す切り出しの数(結果は変わらない)。
            eval_batch: 評価の batch の大きさ。
            workers: 読み込みの並列の数。
            train_boxes: 学習の候補の枠。"det" = 保存した検出(予測の枠)+ 正解の枠、"gt" = 正解の枠だけ。
        """
        batch_size: int = 16
        tau: float = 0.05
        beta_cycle: float = 0.8
        cluster_iou: float = 0.7
        lambda_cycle: float = 1.0
        lambda_forward: float = 2.0
        momentum: float = 0.9
        warmup_frac: float = 1 / 12
        chunk: int = 64
        eval_batch: int = 256
        workers: int = 6
        train_boxes: str = "det"

    # 長さ: 論文の DanceTrack の 12 エポックを、1 本 3 時間の上限(README)に合わせて 3 エポック(0.25 倍)にする(1 エポック約
    # 1,200 回 × 2.6〜3.4 秒、GPU を分け合った状態の実測)。warmup も同じ割合(全体の 1/12)
    defaults = MethodDefaults(optimizer="sgd", lr=0.00025, weight_decay=5e-4, warmup=0, epochs=3, patience=10**9)

    def key_rows(self, key: dict) -> int:
        """key は選んだ全部(正例と負例)の埋め込みを使う。"""
        return len(key["boxes"])

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> QuasiDenseRunner:
        """SGD(nesterov)+ 直線の warmup(全体の 1/12)+ cosine(step ごと)。"""
        a = self.args
        opt = torch.optim.SGD([p for p in self.parameters() if p.requires_grad], lr=lr, momentum=a.momentum,
                              nesterov=True, weight_decay=weight_decay)
        total = epochs * steps_per_epoch
        warm = int(a.warmup_frac * total)

        def lr_at(it: int, epoch: int) -> float:
            if it < warm:
                return it / warm
            return 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))

        return QuasiDenseRunner(self, opt, lr_at, 0.0, a.chunk)

    def pair_loss(self, key: dict, ref: dict, ek: torch.Tensor, er: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """L_cycle(多数の正例の歩きの損失)+ L_forward(集団の割り当てを正解にした前向きの確率の二乗の誤差)。"""
        a, dev, P = self.args, ek.device, key["n_pos"]
        if P == 0 or len(er) == 0:
            return (ek.sum() + er.sum()) * 0, {"loss_cycle": 0.0, "loss_forward": 0.0, "valid_clusters": 0.0}
        q, r = F.normalize(ek, dim=1), F.normalize(er, dim=1)
        a_fwd = torch.softmax(q[:P] @ r.t() / a.tau, dim=1)  # (P, R) key の正例 → ref の全部
        a_bwd = torch.softmax(r @ q.t() / a.tau, dim=1)  # (R, Nk) ref の全部 → key の全部
        walk = a_fwd @ a_bwd  # (P, Nk)
        kc = torch.as_tensor(box_iou(key["boxes"], key["boxes"]) >= a.cluster_iou, device=dev)  # (Nk, Nk) 集団
        rc = torch.as_tensor(box_iou(ref["boxes"], ref["boxes"]) >= a.cluster_iou, device=dev)  # (R, R)
        y = kc[:P].float()  # (P, Nk) 始めの節の集団 = 歩きの正例
        l_cycle = multi_pos_ce(walk, y, torch.ones(P, device=dev), float(P))
        # 集団ごとの前向きの割り当て(勾配を流さない。正解を作るだけ)
        with torch.no_grad():
            clusters = {}
            for i in range(P):
                members = tuple(torch.nonzero(kc[i]).flatten().tolist())
                clusters.setdefault(members, None)
            scored = []
            for members in clusters:
                m = torch.tensor(members, device=dev)
                starts = m[m < P]  # 始めの節は正例だけ
                p_cycle = float(walk[starts][:, m].sum() / len(m))
                score = (a_fwd[starts].sum(0) * a_bwd[:, m].sum(1)) / len(m)  # (R,) ref の節ごとの点
                scored.append((p_cycle, starts, score))
            target = torch.zeros_like(a_fwd)
            rows = torch.zeros(P, dtype=torch.bool, device=dev)
            taken = torch.zeros(len(er), dtype=torch.bool, device=dev)
            for p_cycle, starts, score in sorted(scored, key=lambda s: -s[0]):
                if p_cycle < a.beta_cycle:
                    break
                score = score.masked_fill(taken, -1.0)
                if bool((score < 0).all()):
                    continue
                z = int(score.argmax())
                cluster = rc[z]
                taken |= cluster
                target[starts] = cluster.float()
                rows[starts] = True
        if rows.any():
            l_fwd = l2_aux(a_fwd[rows], target[rows], neg_pos_ub=3, pos_margin=0.0, neg_margin=0.0, hard_mining=True)
        else:
            l_fwd = a_fwd.sum() * 0
        loss = a.lambda_cycle * l_cycle + a.lambda_forward * l_fwd
        return loss, {"loss_cycle": float(l_cycle.detach()), "loss_forward": float(l_fwd.detach()),
                      "valid_clusters": float(rows.sum())}
