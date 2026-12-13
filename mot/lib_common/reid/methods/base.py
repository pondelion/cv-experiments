"""特徴の学習のしかた(mot/exp00201 の README の L)の共通の I/F。

方式は ReIDMethod を継承し、次の 3 つだけを書く(エポックの学習のループ・最適化・学習率の変化・評価・early stop・保存は
train.py が共通で行う):
    - train_loader(): 1 エポック分の学習の batch の並び(DataLoader など。len で 1 エポックの step の数がわかるもの)
    - loss(batch): (損失, 記録する値の dict)
    - embed(names): 評価のセットの名前の並び → {セット: {"feat": (N, D), "seq", "frame", "id", "cls"}}(evaluate.evaluate の形)
方式ごとの値は方式の Args(dataclass)に既定の値を書き、学習の設定の args(dict)で上書きする。最適化の種類・学習率・
weight decay・warmup・エポックの数・early stop の patience の既定はクラスの属性 defaults で決める(学習の設定で指定しなければ既定)。
公式の学習の手順(独自の学習率の変化・AMP・層の固定など)をそのまま使う方式は make_runner で StepRunner を返す
(返さなければ train.py の共通の手順: 最適化 1 つ + step ごとの warmup と cosine)。
保存する重みは、この nn.Module の state_dict(固定する backbone などは属性に持たない)。
形の記号: N = 切り出しの数、D = 特徴の次元。
"""
from abc import ABC, abstractmethod
from collections.abc import Sized
from dataclasses import dataclass, fields
from typing import Any

import torch
from torch import nn


@dataclass
class MethodDefaults:
    """方式の最適化などの既定の値。

    Attributes:
        optimizer: "adam" / "adamw"。
        lr: 学習率。
        weight_decay: weight decay。
        warmup: warmup の step の数(学習率を 0.1 倍から 1 倍へ直線で上げる。その後は cosine で 0 へ)。
        epochs: エポックの数(early stop で先に止まることがある)。
        patience: early stop: val の値が最良を更新しなくてよいエポックの数(epochs 以上なら止めない)。
    """
    optimizer: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup: int = 0
    epochs: int = 20
    patience: int = 5


class StepRunner(ABC):
    """1 step の学習(順伝播・逆伝播・最適化・学習率の変化)とエポックの終わりの処理を、方式が自分で持つときの I/F。"""

    @abstractmethod
    def step(self, batch: Any, it: int) -> tuple[float, dict]:
        """1 step 学習する。

        Args:
            batch: train_loader が出したもの。
            it: 学習の始めからの step の番号(0 始まり)。

        Returns:
            (損失, 記録する値 {名前: 数})。
        """

    @abstractmethod
    def end_epoch(self, epoch: int, it: int) -> None:
        """エポックの終わりの処理(エポックごとの学習率の変化など)。

        Args:
            epoch: 終わったエポック(1 始まり)。
            it: ここまでの step の数。
        """

    @abstractmethod
    def lr(self) -> float:
        """今の学習率(記録用)。"""


class ReIDMethod(nn.Module, ABC):
    """特徴の学習のしかたの I/F。

    Args:
        cfg: train.ReIDTrainConfig(共通の設定。out_dir・train_stride・device・seed・args など)。
        eval_sets: 評価するセットの名前の並び(embed に渡るもの)。
        rng: 乱数。
    """

    @dataclass
    class Args:
        """方式ごとの値(継承した方式で書き直す)。"""

    defaults = MethodDefaults()

    def __init__(self, cfg, eval_sets: list[str], rng):
        super().__init__()
        self.cfg, self.eval_sets, self.rng = cfg, eval_sets, rng
        unknown = set(cfg.args) - {f.name for f in fields(self.Args)}
        assert not unknown, f"{type(self).__name__} の Args にない値: {sorted(unknown)}"
        self.args = self.Args(**cfg.args)

    def param_groups(self) -> list[dict]:
        """最適化に渡すパラメータの組(既定は学習する全部。層ごとに学習率を変える方式は書き直す)。

        Returns:
            torch.optim に渡す組の並び。
        """
        return [{"params": [p for p in self.parameters() if p.requires_grad]}]

    def make_runner(self, lr: float, weight_decay: float, epochs: int, steps_per_epoch: int) -> StepRunner | None:
        """公式の学習の手順を持つ方式は StepRunner を返す(既定は None = train.py の共通の手順)。

        Args:
            lr: 学習率(方式の既定か、設定で上書きした値)。
            weight_decay: weight decay(同上)。
            epochs: エポックの数。
            steps_per_epoch: 1 エポックの step の数。

        Returns:
            StepRunner か None。
        """
        return None

    @abstractmethod
    def train_loader(self) -> Sized:
        """1 エポック分の学習の batch の並び。

        Returns:
            batch を出す反復できるもの(len が 1 エポックの step の数)。
        """

    @abstractmethod
    def loss(self, batch: Any) -> tuple[torch.Tensor, dict]:
        """1 つの batch の損失。

        Args:
            batch: train_loader が出したもの。

        Returns:
            (損失(スカラー), 記録する値 {名前: 数})。
        """

    def crop_transform(self):
        """追跡の段階で検出の特徴を出すときの、切り出しの画像(元の大きさの PIL の RGB)→ 入力の tensor の変換(評価と同じ前処理)。

        Returns:
            PIL の画像 → (3, H, W) の変換。
        """
        raise NotImplementedError(f"{type(self).__name__} は追跡の段階の特徴に対応していない")

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """crop_transform の出力をまとめた batch から特徴を出す(評価の embed と同じ計算。呼ぶ側で eval・no_grad にする)。

        Args:
            x: (B, 3, H, W)(装置に置いたもの)。

        Returns:
            (B, D) の float32。
        """
        raise NotImplementedError(f"{type(self).__name__} は追跡の段階の特徴に対応していない")

    @abstractmethod
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴を出す(呼ぶ側で eval・no_grad にする)。

        Args:
            names: セットの名前の並び。

        Returns:
            {セット: {"feat": (N, D), "seq", "frame", "id", "cls"}}。
        """

    def own_select(self) -> dict | None:
        """方式の公式の、最良の重みの選び方の値(val で測る。呼ぶ側で eval・no_grad にする)。None なら共通の決まり(ReID の mAP)で選ぶ。

        Returns:
            None か {"value": 選ぶ値(大きいほど良い), ほかに記録する値}。
        """
        return None
