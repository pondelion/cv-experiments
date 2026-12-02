"""特徴の学習のしかた(mot/exp00201 の README の L)の共通の I/F。

方式は ReIDMethod を継承し、次の 3 つだけを書く(エポックの学習のループ・最適化・学習率の変化・評価・early stop・保存は
train.py が共通で行う):
    - train_loader(): 1 エポック分の学習の batch の並び(DataLoader など。len で 1 エポックの step の数がわかるもの)
    - loss(batch): (損失, 記録する値の dict)
    - embed(names): 評価のセットの名前の並び → {セット: {"feat": (N, D), "seq", "frame", "id", "cls"}}(evaluate.evaluate の形)
方式ごとの値は方式の Args(dataclass)に既定の値を書き、学習の設定の args(dict)で上書きする。最適化の種類・学習率・
weight decay・warmup・エポックの数の既定はクラスの属性 defaults で決める(学習の設定で指定しなければ既定)。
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
    """
    optimizer: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup: int = 0
    epochs: int = 20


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

    @abstractmethod
    def embed(self, names: list[str]) -> dict:
        """評価のセットの特徴を出す(呼ぶ側で eval・no_grad にする)。

        Args:
            names: セットの名前の並び。

        Returns:
            {セット: {"feat": (N, D), "seq", "frame", "id", "cls"}}。
        """
