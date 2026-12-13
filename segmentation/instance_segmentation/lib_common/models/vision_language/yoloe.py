"""YOLOE-26-seg の方式(exp00402 の P1。論文 arXiv 2503.07465 の RepRTA と、Ultralytics の YOLOE-26 の head の作り)の自作のモデル。

自作の YOLO26-seg(yolo_seg.YOLOSeg)のクラスの部分だけを替える:
    - クラスの枝の最後の 1×1 の畳み込みは、K クラスではなく文の特徴の次元 E(512)を出す
    - 段ごとに BatchNorm をかけた画像の特徴と、L2 正規化したクラスの文の特徴の内積 × exp(学習する温度) + バイアスをロジットにする
      (公式の BNContrastiveHead。温度の初期値は −1(exp で 0.37)、バイアスは段ごとに log(5 / K / (640 / stride)²))
    - クラスの文の特徴は、固定した文の符号化器(公式は MobileCLIP2-B)の出力を、学習する小さい FFN(SwiGLU、残差。最後の層は 0 で
      初期化)に通して L2 正規化したもの(RepRTA)。学習の後は、この FFN の出力を畳み込みの重みに畳み込めるので、推論の計算は増えない
    - 学習では 1 枚の画像ごとに、写っているクラス + 無作為に選んだ学習に含まれるクラスを合わせて TEXTS_PER_IMAGE 個のクラスの名前を
      与える(公式の RandomLoadText: 1 枚あたり 80 個)。与えていないクラスのロジットは、勾配の流れない定数(確率 ≈ 0)にする
    - 意味のマスクの補助の head は使わない(公式の YOLOE-26 の seg は意味のマスクを出さない)

形の記号: B = 画像の数、A = 全部の段の位置の数、K = 全部のクラスの数、E = 文の特徴の次元、h・w = 段の縦・横
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from segmentation.instance_segmentation.lib_common.models.yolo_seg import STRIDES, Head, YOLOSeg, make_anchors

TEXTS_PER_IMAGE = 80  # 学習で 1 枚の画像に与えるクラスの名前の数(公式の RandomLoadText の max_samples)
MASKED_LOGIT = -30.0


class SwiGLUFFN(nn.Module):
    """SwiGLU の FFN(論文の RepRTA の補助の網)。

    Args:
        dim: 入出力の次元 E。
        e: 中間の次元の倍率(公式は 4。中間は e·E を 2 つに分けて掛ける)。
    """

    def __init__(self, dim: int, e: int = 4):
        super().__init__()
        self.w12 = nn.Linear(dim, e * dim)
        self.w3 = nn.Linear(e * dim // 2, dim)
        nn.init.zeros_(self.w3.weight), nn.init.zeros_(self.w3.bias)  # 残差で、最初は文の特徴をそのまま通す

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x + FFN(x)。

        Args:
            x: (..., E)。

        Returns:
            (..., E)。
        """
        a, b = self.w12(x).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * b)


class BNContrast(nn.Module):
    """BatchNorm をかけた画像の特徴と、クラスの文の特徴の内積でロジットを出す(段ごと)。

    Args:
        dim: 特徴の次元 E。
        stride: 段の stride(バイアスの初期値に使う)。
        num_texts: 学習で 1 枚に与えるクラスの数(バイアスの初期値に使う)。
    """

    def __init__(self, dim: int, stride: int, num_texts: int):
        super().__init__()
        self.norm = nn.BatchNorm2d(dim)
        self.logit_scale = nn.Parameter(torch.tensor(-1.0))
        self.bias = nn.Parameter(torch.tensor(math.log(5 / num_texts / (640 / stride) ** 2)))

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """ロジットを出す。

        Args:
            x: 画像の特徴 (B, E, h, w)。
            text: 正規化したクラスの文の特徴 (K, E)。

        Returns:
            (B, h·w, K)。
        """
        x = rearrange(self.norm(x), "b e h w -> b (h w) e")
        return x @ text.to(x.dtype).T * self.logit_scale.exp() + self.bias


class YOLOEHead(Head):
    """YOLO26-seg の head のクラスの枝を、文の特徴との内積に替えたもの。

    Args:
        widths: 段のチャンネル。
        dim: 文の特徴の次元 E。
        num_texts: 学習で 1 枚に与えるクラスの数。
    """

    def __init__(self, widths: tuple[int, ...], dim: int, num_texts: int):
        super().__init__(widths, num_texts)
        for cls in self.cls:  # 最後の 1×1 の畳み込みを、E を出すものにする(公式と同じくバイアス 0)
            cls[-1] = nn.Conv2d(cls[-1].in_channels, dim, 1)
            nn.init.zeros_(cls[-1].bias)
        self.contrast = nn.ModuleList(BNContrast(dim, s, num_texts) for s in STRIDES)

    def forward(self, feats: list[torch.Tensor], text: torch.Tensor) -> dict:
        """段ごとの出力を、全部の段の位置を並べた形にする。

        Args:
            feats: [P3, P4, P5]。
            text: 正規化したクラスの文の特徴 (K, E)。

        Returns:
            Head.forward と同じ({"logits": (B, A, K), "ltrb", "coef"})。
        """
        cat = lambda mods: torch.cat([rearrange(m(f), "b c h w -> b (h w) c") for m, f in zip(mods, feats)], dim=1)
        logits = torch.cat([c(m(f), text) for m, c, f in zip(self.cls, self.contrast, feats)], dim=1)  # (B, A, K)
        return {"logits": logits, "ltrb": cat(self.box), "coef": cat(self.coef)}


class YOLOESeg(YOLOSeg):
    """YOLOE-26-seg の方式(モジュールの説明)。

    Args:
        text: (K, E) のクラスの文の特徴(固定した文の符号化器の出力。L2 正規化済み)。
        train_ids: 学習に含まれるクラスの番号(0 始まり)。
        texts_per_image: 学習で 1 枚に与えるクラスの数。
        **kwargs: YOLOSeg の引数(num_classes は text の数にする)。
    """

    def __init__(self, text: torch.Tensor, train_ids: list[int], texts_per_image: int = TEXTS_PER_IMAGE, **kwargs):
        kwargs["num_classes"] = len(text)
        super().__init__(**kwargs)
        widths = tuple(box[0][0].in_channels for box in self.o2m.box)  # 段のチャンネル(Neck の出力)
        dim = text.shape[1]
        self.o2m = YOLOEHead(widths, dim, texts_per_image)
        self.o2o = copy.deepcopy(self.o2m)
        self.proto.semantic = None  # 意味のマスクの補助の head は使わない
        self.reprta = SwiGLUFFN(dim)
        self.register_buffer("text", text.float(), persistent=False)  # (K, E)
        in_train = torch.zeros(len(text), dtype=torch.bool)
        in_train[train_ids] = True
        self.register_buffer("in_train", in_train, persistent=False)
        self.texts_per_image = texts_per_image

    def image_vocab(self, targets: list[dict]) -> torch.Tensor:
        """学習で画像ごとに与えるクラス: 写っているクラス + 学習に含まれるクラスから無作為に足して texts_per_image 個。

        Args:
            targets: 画像ごとの {"labels": (T_i,)}。

        Returns:
            (B, K) の bool。
        """
        rows = []
        for t in targets:
            row = torch.zeros_like(self.in_train)
            row[t["labels"].long()] = True
            rest = (self.in_train & ~row).nonzero()[:, 0]
            n = max(self.texts_per_image - int(row.sum()), 0)
            row[rest[torch.randperm(len(rest), device=rest.device)[:n]]] = True
            rows.append(row)
        return torch.stack(rows)

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None) -> dict:
        """予測する(出力は YOLOSeg.forward と同じ形。semantic は None)。

        Args:
            images: (B, 3, S, S)。
            targets: 学習のとき、画像ごとの {"labels"}(与えるクラスを選ぶため)。推論では全部のクラスを与える。

        Returns:
            YOLOSeg.forward と同じ。
        """
        feats = self.neck(self.backbone(images))
        protos, _ = self.proto(feats)
        text = F.normalize(self.reprta(self.text), dim=-1)  # (K, E) RepRTA
        out = {"o2o": self.o2o([f.detach() for f in feats], text), "protos": protos, "semantic": None}
        if self.training:
            out["o2m"] = self.o2m(feats, text)
            if targets is not None:
                vocab = self.image_vocab(targets)[:, None, :]  # (B, 1, K)
                for k in ("o2o", "o2m"):
                    lg = out[k]["logits"]
                    out[k]["logits"] = torch.where(vocab, lg, torch.full_like(lg, MASKED_LOGIT))
        out["anchors"], out["strides"] = make_anchors(feats)
        return out
