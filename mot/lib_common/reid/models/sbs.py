"""FastReID の SBS(`configs/Base-SBS.yml`。BoT-SORT・Deep OC-SORT・TrackTrack が使う ReID のモデル)の作りを自作したもの。

公式の設定(Base-bagtricks.yml + Base-SBS.yml、backbone は R50)と同じ作り:
    - backbone: ResNet-50(torchvision の ImageNet の重み = timm の resnet50.tv_in1k)。最後の段(layer4)の stride を 1 にする
    - non-local のブロック: layer2 の最後の 2 つ・layer3 の最後の 3 つのブロックの後に入れる(公式の nl_layers_per_stage
      [0, 2, 3, 0])。中の次元は公式のコードと同じ 1(reduc_ratio // reduc_ratio)。出力の BN は 0 で初期化(学習の前は恒等)
    - pooling: GeM(p は学習する。初期値 3)
    - head: BNNeck(BatchNorm1d、bias は学習しない)。特徴は BN の後(NECK_FEAT: after)
    - 入力: 384 × 128
    - stem の max pooling: 公式は余白なし・端は切り上げ(MaxPool2d(3, 2, ceil_mode=True))。official_maxpool=False(L0b で使った形)は
      timm の resnet50 のまま(余白 1)。出力の大きさは同じで、端の値だけが違う
損失(ID の分類・triplet など)は学習のしかた(L)ごとに別に付ける。
形の記号: B = 切り出しの数、C = チャネル、H・W = 特徴の縦・横、N = H × W、D = 特徴の次元(2048)。
"""
import timm
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

CROP_SIZE = (384, 128)  # 公式の INPUT.SIZE_TRAIN・SIZE_TEST


class NonLocal(nn.Module):
    """non-local のブロック(Wang ら 2018。公式の fastreid/layers/non_local.py と同じ計算)。

    Args:
        channels: 入力のチャネルの数(C)。
        inter: 中の次元(公式は 1)。
    """

    def __init__(self, channels: int, inter: int = 1):
        super().__init__()
        self.g = nn.Conv2d(channels, inter, 1)
        self.theta = nn.Conv2d(channels, inter, 1)
        self.phi = nn.Conv2d(channels, inter, 1)
        self.w = nn.Sequential(nn.Conv2d(inter, channels, 1), nn.BatchNorm2d(channels))
        nn.init.zeros_(self.w[1].weight)
        nn.init.zeros_(self.w[1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """全部の位置どうしの関係で特徴を足す。

        Args:
            x: 特徴 (B, C, H, W)。

        Returns:
            特徴 (B, C, H, W)。
        """
        h = x.shape[2]
        g = rearrange(self.g(x), "b c h w -> b (h w) c")  # (B, C', H, W) -> (B, N, C')
        t = rearrange(self.theta(x), "b c h w -> b (h w) c")  # (B, N, C')
        p = rearrange(self.phi(x), "b c h w -> b c (h w)")  # (B, C', N)
        f = t @ p / p.shape[-1]  # (B, N, N) 公式と同じく位置の数で割る(softmax ではない)
        y = rearrange(f @ g, "b (h w) c -> b c h w", h=h)  # (B, N, C') -> (B, C', H, W)
        return x + self.w(y)


class GeM(nn.Module):
    """GeM の pooling(p を学習する。公式の GeneralizedMeanPoolingP)。

    Args:
        p: p の初期値。
        eps: 0 に近い値を切る下限。
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """位置について p 乗の平均の 1/p 乗を取る。

        Args:
            x: 特徴 (B, C, H, W)。

        Returns:
            特徴 (B, C)。
        """
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p), 1).pow(1.0 / self.p).flatten(1)


def _with_nonlocal(layer: nn.Sequential, channels: int, n: int) -> nn.Sequential:
    """段の最後の n 個のブロックの後に non-local のブロックを入れる。

    Args:
        layer: ResNet の段(ブロックの並び)。
        channels: その段の出力のチャネルの数。
        n: 入れる数。

    Returns:
        non-local を入れた段。
    """
    blocks = []
    for i, b in enumerate(layer):
        blocks.append(b)
        if i >= len(layer) - n:
            blocks.append(NonLocal(channels))
    return nn.Sequential(*blocks)


class SBS(nn.Module):
    """SBS(R50)の作りの ReID のモデル。

    Args:
        pretrained: ImageNet の重みから始める。
        official_maxpool: stem の max pooling を公式の形(余白なし・端は切り上げ)にする。L0b は False で学習した。
    """

    crop_size = CROP_SIZE

    def __init__(self, pretrained: bool = True, official_maxpool: bool = False):
        super().__init__()
        r = timm.create_model("resnet50.tv_in1k", pretrained=pretrained)
        r.layer4[0].conv2.stride = (1, 1)  # 最後の段の stride を 1 に(公式の LAST_STRIDE: 1)
        r.layer4[0].downsample[0].stride = (1, 1)
        pool = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True) if official_maxpool else r.maxpool
        self.stem = nn.Sequential(r.conv1, r.bn1, r.act1, pool)
        self.layers = nn.Sequential(r.layer1, _with_nonlocal(r.layer2, 512, 2), _with_nonlocal(r.layer3, 1024, 3), r.layer4)
        self.pool = GeM()
        self.neck = nn.BatchNorm1d(2048)
        self.neck.bias.requires_grad_(False)  # 公式の BNNeck と同じく bias は学習しない
        self.dim = 2048

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """特徴を出す。

        Args:
            x: 切り出し (B, 3, 384, 128)(ImageNet の平均・標準偏差で正規化したもの)。

        Returns:
            BNNeck の後の特徴 (B, D)。
        """
        return self.neck(self.pool(self.layers(self.stem(x))))
