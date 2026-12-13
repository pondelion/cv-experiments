"""YOLO-World の seg の方式(exp00402 の P5。論文 arXiv 2401.17270 と公式のコード AILab-CVC/YOLO-World の
configs/segmentation/yolo_world_seg_l_dual_vlpan_..._allmodules_finetune_lvis.py)の自作のモデル。

土台は P1 と同じ自作の YOLO26-seg(yolo_seg.YOLOSeg)にし、文の特徴の取り込み方だけを公式の YOLO-World にする:
    - 首の部分(RepVL-PAN): PAN の 4 つの C3k2 の最後に、文の特徴で画像の特徴に重みをかける部品(Max-Sigmoid attention)を足す
      (公式の MaxSigmoidCSPLayerWithTwoConv)。上から下の経路の後で、3 段の画像の特徴を 3×3 に max pool したもの(27 個)に
      文の特徴が attention して文の特徴を直し(公式の ImagePoolingAttentionModule)、直した文の特徴を下から上の経路で使う
    - 分類: クラスの枝の最後の 1×1 の畳み込みは文の特徴の次元 E(512)を出し、L2 正規化した画像の特徴と文の特徴の内積 ×
      exp(学習する温度) + バイアスをロジットにする(公式の ContrastiveHead。温度の初期値は log(1/0.07)、バイアスは段ごとに
      log(5 / 80 / (640 / stride)²))。head には首で直す前の文の特徴を使う(公式と同じ)
    - 文の符号化器: CLIP ViT-B/32 の文の部分(射影まで)。公式の「全部を学習」の設定と同じく、学習率 0.01 倍で一緒に学習する
    - 学習では 1 枚の画像ごとに、写っているクラス + 学習に含まれるクラスから無作為に足して 80 個のクラスの名前を与え、名前は
      クラスの同義語から無作為に 1 つ選ぶ(公式の RandomLoadText)。評価では全部のクラスの、同義語の先頭を与える(公式の LoadText)
    - 意味のマスクの補助の head は使わない(公式の YOLO-World の seg は意味のマスクを出さない)

形の記号: B = 画像の数、A = 全部の段の位置の数、K = 全部のクラスの数、N = 1 枚に与える名前の数、E = 文の特徴の次元、
m = attention の頭の数、c = 1 つの頭のチャンネル、h・w = 段の縦・横、P = max pool した位置の数(3 段 × 9)
"""
import copy
import math
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from segmentation.instance_segmentation.lib_common.models.vision_language.yoloe import MASKED_LOGIT
from segmentation.instance_segmentation.lib_common.models.yolo_seg import (
    STRIDES, C3k2, ConvBNSiLU, Head, Neck, YOLOSeg, make_anchors)

CLIP_NAME = "openai/clip-vit-base-patch32"  # 公式の text_model_name(clip-vit-base-patch32-projection)
TEXTS_PER_IMAGE = 80  # 公式の num_training_classes(RandomLoadText の max_num_samples)
TEXT_LR_MULT = 0.01  # 公式の paramwise_cfg の backbone.text_model の lr_mult
# 公式のクラスの名前の一覧(data/texts/lvis_v1_class_texts.json)で、LVIS の同義語から決まりどおりに作れない 3 か所(公式が手で直したもの)
OFFICIAL_FIXES = {"speaker stero equipment": "speaker stereo equipment",
                  "monitor computer equipment computer monitor": "monitor computer equipment",
                  "wiper for windshield/screen": "wiper for windshield or screen"}


def class_texts(categories: list[dict]) -> list[list[str]]:
    """クラスごとの名前の候補(公式の lvis_v1_class_texts.json と同じ並び)。

    LVIS の同義語ごとに "_" を空白にし、括弧つきの同義語 "bat_(animal)" は「bat」と「bat animal」の 2 つにする。

    Args:
        categories: {"id", "name", "synonyms"} のリスト(id の順)。

    Returns:
        クラスごとの名前の候補のリスト。
    """
    out = []
    for c in categories:
        texts = []
        for s in c.get("synonyms") or [c["name"]]:
            s = s.replace("_", " ")
            texts += [s.split(" (")[0], re.sub(r"[()]", "", s)] if "(" in s else [s]
        out.append([OFFICIAL_FIXES.get(t, t) for t in texts])
    return out


def conv_bn(cin: int, cout: int, k: int = 1) -> nn.Sequential:
    """畳み込み + BatchNorm(活性化なし。公式の ConvModule(act_cfg=None))。"""
    return nn.Sequential(nn.Conv2d(cin, cout, k, 1, k // 2, bias=False), nn.BatchNorm2d(cout))


class MaxSigmoidAttn(nn.Module):
    """文の特徴で画像の特徴に重みをかける(公式の MaxSigmoidAttnBlock)。

    位置ごとに、画像の特徴と各クラスの文の特徴の内積の最大(頭ごと)を sigmoid にし、画像の特徴(3×3 の畳み込みの後)にかける。

    Args:
        c: 入出力のチャンネル。
        text_dim: 文の特徴の次元 E。
        embed: 内積を取る次元(m·c)。
        heads: 頭の数 m。
    """

    def __init__(self, c: int, text_dim: int, embed: int, heads: int):
        super().__init__()
        self.heads = heads
        self.embed_conv = conv_bn(c, embed) if embed != c else None
        self.guide_fc = nn.Linear(text_dim, embed)
        self.bias = nn.Parameter(torch.zeros(heads))
        self.project_conv = conv_bn(c, c, 3)

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """重みをかける。

        Args:
            x: (B, C, h, w)。
            text: (B, N, E)。

        Returns:
            (B, C, h, w)。
        """
        guide = rearrange(self.guide_fc(text), "b n (m c) -> b n m c", m=self.heads)
        embed = self.embed_conv(x) if self.embed_conv is not None else x
        embed = rearrange(embed, "b (m c) h w -> b m c h w", m=self.heads)
        attn = torch.einsum("bmchw,bnmc->bmhwn", embed, guide).amax(dim=-1)  # (B, m, h, w) クラスの中の最大
        attn = (attn / guide.shape[-1] ** 0.5 + self.bias[None, :, None, None]).sigmoid()
        x = rearrange(self.project_conv(x), "b (m c) h w -> b m c h w", m=self.heads)
        return rearrange(x * attn[:, :, None], "b m c h w -> b (m c) h w")


class TextGuidedC3k2(C3k2):
    """C3k2 の最後に MaxSigmoidAttn の出力を足してつなげる(公式の MaxSigmoidCSPLayerWithTwoConv)。

    Args:
        cin: 入力のチャンネル。
        cout: 出力のチャンネル。
        n: Bottleneck の数。
        text_dim: 文の特徴の次元 E。
    """

    def __init__(self, cin: int, cout: int, n: int, text_dim: int):
        super().__init__(cin, cout, n)
        embed = cout // 2  # 公式の L の neck_embed_channels(出力の半分)・neck_num_heads(embed / 32)と同じ決め方
        self.attn = MaxSigmoidAttn(self.c, text_dim, embed, embed // 32)
        self.cv2 = ConvBNSiLU((3 + n) * self.c, cout)

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """C3k2 の途中の出力に、最後の出力に重みをかけたものを足して混ぜる。

        Args:
            x: (B, cin, h, w)。
            text: (B, N, E)。

        Returns:
            (B, cout, h, w)。
        """
        y = list(self.cv1(x).chunk(2, dim=1))  # 2 × (B, c, h, w)
        for blk in self.blocks:
            y.append(blk(y[-1]))
        y.append(self.attn(y[-1], text))
        return self.cv2(torch.cat(y, dim=1))  # (B, (3+n)·c, h, w) -> (B, cout, h, w)


class ImagePoolingAttn(nn.Module):
    """3 段の画像の特徴を 3×3 に max pool したものに文の特徴が attention して、文の特徴を直す(公式の ImagePoolingAttentionModule)。

    Args:
        widths: 段のチャンネル。
        text_dim: 文の特徴の次元 E。
        embed: attention の次元(公式は 256)。
        heads: 頭の数(公式は 8)。
        pool: max pool の後の大きさ(公式は 3)。
    """

    def __init__(self, widths: tuple[int, ...], text_dim: int, embed: int = 256, heads: int = 8, pool: int = 3):
        super().__init__()
        self.heads = heads
        self.projections = nn.ModuleList(nn.Conv2d(c, embed, 1) for c in widths)
        self.pool = nn.AdaptiveMaxPool2d(pool)
        self.query = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, embed))
        self.key = nn.Sequential(nn.LayerNorm(embed), nn.Linear(embed, embed))
        self.value = nn.Sequential(nn.LayerNorm(embed), nn.Linear(embed, embed))
        self.proj = nn.Linear(embed, text_dim)

    def forward(self, text: torch.Tensor, feats: list[torch.Tensor]) -> torch.Tensor:
        """文の特徴を直す(残差)。

        Args:
            text: (B, N, E)。
            feats: [P3, P4, P5](上から下の経路の後)。

        Returns:
            (B, N, E)。
        """
        img = torch.cat([rearrange(self.pool(p(f)), "b d h w -> b (h w) d") for p, f in zip(self.projections, feats)], dim=1)
        q = rearrange(self.query(text), "b n (m c) -> b m n c", m=self.heads)
        k = rearrange(self.key(img), "b p (m c) -> b m p c", m=self.heads)
        v = rearrange(self.value(img), "b p (m c) -> b m p c", m=self.heads)
        x = F.scaled_dot_product_attention(q, k, v)  # (B, m, N, c)
        return self.proj(rearrange(x, "b m n c -> b n (m c)")) + text


class TextGuidedNeck(Neck):
    """PAN の 4 つの C3k2 を TextGuidedC3k2 にし、上から下と下から上の間で文の特徴を直す(公式の YOLOWorldDualPAFPN)。

    Args:
        cins: backbone の段のチャンネル。
        widths: 出力の段のチャンネル。
        n: Bottleneck の数。
        text_dim: 文の特徴の次元 E。
    """

    def __init__(self, cins: tuple[int, int, int], widths: tuple[int, int, int], n: int, text_dim: int):
        super().__init__(cins, widths, n)
        c3, c4, c5 = widths
        self.td4 = TextGuidedC3k2(c5 + c4, c4, n, text_dim)
        self.td3 = TextGuidedC3k2(c4 + c3, c3, n, text_dim)
        self.bu4 = TextGuidedC3k2(c3 + c4, c4, n, text_dim)
        self.bu5 = TextGuidedC3k2(c4 + c5, c5, n, text_dim)
        self.text_enhancer = ImagePoolingAttn(widths, text_dim)

    def forward(self, feats: list[torch.Tensor], text: torch.Tensor) -> list[torch.Tensor]:
        """3 段の特徴を、文の特徴を使って混ぜる。

        Args:
            feats: backbone の 3 段の特徴。
            text: (B, N, E)。

        Returns:
            [P3, P4, P5]。
        """
        x3, x4, p5 = self.lat3(feats[0]), self.lat4(feats[1]), self.top(feats[2])
        t4 = self.td4(torch.cat([F.interpolate(p5, size=x4.shape[-2:], mode="nearest"), x4], dim=1), text)
        p3 = self.td3(torch.cat([F.interpolate(t4, size=x3.shape[-2:], mode="nearest"), x3], dim=1), text)
        text = self.text_enhancer(text, [p3, t4, p5])
        p4 = self.bu4(torch.cat([self.down3(p3), t4], dim=1), text)
        p5 = self.bu5(torch.cat([self.down4(p4), p5], dim=1), text)
        return [p3, p4, p5]


class ContrastiveHead(nn.Module):
    """L2 正規化した画像の特徴と文の特徴の内積 × exp(温度) + バイアス(公式の ContrastiveHead)。

    Args:
        stride: 段の stride(バイアスの初期値に使う)。
        num_texts: 学習で 1 枚に与える名前の数(バイアスの初期値に使う)。
    """

    def __init__(self, stride: int, num_texts: int):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.bias = nn.Parameter(torch.tensor(math.log(5 / num_texts / (640 / stride) ** 2)))

    def forward(self, x: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """ロジットを出す。

        Args:
            x: (B, E, h, w)。
            text: (B, N, E)(正規化済み)。

        Returns:
            (B, h·w, N)。
        """
        x = rearrange(F.normalize(x, dim=1), "b e h w -> b (h w) e")
        return x @ text.to(x.dtype).transpose(1, 2) * self.logit_scale.exp() + self.bias


class YOLOWorldHead(Head):
    """YOLO26-seg の head のクラスの枝を、文の特徴との内積に替えたもの。

    Args:
        widths: 段のチャンネル。
        dim: 文の特徴の次元 E。
        num_texts: 学習で 1 枚に与える名前の数。
    """

    def __init__(self, widths: tuple[int, ...], dim: int, num_texts: int):
        super().__init__(widths, num_texts)
        for cls in self.cls:  # 最後の 1×1 の畳み込みを E を出すものにする(公式と同じくバイアス 0)
            cls[-1] = nn.Conv2d(cls[-1].in_channels, dim, 1)
            nn.init.zeros_(cls[-1].bias)
        self.contrast = nn.ModuleList(ContrastiveHead(s, num_texts) for s in STRIDES)

    def forward(self, feats: list[torch.Tensor], text: torch.Tensor) -> dict:
        """段ごとの出力を、全部の段の位置を並べた形にする。

        Args:
            feats: [P3, P4, P5]。
            text: (B, N, E)(正規化済み)。

        Returns:
            {"logits": (B, A, N), "ltrb", "coef"}(Head.forward と同じ)。
        """
        cat = lambda mods: torch.cat([rearrange(m(f), "b c h w -> b (h w) c") for m, f in zip(mods, feats)], dim=1)
        logits = torch.cat([c(m(f), text) for m, c, f in zip(self.cls, self.contrast, feats)], dim=1)
        return {"logits": logits, "ltrb": cat(self.box), "coef": cat(self.coef)}


class CLIPText(nn.Module):
    """CLIP ViT-B/32 の文の部分(射影まで。学習する)。全部の名前の候補を最初にトークンにしておき、番号で選んで通す。

    Args:
        texts: 全部の名前の候補の文字列。
    """

    def __init__(self, texts: list[str]):
        super().__init__()
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer
        self.model = CLIPTextModelWithProjection.from_pretrained(CLIP_NAME, local_files_only=True)
        tok = CLIPTokenizer.from_pretrained(CLIP_NAME, local_files_only=True)(texts, padding=True, return_tensors="pt")
        self.register_buffer("ids", tok["input_ids"], persistent=False)  # (S, L)
        self.register_buffer("mask", tok["attention_mask"], persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """選んだ名前の特徴(L2 正規化済み)。

        Args:
            idx: (n,) 名前の候補の番号。

        Returns:
            (n, E)。
        """
        mask = self.mask[idx]
        length = int(mask.sum(1).max())  # 選んだ中で一番長いところまで(公式の tokenizer の padding=True と同じ)
        out = self.model(input_ids=self.ids[idx, :length], attention_mask=mask[:, :length]).text_embeds
        return F.normalize(out.float(), dim=-1)


class YOLOWorldSeg(YOLOSeg):
    """YOLO-World の seg の方式(モジュールの説明)。

    Args:
        categories: 全部のクラス(id の順。synonyms を使う)。
        train_ids: 学習に含まれるクラスの番号(0 始まり)。
        texts_per_image: 学習で 1 枚に与える名前の数。
        **kwargs: YOLOSeg の引数(num_classes はクラスの数にする)。
    """

    def __init__(self, categories: list[dict], train_ids: list[int], texts_per_image: int = TEXTS_PER_IMAGE, **kwargs):
        kwargs["num_classes"] = len(categories)
        super().__init__(**kwargs)
        texts = class_texts(categories)
        flat = [t for ts in texts for t in ts]
        starts = torch.tensor([0] + [len(ts) for ts in texts]).cumsum(0)
        self.text_model = CLIPText(flat)
        self.register_buffer("syn_start", starts[:-1], persistent=False)  # (K,) クラスの最初の名前の候補の番号
        self.register_buffer("syn_count", starts[1:] - starts[:-1], persistent=False)  # (K,)
        dim = self.text_model.model.config.projection_dim
        widths = tuple(box[0][0].in_channels for box in self.o2m.box)
        self.neck = TextGuidedNeck(tuple(self.backbone.feature_info.channels()), widths,
                                   len(self.neck.td4.blocks), dim)
        self.o2m = YOLOWorldHead(widths, dim, texts_per_image)
        self.o2o = copy.deepcopy(self.o2m)
        self.proto.semantic = None
        self.train_ids = list(train_ids)
        self.texts_per_image = texts_per_image
        self._eval_text = None  # 評価のときの全部のクラスの文の特徴(1 回だけ計算する)

    def train(self, mode: bool = True):
        """学習と評価の切り替え(評価の文の特徴の保存を捨てる)。"""
        self._eval_text = None
        return super().train(mode)

    def image_vocab(self, targets: list[dict]) -> torch.Tensor:
        """学習で画像ごとに与えるクラス: 写っているクラス + 学習に含まれるクラスから無作為に足して texts_per_image 個(公式の
        RandomLoadText。学習のセットの 1 枚に写るクラスは最大 21 なので、写っているクラスを減らす場合は考えない)。

        Args:
            targets: 画像ごとの {"labels": (T_i,)}。

        Returns:
            (B, N) のクラスの番号。
        """
        rows = []
        for t in targets:
            pos = sorted(set(t["labels"].tolist()))
            neg = random.sample([k for k in self.train_ids if k not in pos], self.texts_per_image - len(pos))
            row = pos + neg
            random.shuffle(row)
            rows.append(row)
        return torch.tensor(rows, device=self.syn_start.device)

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None) -> dict:
        """予測する(出力は YOLOSeg.forward と同じ形。ロジットは全部のクラス K の並び)。

        Args:
            images: (B, 3, S, S)。
            targets: 学習のとき、画像ごとの {"labels"}(与えるクラスを選ぶため)。

        Returns:
            YOLOSeg.forward と同じ(semantic は None)。学習では、与えていないクラスのロジットは勾配の流れない定数。
        """
        B = images.shape[0]
        if self.training:
            vocab = self.image_vocab(targets)  # (B, N)
            syn = self.syn_start[vocab] + (torch.rand(vocab.shape, device=vocab.device) * self.syn_count[vocab]).long()
            uniq, inv = syn.unique(return_inverse=True)  # 同じ名前は 1 回だけ通す
            text = self.text_model(uniq)[inv]  # (B, N, E)
        else:
            if self._eval_text is None:
                self._eval_text = self.text_model(self.syn_start)  # (K, E) 同義語の先頭
            text = self._eval_text[None].expand(B, -1, -1)
        feats = self.neck(self.backbone(images), text)
        protos, _ = self.proto(feats)
        out = {"o2o": self.o2o([f.detach() for f in feats], text), "protos": protos, "semantic": None}
        if self.training:
            out["o2m"] = self.o2m(feats, text)
            for k in ("o2o", "o2m"):  # (B, A, N) -> (B, A, K)
                lg = out[k]["logits"]
                full = lg.new_full((B, lg.shape[1], len(self.syn_start)), MASKED_LOGIT)
                out[k]["logits"] = full.scatter(2, vocab[:, None, :].expand(-1, lg.shape[1], -1), lg)
        out["anchors"], out["strides"] = make_anchors(feats)
        return out
