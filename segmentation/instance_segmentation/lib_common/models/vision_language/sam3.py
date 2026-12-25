"""SAM 3 型の検出器(exp00402 の P4)の自作のモデル。

参考: SAM 3 の論文(Carion ら 2025、"SAM 3: Segment Anything with Concepts")と公式のコード(facebookresearch/sam3 の
model/encoder.py・decoder.py・model_misc.py・maskformer_segmentation.py・geometry_encoders.py、model_builder.py の値)。
1 回の推論で 1 つのクラスの名前(名詞句)をプロンプトにし、その名前に合う物体を全部出す:
    1. 文の特徴: クラスの名前をトークンの並びのまま(1 つのベクトルにまとめず)使う。公式は SAM 3 の文の符号化器を学習するが、ここは
       凍結した CLIP ViT-B/16 の文の部分(S 系と同じ)の最後の層の出力を、学習する線形の層で d に写す(公式の resizer)
    2. 画像のトークン 1 個(公式の幾何のプロンプトの符号化器。テキストだけで推論するときも、学習する 1 個の埋め込みが画像に
       cross-attention する 3 層を通って、プロンプトの並びの最後に付く)
    3. 融合の encoder(6 層。pre-norm): 画像の特徴が自分どうしに注意し(位置の埋め込みを足す)、プロンプトに cross-attention する
    4. decoder(6 層。post-norm。200 個のクエリ): 自分どうしの注意 → プロンプトへの cross-attention → 画像への cross-attention
       (枠からの相対位置の bias。boxRPB の log)→ FFN。枠は層ごとに直す。presence のトークン(「この名前の物体が画像にあるか」)が
       自分どうしの注意と cross-attention に加わる。学習では 1 対 1 のクエリの複製(1 対多の割り当て。DAC: 複製は自分どうしの注意を
       しない)を足す
    5. 点数: クエリと、プロンプトを MLP に通して平均したものの内積(DotProductScoring)。推論の点数 = それ × presence の確率
    6. マスク: encoder の出力をプロンプトに cross-attention させてから、FPN の高い解像度の段と合わせて画素の特徴を作り
       (PixelDecoder)、クエリを MLP に通したものとの内積(MaskFormer 型)。プロンプトの意味のマスクも出す(学習の補助)

backbone・neck はこのリポジトリの ConvNeXt-T(DINOv3)にする(公式は ViT の 1 つの段から 4 つの解像度を作る。ここでは ConvNeXt の
stride 4・8・16・32 の段を FPN でまとめ、stride 16 を encoder に、stride 4・8 をマスクに使う。公式の stride 14 / 7 / 3.5 に当たる)。

形の記号: B = 画像の数、P = プロンプト(画像とクラスの名前の組)の数、Q = クエリの数、T = プロンプトのトークンの数、
d = 特徴の次元、h・w = encoder の段の縦・横、H・W = マスクの段の縦・横、L = decoder の層の数
"""
import math

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from segmentation.instance_segmentation.lib_common.models.video.sam2.blocks import PositionEmbeddingSine

D_MODEL, HEADS, FFN, DROPOUT = 256, 8, 2048, 0.1
NUM_QUERIES, ENC_LAYERS, DEC_LAYERS, IMAGE_TOKEN_LAYERS = 200, 6, 6, 3
PROMPTS_PER_IMAGE = 8  # 学習で 1 枚の画像に与えるクラスの名前の数(写っているクラス + 写っていない学習に含まれるクラス)


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """sigmoid の逆(公式と同じく eps = 1e-3 で端を切る)。"""
    x = x.clamp(0, 1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


def sine_embed_boxes(boxes: torch.Tensor, d: int) -> torch.Tensor:
    """枠 (…, 4) cx, cy, w, h(0〜1)を、成分ごとに d/2 次元の sine の埋め込みにして、y・x・w・h の順につなげる (…, 2d)。"""
    half = d // 2
    dim_t = 10000 ** (2 * (torch.arange(half, dtype=torch.float32, device=boxes.device) // 2) / half)
    parts = []
    for i in (1, 0, 2, 3):
        p = boxes[..., i, None] * 2 * math.pi / dim_t  # (…, half)
        parts.append(torch.stack((p[..., 0::2].sin(), p[..., 1::2].cos()), dim=-1).flatten(-2))
    return torch.cat(parts, dim=-1)


class MLP(nn.Module):
    """線形の層を重ねた MLP(間は ReLU。公式の MLP と同じく、残差・出力の正規化・dropout を選べる)。

    Args:
        cin: 入力の次元。
        hidden: 中間の次元。
        cout: 出力の次元。
        n: 層の数。
        dropout: 中間の層の後の dropout。
        residual: 入力を足すか。
        out_norm: 最後に LayerNorm をかけるか。
    """

    def __init__(self, cin: int, hidden: int, cout: int, n: int, dropout: float = 0.0, residual: bool = False,
                 out_norm: bool = False):
        super().__init__()
        dims = [cin] + [hidden] * (n - 1) + [cout]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.residual = residual
        self.out_norm = nn.LayerNorm(cout) if out_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for i, layer in enumerate(self.layers):
            y = self.drop(F.relu(layer(y))) if i < len(self.layers) - 1 else layer(y)
        return self.out_norm(y + x if self.residual else y)


class PreNormLayer(nn.Module):
    """pre-norm の層: 自分どうしの注意 → 別の並びへの cross-attention → FFN(融合の encoder と、画像のトークンの層)。

    Args:
        pos_in_self: 自分どうしの注意の query・key に位置の埋め込みを足すか(encoder は足す。画像のトークンは足さない)。
        pos_in_cross_keys: cross-attention の key に、参照する並びの位置の埋め込みを足すか(画像のトークンは足す)。
    """

    def __init__(self, pos_in_self: bool, pos_in_cross_keys: bool):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(D_MODEL, HEADS, dropout=DROPOUT, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(D_MODEL, HEADS, dropout=DROPOUT, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(D_MODEL, FFN), nn.Linear(FFN, D_MODEL)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.drop, self.drop1, self.drop2, self.drop3 = (nn.Dropout(DROPOUT) for _ in range(4))
        self.pos_in_self, self.pos_in_cross_keys = pos_in_self, pos_in_cross_keys

    def forward(self, x: torch.Tensor, memory: torch.Tensor, pos: torch.Tensor | None = None,
                memory_pos: torch.Tensor | None = None, memory_pad: torch.Tensor | None = None) -> torch.Tensor:
        """1 層を通す。

        Args:
            x: (P, N, d)。
            memory: 参照する並び (P, M, d)。
            pos: x の位置の埋め込み (P, N, d)。
            memory_pos: memory の位置の埋め込み (P, M, d)。
            memory_pad: memory の埋めた部分 (P, M)(True = 無視)。

        Returns:
            (P, N, d)。
        """
        h = self.norm1(x)
        q = h + pos if self.pos_in_self else h
        x = x + self.drop1(self.self_attn(q, q, h, need_weights=False)[0])
        h = self.norm2(x)
        k = memory + memory_pos if self.pos_in_cross_keys else memory
        x = x + self.drop2(self.cross_attn(h, k, memory, key_padding_mask=memory_pad, need_weights=False)[0])
        return x + self.drop3(self.linear2(self.drop(F.relu(self.linear1(self.norm3(x))))))


class ImageToken(nn.Module):
    """プロンプトの最後に付ける画像のトークン 1 個(公式の幾何のプロンプトの符号化器の、点・枠がないときの出力)。"""

    def __init__(self):
        super().__init__()
        self.cls = nn.Embedding(1, D_MODEL)
        self.proj, self.norm = nn.Linear(D_MODEL, D_MODEL), nn.LayerNorm(D_MODEL)
        self.layers = nn.ModuleList(PreNormLayer(False, True) for _ in range(IMAGE_TOKEN_LAYERS))
        self.out_norm = nn.LayerNorm(D_MODEL)

    def forward(self, img: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """画像の特徴 (P, hw, d) と位置の埋め込みから、トークン (P, 1, d) を作る。"""
        t = self.norm(self.proj(repeat(self.cls.weight, "1 d -> p 1 d", p=len(img))))
        for layer in self.layers:
            t = layer(t, img, memory_pos=pos)
        return self.out_norm(t)


class DecoderLayer(nn.Module):
    """decoder の 1 層(post-norm): 自分どうしの注意 → プロンプトへの cross-attention → 画像への cross-attention → FFN。"""

    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(D_MODEL, HEADS, dropout=DROPOUT, batch_first=True)
        self.text_attn = nn.MultiheadAttention(D_MODEL, HEADS, dropout=DROPOUT, batch_first=True)
        self.image_attn = nn.MultiheadAttention(D_MODEL, HEADS, dropout=DROPOUT, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(D_MODEL, FFN), nn.Linear(FFN, D_MODEL)
        self.norm_self, self.norm_text, self.norm_image, self.norm_ffn = (nn.LayerNorm(D_MODEL) for _ in range(4))
        self.drop_self, self.drop_text, self.drop_image, self.drop, self.drop_ffn = (nn.Dropout(DROPOUT) for _ in range(5))

    def forward(self, x: torch.Tensor, pos: torch.Tensor, n_self: int, prompt: torch.Tensor, prompt_pad: torch.Tensor,
                memory: torch.Tensor, memory_pos: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """1 層を通す。

        Args:
            x: (P, 1 + Q', d)。先頭が presence のトークン、続いて 1 対 1 のクエリ(と学習では 1 対多の複製)。
            pos: x の位置の埋め込み (P, 1 + Q', d)(presence のトークンは 0)。
            n_self: 自分どうしの注意をする先頭の数(presence + 1 対 1 のクエリ。複製はしない)。
            prompt: (P, T, d)。prompt_pad: (P, T)。
            memory: 画像の特徴 (P, hw, d)。memory_pos: (P, hw, d)。
            bias: 画像への注意の bias (P·heads, 1 + Q', hw)。

        Returns:
            (P, 1 + Q', d)。
        """
        a, pa = x[:, :n_self], pos[:, :n_self]
        a = a + self.drop_self(self.self_attn(a + pa, a + pa, a, need_weights=False)[0])
        x = self.norm_self(torch.cat([a, x[:, n_self:]], dim=1))
        x = self.norm_text(x + self.drop_text(self.text_attn(x + pos, prompt, prompt, key_padding_mask=prompt_pad,
                                                             need_weights=False)[0]))
        x = self.norm_image(x + self.drop_image(self.image_attn(x + pos, memory + memory_pos, memory, attn_mask=bias,
                                                                need_weights=False)[0]))
        with torch.autocast(x.device.type, enabled=False):  # 公式と同じく FFN は float32
            x = x.float()
            return self.norm_ffn(x + self.drop_ffn(self.linear2(self.drop(F.relu(self.linear1(x))))))


class Decoder(nn.Module):
    """DETR 型の decoder(層ごとに枠を直す。presence のトークン、枠からの相対位置の bias、学習では DAC の複製)。"""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(DEC_LAYERS))
        self.norm = nn.LayerNorm(D_MODEL)
        self.query = nn.Embedding(NUM_QUERIES, D_MODEL)
        nn.init.normal_(self.query.weight)
        self.ref_boxes = nn.Embedding(NUM_QUERIES, 4)
        self.box_head = MLP(D_MODEL, D_MODEL, 4, 3)
        nn.init.zeros_(self.box_head.layers[-1].weight), nn.init.zeros_(self.box_head.layers[-1].bias)
        self.ref_point_head = MLP(2 * D_MODEL, D_MODEL, D_MODEL, 2)
        self.rpb_x, self.rpb_y = MLP(2, D_MODEL, HEADS, 2), MLP(2, D_MODEL, HEADS, 2)
        self.presence = nn.Embedding(1, D_MODEL)
        self.presence_head = MLP(D_MODEL, D_MODEL, 1, 3)
        self.presence_norm = nn.LayerNorm(D_MODEL)

    def box_bias(self, boxes: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """枠からの相対位置の bias(boxRPB の log): 格子の点と、枠の左右(上下)の端との差を log で縮め、MLP で頭ごとの値にする。

        Args:
            boxes: (P, Q', 4) cx, cy, w, h。
            hw: 画像の特徴の (h, w)。

        Returns:
            (P·heads, Q', h·w)。
        """
        h, w = hw
        x0, y0 = boxes[..., 0] - boxes[..., 2] / 2, boxes[..., 1] - boxes[..., 3] / 2
        x1, y1 = boxes[..., 0] + boxes[..., 2] / 2, boxes[..., 1] + boxes[..., 3] / 2
        ys = torch.arange(h, device=boxes.device, dtype=torch.float32) / h
        xs = torch.arange(w, device=boxes.device, dtype=torch.float32) / w
        dy = ys[None, None, :, None] - torch.stack([y0, y1], dim=-1)[:, :, None, :]  # (P, Q', h, 2)
        dx = xs[None, None, :, None] - torch.stack([x0, x1], dim=-1)[:, :, None, :]  # (P, Q', w, 2)
        squash = lambda v: torch.sign(v * 8) * torch.log2((v * 8).abs() + 1.0) / np.log2(8)
        by, bx = self.rpb_y(squash(dy)), self.rpb_x(squash(dx))  # (P, Q', h, heads), (P, Q', w, heads)
        b = by[:, :, :, None] + bx[:, :, None, :]  # (P, Q', h, w, heads)
        return rearrange(b, "p q h w n -> (p n) q (h w)")

    def forward(self, memory: torch.Tensor, memory_pos: torch.Tensor, hw: tuple[int, int], prompt: torch.Tensor,
                prompt_pad: torch.Tensor, dac: bool, init_ref: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """クエリを層ごとに更新する。

        Args:
            memory: encoder の出力 (P, hw, d)。memory_pos: (P, hw, d)。
            hw: (h, w)。
            prompt: (P, T, d)。prompt_pad: (P, T)。
            dac: 1 対 1 のクエリの複製(1 対多の割り当て用)を足すか(学習のとき)。
            init_ref: 初期の枠 (P, Q, 4) cx, cy, w, h(two-stage で encoder の出力から選んだもの)。None なら学習した固定の枠。

        Returns:
            (層ごとの正規化したクエリ (L, P, Q', d), 層ごとの入力の枠 (L, P, Q', 4), 層ごとの presence の値 (L, P))。
            Q' は学習で 2Q(前半が 1 対 1、後半が 1 対多)、推論で Q。
        """
        p = len(memory)
        tgt = repeat(self.query.weight, "q d -> p q d", p=p)
        ref = repeat(self.ref_boxes.weight, "q c -> p q c", p=p).sigmoid() if init_ref is None else init_ref
        if dac:
            tgt, ref = torch.cat([tgt, tgt], dim=1), torch.cat([ref, ref], dim=1)
        n_self = 1 + NUM_QUERIES  # presence + 1 対 1 のクエリ
        presence = repeat(self.presence.weight, "1 d -> p 1 d", p=p)
        outs, refs, pres = [], [ref], []
        for i, layer in enumerate(self.layers):
            qpos = self.ref_point_head(sine_embed_boxes(ref, D_MODEL))  # (P, Q', d)
            bias = self.box_bias(ref, hw)  # (P·heads, Q', hw)
            bias = torch.cat([bias.new_zeros(bias.shape[0], 1, bias.shape[2]), bias], dim=1)  # presence の行は 0
            x = layer(torch.cat([presence, tgt], dim=1), torch.cat([torch.zeros_like(presence), qpos], dim=1), n_self,
                      prompt, prompt_pad, memory, memory_pos, bias.to(memory.dtype))
            presence, tgt = x[:, :1], x[:, 1:]
            normed = self.norm(tgt)
            new_ref = (self.box_head(normed) + inverse_sigmoid(ref)).sigmoid()
            ref = new_ref.detach()
            if i < len(self.layers) - 1:
                refs.append(new_ref)
            outs.append(normed)
            pres.append(self.presence_head(self.presence_norm(presence))[:, 0, 0])  # (P,)
        return torch.stack(outs), torch.stack(refs), torch.stack(pres)


class DotProductScoring(nn.Module):
    """クエリと、プロンプトを MLP に通して平均したものの内積で点数を出す(公式と同じく ±12 で切る)。"""

    def __init__(self):
        super().__init__()
        self.prompt_mlp = MLP(D_MODEL, FFN, D_MODEL, 2, dropout=DROPOUT, residual=True, out_norm=True)
        self.prompt_proj, self.query_proj = nn.Linear(D_MODEL, D_MODEL), nn.Linear(D_MODEL, D_MODEL)

    def forward(self, hs: torch.Tensor, prompt: torch.Tensor, prompt_pad: torch.Tensor) -> torch.Tensor:
        """点数を出す。

        Args:
            hs: (L, P, Q', d)。prompt: (P, T, d)。prompt_pad: (P, T)。

        Returns:
            (L, P, Q')。
        """
        valid = (~prompt_pad).float()[..., None]  # (P, T, 1)
        pooled = (self.prompt_mlp(prompt) * valid).sum(1) / valid.sum(1).clamp(min=1)  # (P, d)
        s = torch.einsum("lpqd,pd->lpq", self.query_proj(hs), self.prompt_proj(pooled)) / math.sqrt(D_MODEL)
        return s.clamp(-12.0, 12.0)


class SegHead(nn.Module):
    """マスクの head(公式の UniversalSegmentationHead): encoder の出力をプロンプトに cross-attention させ、高い解像度の段と
    合わせて画素の特徴を作る(PixelDecoder)。

    Args:
        n_levels: 画素の特徴に使う段の数(encoder の段を含む。stride 4・8・16 なら 3)。
    """

    def __init__(self, n_levels: int = 3):
        super().__init__()
        self.prompt_attn = nn.MultiheadAttention(D_MODEL, HEADS, batch_first=True)
        self.prompt_norm = nn.LayerNorm(D_MODEL)
        self.convs = nn.ModuleList(nn.Conv2d(D_MODEL, D_MODEL, 3, padding=1) for _ in range(n_levels - 1))
        self.norms = nn.ModuleList(nn.GroupNorm(8, D_MODEL) for _ in range(n_levels - 1))
        self.semantic = nn.Conv2d(D_MODEL, 1, 1)
        self.instance = nn.Conv2d(D_MODEL, D_MODEL, 1)
        self.mask_embed = MLP(D_MODEL, D_MODEL, D_MODEL, 3)

    def forward(self, fine: list[torch.Tensor], memory: torch.Tensor, hw: tuple[int, int], prompt: torch.Tensor,
                prompt_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """画素の特徴を作る。

        Args:
            fine: encoder の段より細かい段 [(P, d, H, W)(いちばん細かい), …]。
            memory: encoder の出力 (P, hw, d)。hw: (h, w)。
            prompt: (P, T, d)。prompt_pad: (P, T)。

        Returns:
            (マスクの内積の相手 (P, d, H, W), 意味のマスクの値 (P, 1, H, W))。
        """
        memory = memory + self.prompt_attn(self.prompt_norm(memory), prompt, prompt, key_padding_mask=prompt_pad,
                                           need_weights=False)[0]
        x = rearrange(memory, "p (h w) d -> p d h w", h=hw[0], w=hw[1])
        for conv, norm, f in zip(self.convs, self.norms, fine[::-1]):  # 粗い段から細かい段へ
            x = F.relu(norm(conv(f + F.interpolate(x, size=f.shape[-2:], mode="nearest"))))
        return self.instance(x), self.semantic(x)


class FPN(nn.Module):
    """ConvNeXt の stride 4・8・16・32 の段を、上の段から足し込んで d チャンネルの stride 4・8・16 にする(自分で決めた neck)。

    畳み込みのあとに GroupNorm を入れる(detectron2・Mask2Former の FPN の norm="GN" と同じ)。入れないと、学習の途中で出力の
    大きさが 1,000 倍以上にふくらみ、decoder の画像への注意の出力がクエリを押しつぶして、全部のクエリが同じになった。
    """

    def __init__(self, channels: list[int]):
        super().__init__()
        gn = lambda: nn.GroupNorm(32, D_MODEL)
        self.lateral = nn.ModuleList(nn.Sequential(nn.Conv2d(c, D_MODEL, 1), gn()) for c in channels)
        self.out = nn.ModuleList(nn.Sequential(nn.Conv2d(D_MODEL, D_MODEL, 3, padding=1), gn()) for _ in channels[:-1])

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        """[stride 4, 8, 16, 32] → [stride 4, 8, 16] の (B, d, ·, ·)。"""
        x = self.lateral[-1](feats[-1])
        outs = []
        for lat, out, f in zip(self.lateral[-2::-1], self.out[::-1], feats[-2::-1]):
            x = lat(f) + F.interpolate(x, size=f.shape[-2:], mode="nearest")
            outs.append(out(x))
        return outs[::-1]


class SAM3OV(nn.Module):
    """SAM 3 型の検出器(モジュールの説明)。

    Args:
        text: clip_token_features の出力({"tokens": (K, T, C), "pad": (K, T)})。
        train_ids: 学習に含まれるクラスの番号(0 始まり)。
        backbone: timm の名前。
        pretrained: backbone の学習済みの重みを読むか。
        prompts_per_image: 学習で 1 枚に与えるクラスの名前の数。
        two_stage: decoder の初期の枠を、encoder の出力の各位置の候補(プロンプトとの点数の上位 Q 個)から選ぶか
            (DINO の混合のクエリの選び方。クエリの中身は学習した固定のまま)。公式の SAM 3 にはない(公式は固定のクエリと枠。
            大量のデータで事前学習するので収束の遅さが問題にならない)。少ないデータで一から学習すると固定の枠では位置が
            学習されにくいので足せるようにする。
    """

    def __init__(self, text: dict, train_ids: list[int], backbone: str = "convnext_tiny.dinov3_lvd1689m",
                 pretrained: bool = True, prompts_per_image: int = PROMPTS_PER_IMAGE, two_stage: bool = False):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        self.neck = FPN(self.backbone.feature_info.channels())
        self.pos = PositionEmbeddingSine(D_MODEL)
        self.register_buffer("text_tokens", text["tokens"].float(), persistent=False)  # (K, T, C)
        self.register_buffer("text_pad", text["pad"], persistent=False)  # (K, T)
        self.resizer = nn.Linear(text["tokens"].shape[-1], D_MODEL)
        self.image_token = ImageToken()
        self.encoder = nn.ModuleList(PreNormLayer(True, False) for _ in range(ENC_LAYERS))
        # pre-norm の encoder の出力は正規化されないので、最後に LayerNorm をかけて大きさをそろえる(公式にはない。公式は学習済みの
        # ViT と neck の特徴の大きさが安定しているが、ここは neck を新しく学習するので、ふくらまないようにする)
        self.encoder_norm = nn.LayerNorm(D_MODEL)
        self.decoder = Decoder()
        self.scoring = DotProductScoring()
        self.seg_head = SegHead()
        in_train = torch.zeros(len(text["tokens"]), dtype=torch.bool)
        in_train[train_ids] = True
        self.register_buffer("in_train", in_train, persistent=False)
        self.prompts_per_image = prompts_per_image
        self.two_stage = two_stage
        if two_stage:  # encoder の出力の各位置の候補: 特徴を直す層・枠の head・プロンプトとの点数
            self.enc_output = nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.LayerNorm(D_MODEL))
            self.enc_box_head = MLP(D_MODEL, D_MODEL, 4, 3)
            self.enc_scoring = DotProductScoring()

    def proposals(self, memory: torch.Tensor, hw: tuple[int, int], prompt: torch.Tensor,
                  prompt_pad: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """two-stage の候補: encoder の出力の各位置で、格子の点を中心にした一辺 0.1 の枠(stride 16 の段。DINO の
        0.05 × 2^段 と同じ)からのずれと、プロンプトとの点数を出し、点数の上位 Q 個を選ぶ。

        Args:
            memory: (P, hw, d)。hw: (h, w)。prompt: (P, T, d)。prompt_pad: (P, T)。

        Returns:
            (decoder の初期の枠 (P, Q, 4)。勾配は流さない, {"enc_logits": (P, Q), "enc_boxes": (P, Q, 4)} 損失用)。
        """
        h, w = hw
        ys, xs = torch.meshgrid((torch.arange(h, device=memory.device) + 0.5) / h,
                                (torch.arange(w, device=memory.device) + 0.5) / w, indexing="ij")
        anchor = torch.stack([xs, ys, torch.full_like(xs, 0.1), torch.full_like(xs, 0.1)], dim=-1)  # (h, w, 4)
        anchor = rearrange(anchor, "h w c -> (h w) c")  # (hw, 4)
        o = self.enc_output(memory)  # (P, hw, d)
        logits = self.enc_scoring(o[None], prompt, prompt_pad)[0]  # (P, hw)
        boxes = (self.enc_box_head(o).float() + inverse_sigmoid(anchor)).sigmoid()  # (P, hw, 4)
        top = logits.topk(NUM_QUERIES, dim=1).indices  # (P, Q)
        sel_boxes = boxes.gather(1, repeat(top, "p q -> p q c", c=4))  # (P, Q, 4)
        return sel_boxes.detach(), {"enc_logits": logits.gather(1, top), "enc_boxes": sel_boxes}

    def sample_prompts(self, targets: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        """学習のプロンプト: 画像ごとに、写っているクラス(多ければ無作為に prompts_per_image 個)と、写っていない学習に含まれる
        クラスから無作為に足して prompts_per_image 個にする(公式の検出のデータでの微調整は、全部のクラスを 1 つずつ与える。
        LVIS の 866 クラスを全部与えるのは計算が多すぎるので、数を決めて選ぶ)。

        Args:
            targets: 画像ごとの {"labels": (T_i,)}。

        Returns:
            (画像の番号 (P,), クラスの番号 (P,))。
        """
        img, cls = [], []
        n = self.prompts_per_image
        for i, t in enumerate(targets):
            pos = t["labels"].long().unique()
            pos = pos[torch.randperm(len(pos), device=pos.device)[:n]]
            absent = self.in_train.clone()
            absent[pos] = False
            if "neg_labels" in t:  # LVIS: 写っていないと確かめたクラスだけ(アノテーションがないだけのクラスは写っている物体があり得る)
                absent &= torch.isin(torch.arange(len(absent), device=absent.device), t["neg_labels"])
            neg = absent.nonzero()[:, 0]
            neg = neg[torch.randperm(len(neg), device=neg.device)[:n - len(pos)]]
            c = torch.cat([pos, neg])
            img.append(torch.full_like(c, i))
            cls.append(c)
        return torch.cat(img), torch.cat(cls)

    def features(self, images: torch.Tensor) -> list[torch.Tensor]:
        """backbone と neck(画像ごとに 1 回): [stride 4, 8, 16] の (B, d, ·, ·)。"""
        return self.neck(self.backbone(images))

    def detect(self, feats: list[torch.Tensor], img: torch.Tensor, cls: torch.Tensor) -> dict:
        """プロンプトごとに検出する(画像の番号 img (P,) の画像で、クラスの番号 cls (P,) の名前に合う物体)。

        Returns:
            {"logits": (L, P, Q'), "boxes": (L, P, Q', 4) cx, cy, w, h, "presence": (L, P), "queries": (P, Q', d) 最後の層,
             "pixel": (P, d, H, W) マスクの内積の相手, "semantic": (P, 1, H, W)}。
        """
        src = feats[-1][img]  # (P, d, h, w)
        hw = tuple(src.shape[-2:])
        pos = rearrange(self.pos(src).to(src.dtype), "p d h w -> p (h w) d")
        src = rearrange(src, "p d h w -> p (h w) d")
        text = self.resizer(self.text_tokens[cls].to(src.dtype))  # (P, T, d)
        prompt = torch.cat([text, self.image_token(src, pos)], dim=1)  # (P, T + 1, d)
        pad = torch.cat([self.text_pad[cls], self.text_pad.new_zeros(len(cls), 1)], dim=1)  # (P, T + 1)
        memory = src
        for layer in self.encoder:
            memory = layer(memory, prompt, pos=pos, memory_pad=pad)
        memory = self.encoder_norm(memory)
        init_ref, enc = self.proposals(memory, hw, prompt, pad) if self.two_stage else (None, {})
        hs, refs, presence = self.decoder(memory, pos, hw, prompt, pad, dac=self.training, init_ref=init_ref)
        logits = self.scoring(hs, prompt, pad)
        boxes = (self.decoder.box_head(hs) + inverse_sigmoid(refs)).sigmoid()
        pixel, semantic = self.seg_head([f[img] for f in feats[:-1]], memory, hw, prompt, pad)
        return {"logits": logits, "boxes": boxes, "presence": presence, "queries": hs[-1], "pixel": pixel,
                "semantic": semantic} | enc

    def forward(self, images: torch.Tensor, targets: list[dict]) -> dict:
        """学習の forward(プロンプトを選んで検出する)。

        Args:
            images: (B, 3, S, S)。
            targets: 画像ごとの {"labels"}。

        Returns:
            detect の出力 + {"masks": (P, Q', H, W), "img": (P,), "cls": (P,)}。
        """
        img, cls = self.sample_prompts(targets)
        out = self.detect(self.features(images), img, cls)
        out["masks"] = torch.einsum("pqd,pdhw->pqhw", self.seg_head.mask_embed(out["queries"]), out["pixel"])
        return out | {"img": img, "cls": cls}

    @torch.no_grad()
    def collapse_probe(self, images: torch.Tensor, targets: list[dict]) -> dict:
        """確認用: 推論のモード(dropout なし・1 対多の複製なし)で、画像ごとに写っているクラスを 1 つプロンプトにし、最後の層の
        クエリと点数が、クエリの間でどれだけ違うか(クエリの間の標準偏差の平均)を返す。0 に近いと、全部のクエリが同じ物を出して
        AP が 0 になる(前の学習で起きた不具合)。学習のモードの値は dropout の揺れが大きく、この確認には使えない。
        """
        keep = [i for i, t in enumerate(targets) if len(t["labels"])]
        if not keep:
            return {}
        was = self.training
        self.eval()
        img = torch.as_tensor(keep, device=images.device)
        cls = torch.stack([targets[i]["labels"][0] for i in keep]).long()
        out = self.detect(self.features(images), img, cls)
        self.train(was)
        return {"probe_query_std": float(out["queries"].float().std(1).mean()),
                "probe_logit_std": float(out["logits"][-1].float().std(1).mean())}

    @torch.no_grad()
    def predict(self, images: torch.Tensor, top_k: int = 300, chunk: int = 64) -> dict:
        """推論: 画像ごとに全部のクラスの名前を 1 つずつプロンプトにし(chunk 個ずつまとめて計算)、点数(候補の確率 × presence の
        確率)の上位 top_k 個(クラス, クエリ)を残す。マスクは残した候補だけ計算する。

        Returns:
            {"logits": (B, top_k, K)(残した候補のクラスの列だけ点数の logit。ほかは −1e4), "boxes": (B, top_k, 4),
             "masks": (B, top_k, H, W)}。後処理は rfdetr_to_predictions。
        """
        feats = self.features(images)
        k = len(self.text_tokens)
        logits, boxes, masks = [], [], []
        for b in range(len(images)):
            best_s, best_c, best_box, best_mask = None, None, None, None
            for c0 in range(0, k, chunk):
                cls = torch.arange(c0, min(c0 + chunk, k), device=images.device)
                out = self.detect(feats, torch.full_like(cls, b), cls)
                score = out["logits"][-1].float().sigmoid() * out["presence"][-1].float().sigmoid()[:, None]  # (C, Q)
                s, idx = score.flatten().topk(min(top_k, score.numel()))
                pi, qi = idx // score.shape[1], idx % score.shape[1]
                m = torch.einsum("rd,rdhw->rhw", self.seg_head.mask_embed(out["queries"][pi, qi]), out["pixel"][pi])
                cand = (s, cls[pi], out["boxes"][-1][pi, qi].float(), m.float())
                if best_s is not None:
                    cand = tuple(torch.cat([a, c]) for a, c in zip((best_s, best_c, best_box, best_mask), cand))
                keep = cand[0].topk(min(top_k, len(cand[0])))[1]
                best_s, best_c, best_box, best_mask = (a[keep] for a in cand)
            lg = torch.full((len(best_s), k), -1e4, device=images.device)
            lg[torch.arange(len(best_s), device=images.device), best_c] = inverse_sigmoid(best_s, eps=1e-6)
            logits.append(lg), boxes.append(best_box), masks.append(best_mask)
        return {"logits": torch.stack(logits), "boxes": torch.stack(boxes), "masks": torch.stack(masks)}
