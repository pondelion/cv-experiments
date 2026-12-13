"""Grounding DINO + Mask DINO 型のマスクの head(exp00402 の P6)の自作のモデル。

Grounding DINO(論文 arXiv 2303.05499。モデルの作りは IDEA-Research/GroundingDINO の公式のコード、学習の部分は公式が公開して
いないので MM-Grounding-DINO(open-mmlab/mmdetection の configs/mm_grounding_dino)に合わせる):
    - 文: クラスの名前を「name1. name2. ...」とつないだ 1 つの文を BERT-base に通す。名前ごとに区切った注意のマスクと、名前ごとに
      0 から数え直す位置の番号を使い(sub-sentence)、名前どうしが混ざらないようにする。出力を 256 次元に写す
    - 首の部分(feature enhancer): 6 層。各層で (1) 画像のトークンと文のトークンの両方向の cross-attention(BiAttentionBlock)、
      (2) 文の self-attention、(3) 画像の多重解像度の deformable な self-attention
    - クエリの選び方(language-guided query selection): encoder の出力の各位置と文のトークンの内積の最大で上位 900 個の位置を選び、
      その位置の枠を最初の参照の枠にする(内容のクエリは学習する埋め込み。DINO と同じ)
    - decoder(cross-modality decoder): 6 層。各層で self-attention → 文への cross-attention → 画像への deformable な
      cross-attention → FFN。枠は層ごとに直す
    - 分類: クエリと文のトークンの内積 / √256 + 学習するバイアス(MM-Grounding-DINO の ContrastiveEmbed)。クラスの点数は、
      そのクラスの名前のトークンの確率の平均
    - 学習では、写っているクラス + 学習に含まれるクラスから無作為に選んだもの(最大 85 個。半分の確率で 85 個、残りは 1〜85 個)
      をまぜた文を画像ごとに作る(MM-Grounding-DINO の RandomSamplingNegPos)。評価では全部のクラスを 40 個ずつの文に分け、
      文ごとに encoder・decoder を通す(MM-Grounding-DINO の LVIS の評価の chunked_size)
    - denoising のクエリ(DINO の contrastive denoising。クラスの埋め込みは文の中の番号で引く。MM-Grounding-DINO と同じ)
Mask DINO 型のマスクの head(DINO-X と同じ足し方。MaskDINO の公式のコードの pixel decoder の最後と mask_embed):
    - 画素の埋め込み = 1×1 の畳み込み(3×3 の畳み込み(backbone の stride 4 の特徴の 1×1 の写し + encoder の stride 8 の出力の拡大))
    - マスク = クエリの埋め込み(3 層の MLP)と画素の埋め込みの内積。encoder で選んだクエリ・decoder の全層・denoising のクエリで出す

形の記号: B = 画像の数、L = 文のトークンの数、N = 画像のトークンの数(全部の段)、Q = クエリの数、D = denoising のクエリの数、
C = 特徴の次元(256)、h・w = 段の縦・横
"""
import math
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from timm.layers import DropPath

from segmentation.instance_segmentation.lib_common.backbones import create_feature_backbone
from segmentation.instance_segmentation.lib_common.losses.rfdetr_criterion import targets_from_masks
from segmentation.instance_segmentation.lib_common.models.gtr_seg import denoising_queries, inverse_sigmoid
from segmentation.instance_segmentation.lib_common.models.mask2former import MultiScaleDeformableAttention, sine_pos
from segmentation.instance_segmentation.lib_common.models.rfdetr_seg import MLP

C = 256
BERT_NAME = "bert-base-uncased"
MAX_TEXT_LEN = 256  # 公式の max_text_len
NUM_QUERIES = 900
LEVELS, POINTS = 4, 4
NEG_PER_IMAGE = 85  # MM-Grounding-DINO の RandomSamplingNegPos の num_sample_negative
FULL_SAMPLING_PROB = 0.5
EVAL_CHUNK = 40  # MM-Grounding-DINO の LVIS の chunked_size
NUM_DN = 100  # denoising のクエリの数の目安(公式の dn_number・num_dn_queries)
DN_LABELS = MAX_TEXT_LEN  # denoising のクラスの埋め込みの数(MM-Grounding-DINO は num_classes = 256)
INV_EPS = 1e-3  # 公式の inverse_sigmoid(util/misc.py)の eps


def clean_name(name: str) -> str:
    """クラスの名前を文に入れる形にする(MM-Grounding-DINO の clean_name: 括弧の中を消し、"_" を空白に、小文字に)。"""
    return re.sub("  ", " ", re.sub("_", " ", re.sub(r"\(.*\)", "", name))).lower().strip()


def sub_sentence_masks(ids: torch.Tensor, special: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """名前ごとに区切った注意のマスクと位置の番号(公式の generate_masks_with_special_tokens_and_transfer_map)。

    特別なトークン([CLS]・[SEP]・"."・"?")で文を区切り、区切りの間(終わりの特別なトークンを含む)の中だけで注意し、位置の番号は
    区切りごとに 0 から数え直す。先頭と末尾のトークン・埋めたトークンは自分だけを見る。

    Args:
        ids: (B, L) トークンの番号。
        special: 特別なトークンの番号。

    Returns:
        (B, L, L) の bool(True = 見てよい)と、(B, L) の位置の番号。
    """
    b, n = ids.shape
    mask = torch.eye(n, dtype=torch.bool, device=ids.device).repeat(b, 1, 1)
    pos = torch.zeros(b, n, dtype=torch.long, device=ids.device)
    for row, col in torch.isin(ids, special).nonzero().tolist():
        if col == 0 or col == n - 1:
            prev = col
            continue
        mask[row, prev + 1:col + 1, prev + 1:col + 1] = True
        pos[row, prev + 1:col + 1] = torch.arange(col - prev, device=ids.device)
        prev = col
    return mask, pos


def text_sine(pos: torch.Tensor, dim: int = C, temperature: float = 10000.0) -> torch.Tensor:
    """文のトークンの位置の番号の sine の埋め込み(公式の get_sine_pos_embed(exchange_xy=False)。scale は 2π)。

    Args:
        pos: (B, L) 位置の番号。

    Returns:
        (B, L, dim)。
    """
    t = temperature ** (2 * (torch.arange(dim, device=pos.device) // 2) / dim)
    x = pos[..., None].float() * 2 * math.pi / t
    return rearrange(torch.stack([x[..., 0::2].sin(), x[..., 1::2].cos()], dim=-1), "b l c two -> b l (c two)")


def box_sine(boxes: torch.Tensor) -> torch.Tensor:
    """参照の枠の sine の埋め込み(公式の gen_sineembed_for_position。y, x, w, h の順に 128 次元ずつ)。

    Args:
        boxes: (B, Q, 4) 0〜1 の cx, cy, w, h。

    Returns:
        (B, Q, 512)。
    """
    t = 10000 ** (2 * (torch.arange(128, device=boxes.device) // 2) / 128)
    x = boxes[..., None] * 2 * math.pi / t  # (B, Q, 4, 128)
    x = rearrange(torch.stack([x[..., 0::2].sin(), x[..., 1::2].cos()], dim=-1), "b q k c two -> b q k (c two)")
    return torch.cat([x[:, :, 1], x[:, :, 0], x[:, :, 2], x[:, :, 3]], dim=-1)


class DeformAttn(MultiScaleDeformableAttention):
    """多重解像度の deformable な注意(参照が点 (x, y) でも枠 (cx, cy, w, h) でもよい形。公式の MSDeformAttn)。

    枠のときの点の位置 = 枠の中心 + ずれ / 点の数 × 枠の幅・高さ × 0.5。
    """

    def forward(self, query: torch.Tensor, ref: torch.Tensor, value: torch.Tensor,
                shapes: list[tuple[int, int]]) -> torch.Tensor:
        """注意の出力を作る。

        Args:
            query: (B, n, C)。
            ref: (B, n, 2) の点か (B, n, 4) の枠(0〜1)。
            value: (B, N, C)。
            shapes: 段ごとの (h, w)。

        Returns:
            (B, n, C)。
        """
        b = query.shape[0]
        v = rearrange(self.value_proj(value), "b n (h c) -> b h c n", h=self.heads)
        v = [rearrange(x, "b h c (y w) -> (b h) c y w", y=hh) for x, (hh, _) in
             zip(v.split([hh * ww for hh, ww in shapes], dim=-1), shapes)]
        off = rearrange(self.sampling_offsets(query), "b n (h l p two) -> b n h l p two",
                        h=self.heads, l=self.levels, p=self.points)
        attn = rearrange(self.attention_weights(query), "b n (h lp) -> b n h lp", h=self.heads).softmax(-1)
        attn = rearrange(attn, "b n h (l p) -> (b h) 1 n l p", l=self.levels)
        if ref.shape[-1] == 2:
            scale = torch.tensor([[w, hh] for hh, w in shapes], device=query.device, dtype=off.dtype)
            loc = rearrange(ref, "b n two -> b n 1 1 1 two") + off / scale[:, None]
        else:
            loc = rearrange(ref[..., :2], "b n two -> b n 1 1 1 two") + \
                off / self.points * rearrange(ref[..., 2:], "b n two -> b n 1 1 1 two") * 0.5
        grid = rearrange(2 * loc - 1, "b n h l p two -> (b h) l n p two")
        out = sum((F.grid_sample(v[l], grid[:, l].to(v[l].dtype), mode="bilinear", padding_mode="zeros",
                                 align_corners=False) * attn[..., l, :].to(v[l].dtype)).sum(-1)
                  for l in range(self.levels))
        return self.output_proj(rearrange(out, "(b h) c n -> b n (h c)", b=b))


class BiAttention(nn.Module):
    """画像のトークンと文のトークンの両方向の cross-attention(公式の BiAttentionBlock。画像 → 文と文 → 画像の注意の重みは
    同じ内積から作る。出力は学習する小さい係数(初期値 1e-4)をかけて残差で足す)。

    Args:
        dim: 内積の次元(公式は 1024)。
        heads: 頭の数(公式は 4)。
        drop_path: 学習のときに残差を落とす確率(公式は 0.1)。
    """

    def __init__(self, dim: int = 1024, heads: int = 4, drop_path: float = 0.1):
        super().__init__()
        self.heads = heads
        self.norm_v, self.norm_l = nn.LayerNorm(C), nn.LayerNorm(C)
        self.v_proj, self.l_proj = nn.Linear(C, dim), nn.Linear(C, dim)
        self.values_v_proj, self.values_l_proj = nn.Linear(C, dim), nn.Linear(C, dim)
        self.out_v_proj, self.out_l_proj = nn.Linear(dim, C), nn.Linear(dim, C)
        self.drop_path = DropPath(drop_path)
        self.gamma_v = nn.Parameter(1e-4 * torch.ones(C))
        self.gamma_l = nn.Parameter(1e-4 * torch.ones(C))

    def forward(self, v: torch.Tensor, l: torch.Tensor, l_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """両方向の注意。

        Args:
            v: 画像のトークン (B, N, C)。
            l: 文のトークン (B, L, C)。
            l_pad: (B, L) の bool(True = 埋めたトークン)。

        Returns:
            (B, N, C), (B, L, C)。
        """
        v, l = self.norm_v(v), self.norm_l(l)
        split = lambda x: rearrange(x, "b n (h c) -> b h n c", h=self.heads)
        q, k = split(self.v_proj(v)), split(self.l_proj(l))
        w = torch.einsum("bhnc,bhlc->bhnl", q * q.shape[-1] ** -0.5, k).clamp(-50000, 50000)  # (B, h, N, L)
        w_l = rearrange(w, "b h n l -> b h l n")
        w_l = (w_l - w_l.amax(-1, keepdim=True)).clamp(-50000, 50000)  # 公式と同じく最大を引いてから softmax
        w = w.masked_fill(l_pad[:, None, None], float("-inf"))
        out_v = rearrange(w.softmax(-1) @ split(self.values_l_proj(l)), "b h n c -> b n (h c)")
        out_l = rearrange(w_l.softmax(-1) @ split(self.values_v_proj(v)), "b h l c -> b l (h c)")
        return v + self.drop_path(self.gamma_v * self.out_v_proj(out_v)), \
            l + self.drop_path(self.gamma_l * self.out_l_proj(out_l))


class TextLayer(nn.Module):
    """文の self-attention の層(公式の TransformerEncoderLayer。4 頭、FFN 1024、後置きの LayerNorm)。"""

    def __init__(self):
        super().__init__()
        self.heads = 4
        self.self_attn = nn.MultiheadAttention(C, 4, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(C, 1024), nn.Linear(1024, C)
        self.norm1, self.norm2 = nn.LayerNorm(C), nn.LayerNorm(C)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
        """1 層を通す。

        Args:
            x: (B, L, C)。
            pos: (B, L, C) 位置の埋め込み。
            block: (B, L, L) の bool(True = 見てよい)。

        Returns:
            (B, L, C)。
        """
        # 画像ごとの区切りのマスクを頭の数だけ並べる((B·頭, L, L)、画像が外側。公式の repeat(頭の数) は頭が外側の並びになり、
        # 文の違う画像をまとめると別の画像のマスクを使ってしまうので、画像ごとに正しく対応させる)
        x = self.norm1(x + self.self_attn(x + pos, x + pos, x, attn_mask=~block.repeat_interleave(self.heads, 0),
                                          need_weights=False)[0])
        return self.norm2(x + self.linear2(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """画像の deformable な self-attention の層(公式の DeformableTransformerEncoderLayer。FFN 2048、後置きの LayerNorm)。"""

    def __init__(self):
        super().__init__()
        self.attn = DeformAttn(8, LEVELS, POINTS)
        self.linear1, self.linear2 = nn.Linear(C, 2048), nn.Linear(2048, C)
        self.norm1, self.norm2 = nn.LayerNorm(C), nn.LayerNorm(C)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, ref: torch.Tensor, shapes: list) -> torch.Tensor:
        """1 層を通す。"""
        x = self.norm1(x + self.attn(x + pos, ref, x, shapes))
        return self.norm2(x + self.linear2(F.relu(self.linear1(x))))


class DecoderLayer(nn.Module):
    """decoder の 1 層(公式の DeformableTransformerDecoderLayer: self-attention → 文への cross-attention → 画像への deformable な
    cross-attention → FFN(fp32)。どれも残差と後置きの LayerNorm)。"""

    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(C, 8, batch_first=True)
        self.ca_text = nn.MultiheadAttention(C, 8, batch_first=True)
        self.cross_attn = DeformAttn(8, LEVELS, POINTS)
        self.linear1, self.linear2 = nn.Linear(C, 2048), nn.Linear(2048, C)
        self.norm2, self.catext_norm, self.norm1, self.norm3 = (nn.LayerNorm(C) for _ in range(4))

    def forward(self, tgt, pos, ref, memory, shapes, text, text_pad, self_mask):
        """1 層を通す。

        Args:
            tgt: (B, Q, C) クエリ。
            pos: (B, Q, C) クエリの位置の埋め込み。
            ref: (B, Q, 4) 参照の枠。
            memory: (B, N, C) encoder の出力。
            shapes: 段ごとの (h, w)。
            text: (B, L, C) 文の特徴。
            text_pad: (B, L) の bool(True = 埋めたトークン)。
            self_mask: (Q, Q) の bool(True = 見ない。denoising のクエリの区切り)か None。

        Returns:
            (B, Q, C)。
        """
        q = tgt + pos
        tgt = self.norm2(tgt + self.self_attn(q, q, tgt, attn_mask=self_mask, need_weights=False)[0])
        tgt = self.catext_norm(tgt + self.ca_text(tgt + pos, text, text, key_padding_mask=text_pad, need_weights=False)[0])
        tgt = self.norm1(tgt + self.cross_attn(tgt + pos, ref, memory, shapes))
        with torch.autocast(tgt.device.type, enabled=False):
            t = tgt.float()
            return self.norm3(t + self.linear2(F.relu(self.linear1(t))))


class ContrastiveEmbed(nn.Module):
    """クエリと文のトークンの内積 / √C + 学習するバイアス(MM-Grounding-DINO の ContrastiveEmbed(log_scale="auto", bias=True)。
    バイアスの初期値は確率 0.01 の logit)。埋めたトークンは −∞。"""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(-math.log((1 - 0.01) / 0.01)))

    def forward(self, x: torch.Tensor, text: torch.Tensor, text_pad: torch.Tensor) -> torch.Tensor:
        """(B, Q, C) と (B, L, C) から (B, Q, L)。"""
        res = x @ text.to(x.dtype).transpose(1, 2) / math.sqrt(x.shape[-1]) + self.bias
        return res.masked_fill(text_pad[:, None], float("-inf"))


class GroundingDINOSeg(nn.Module):
    """Grounding DINO + Mask DINO 型のマスクの head(モジュールの説明)。

    Args:
        categories: 全部のクラス(id の順)。
        train_ids: 学習に含まれるクラスの番号(0 始まり)。
        backbone: timm の backbone の名前。
        img_size: 入力の一辺。
    """

    def __init__(self, categories: list[dict], train_ids: list[int], backbone: str, img_size: int = 512):
        super().__init__()
        from transformers import BertModel, BertTokenizerFast
        tok = BertTokenizerFast.from_pretrained(BERT_NAME, local_files_only=True)
        self.bert = BertModel.from_pretrained(BERT_NAME, local_files_only=True, add_pooling_layer=False)
        self.feat_map = nn.Linear(self.bert.config.hidden_size, C)
        self.names = [tok(clean_name(c["name"]), add_special_tokens=False)["input_ids"] for c in categories]
        self.cls_id, self.sep_id, self.dot_id = tok.cls_token_id, tok.sep_token_id, tok.convert_tokens_to_ids(".")
        self.register_buffer("special", torch.tensor(tok.convert_tokens_to_ids(["[CLS]", "[SEP]", ".", "?"])), persistent=False)
        self.train_ids = list(train_ids)
        self.backbone = create_feature_backbone(backbone, True, img_size, strides=(4, 8, 16, 32))
        chans = self.backbone.feature_info.channels()
        gn = lambda: nn.GroupNorm(32, C)
        self.input_proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, C, 1), gn()) for c in chans[1:]] +
                                        [nn.Sequential(nn.Conv2d(chans[-1], C, 3, 2, 1), gn())])
        self.level_embed = nn.Parameter(torch.empty(LEVELS, C))
        self.fusion_layers = nn.ModuleList(BiAttention() for _ in range(6))
        self.text_layers = nn.ModuleList(TextLayer() for _ in range(6))
        self.enc_layers = nn.ModuleList(EncoderLayer() for _ in range(6))
        self.enc_output, self.enc_output_norm = nn.Linear(C, C), nn.LayerNorm(C)
        self.tgt_embed = nn.Embedding(NUM_QUERIES, C)
        self.dec_layers = nn.ModuleList(DecoderLayer() for _ in range(6))
        self.ref_point_head = MLP(2 * C, C, C, 2)
        self.dec_norm = nn.LayerNorm(C)
        self.dn_embed = nn.Embedding(DN_LABELS + 1, C)  # 最後は埋めた所の「なし」(gtr_seg.denoising_queries の決まり)
        self._transformer_init()
        self.bbox_embed = MLP(C, C, 4, 3)  # decoder の全層で共有(公式の dec_pred_bbox_embed_share)
        self.enc_bbox_embed = MLP(C, C, 4, 3)  # encoder の選び方の枠(公式は bbox_embed の複製で別の重み)
        for m in (self.bbox_embed, self.enc_bbox_embed):
            nn.init.zeros_(m.layers[-1].weight), nn.init.zeros_(m.layers[-1].bias)
        self.cls_embed = nn.ModuleList(ContrastiveEmbed() for _ in range(7))  # encoder の選び方 + decoder の 6 層(層ごとに別)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight), nn.init.zeros_(proj[0].bias)
        nn.init.xavier_uniform_(self.feat_map.weight), nn.init.zeros_(self.feat_map.bias)
        # Mask DINO 型のマスクの head
        self.lateral = nn.Sequential(nn.Conv2d(chans[0], C, 1, bias=False), gn())
        self.output_conv = nn.Sequential(nn.Conv2d(C, C, 3, 1, 1, bias=False), gn(), nn.ReLU())
        self.mask_features = nn.Conv2d(C, C, 1)
        for conv in (self.lateral[0], self.output_conv[0], self.mask_features):
            nn.init.kaiming_uniform_(conv.weight, a=1)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        self.mask_embed = MLP(C, C, C, 3)

    def _transformer_init(self):
        """公式の Transformer._reset_parameters: 2 次元以上の重みを xavier にし(deformable な注意は自分の初期化のまま)、段の
        埋め込みは正規分布。"""
        deform = {id(p) for m in self.modules() if isinstance(m, DeformAttn) for p in m.parameters()}
        for mods in (self.fusion_layers, self.text_layers, self.enc_layers, self.enc_output, self.tgt_embed,
                     self.dec_layers, self.ref_point_head):
            for p in mods.parameters():
                if p.dim() > 1 and id(p) not in deform:
                    nn.init.xavier_uniform_(p)
        nn.init.normal_(self.level_embed)

    # ---- 文 ----
    def caption(self, classes: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
        """クラスの並びから文のトークン([CLS] name1 . name2 . ... [SEP])と、クラスごとの名前のトークンの範囲を作る
        (「name1. name2. 」をトークンにしたものと同じ)。"""
        ids, spans = [self.cls_id], []
        for k in classes:
            spans.append((len(ids), len(ids) + len(self.names[k])))
            ids += self.names[k] + [self.dot_id]
        return (ids + [self.sep_id])[:MAX_TEXT_LEN], spans

    def sample_classes(self, labels: list[int]) -> list[int]:
        """学習で 1 枚の画像に与えるクラスの並び(MM-Grounding-DINO の RandomSamplingNegPos の od_aug と同じ選び方)。"""
        pos = sorted(set(labels))
        full = min(NEG_PER_IMAGE, len(self.train_ids))
        n = full if random.random() < FULL_SAMPLING_PROB else random.randint(1, full)
        neg = [k for k in random.sample(self.train_ids, n) if k not in pos]
        budget = MAX_TEXT_LEN - 2 - sum(len(self.names[k]) + 1 for k in pos)
        kept = []
        for k in neg:  # 文が長くなりすぎない所まで(公式と同じく、越えた所で打ち切る)
            budget -= len(self.names[k]) + 1
            if budget <= 0:
                break
            kept.append(k)
        out = kept + pos
        random.shuffle(out)
        return out

    def encode_text(self, captions: list[list[int]]) -> dict:
        """文を BERT に通して 256 次元にする。

        Returns:
            {"text": (B, L, C), "pad": (B, L) の bool(True = 埋めた), "block": (B, L, L), "pos": (B, L)}。
        """
        n = max(len(c) for c in captions)
        ids = torch.zeros(len(captions), n, dtype=torch.long, device=self.special.device)
        for i, c in enumerate(captions):
            ids[i, :len(c)] = torch.tensor(c, device=ids.device)
        valid = ids != 0
        block, pos = sub_sentence_masks(ids, self.special)
        hidden = self.bert(input_ids=ids, attention_mask=block[:, None], position_ids=pos).last_hidden_state
        return {"text": self.feat_map(hidden), "pad": ~valid, "block": block, "pos": pos}

    # ---- 画像 ----
    def image_features(self, images: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """backbone の 4 段の特徴を、encoder に入れる 4 段(stride 8・16・32・64)にする。"""
        feats = self.backbone(images)
        srcs = [p(f) for p, f in zip(self.input_proj, feats[1:])] + [self.input_proj[-1](feats[-1])]
        return srcs, feats[0]

    def run(self, srcs: list[torch.Tensor], c2: torch.Tensor, tx: dict, dn: tuple | None) -> dict:
        """encoder・クエリの選び方・decoder・マスクの head を通す。

        Args:
            srcs: 4 段の (B, C, h, w)。
            c2: backbone の stride 4 の特徴。
            tx: encode_text の出力。
            dn: denoising のクエリ(gtr_seg.denoising_queries の出力)か None。

        Returns:
            {"layers": [{"logits": (B, Q', L), "boxes": (B, Q', 4), "mask_embed": (B, Q', C)}](encoder の選び方 + decoder の 6 層。
             denoising があるときは Q' = D + Q), "num_dn": D, "mask_features": (B, C, S/4, S/4)}。
        """
        shapes = [tuple(s.shape[-2:]) for s in srcs]
        x = torch.cat([rearrange(s, "b c h w -> b (h w) c") for s in srcs], dim=1)  # (B, N, C)
        pos = torch.cat([rearrange(sine_pos(s, 20.0), "b c h w -> b (h w) c") + self.level_embed[i]
                         for i, s in enumerate(srcs)], dim=1)
        ref = torch.cat([torch.stack(torch.meshgrid((torch.arange(h, device=x.device) + 0.5) / h,
                                                    (torch.arange(w, device=x.device) + 0.5) / w, indexing="ij")[::-1], -1)
                         .reshape(-1, 2) for h, w in shapes])  # (N, 2) 各トークンの中心の x, y
        ref = repeat(ref, "n two -> b n two", b=len(x))
        text, pad = tx["text"], tx["pad"]
        tpos = text_sine(tx["pos"])
        for fuse, tl, el in zip(self.fusion_layers, self.text_layers, self.enc_layers):
            x, text = fuse(x, text, pad)
            text = tl(text, tpos, tx["block"])
            x = el(x, pos, ref, shapes)
        memory = x
        # クエリの選び方: 位置ごとの最初の枠(中心 = その位置、幅・高さ = 0.05 × 2^段)
        wh = torch.cat([torch.full((h * w, 2), 0.05 * 2 ** i, device=x.device) for i, (h, w) in enumerate(shapes)])
        props = torch.cat([ref[0], wh], -1)  # (N, 4)
        ok = ((props > 0.01) & (props < 0.99)).all(-1)  # (N,)
        props = inverse_sigmoid(props).masked_fill(~ok[:, None], float("inf"))
        out_mem = self.enc_output_norm(self.enc_output(memory.masked_fill(~ok[None, :, None], 0)))
        enc_logits = self.cls_embed[0](out_mem, text, pad)  # (B, N, L)
        enc_coord = self.enc_bbox_embed(out_mem) + props  # (B, N, 4) sigmoid の前
        top = enc_logits.amax(-1).topk(NUM_QUERIES, dim=1).indices  # (B, Q)
        gather = lambda t: torch.gather(t, 1, repeat(top, "b q -> b q c", c=t.shape[-1]))
        ref_enc = gather(enc_coord)  # (B, Q, 4)
        tgt_enc = gather(out_mem)
        layers = [{"logits": gather(enc_logits), "boxes": ref_enc.sigmoid(),
                   "mask_embed": self.mask_embed(self.dec_norm(tgt_enc))}]
        tgt = repeat(self.tgt_embed.weight, "q c -> b q c", b=len(x))
        ref_un = ref_enc.detach()
        num_dn, self_mask = 0, None
        if dn is not None:
            num_dn = dn[3]["num_dn"]
            tgt, ref_un = torch.cat([dn[0], tgt], 1), torch.cat([dn[1], ref_un], 1)
            total = num_dn + NUM_QUERIES
            self_mask = torch.zeros(total, total, dtype=torch.bool, device=x.device)
            self_mask[num_dn:, :num_dn] = True  # 選んだクエリは denoising のクエリを見ない
            self_mask[:num_dn, :num_dn] = dn[2]
        boxes = ref_un.sigmoid()
        prev = boxes  # 予測の枠の土台(前の層が直した枠。勾配を止めない。DINO の look forward twice)
        for layer in self.dec_layers:
            qpos = self.ref_point_head(box_sine(boxes))
            tgt = layer(tgt, qpos, boxes, memory, shapes, text, pad, self_mask)
            hs = self.dec_norm(tgt)
            new = (self.bbox_embed(tgt) + inverse_sigmoid(boxes, INV_EPS)).sigmoid()  # 次の層の参照(正規化の前の出力で直す)
            out_boxes = (self.bbox_embed(hs) + inverse_sigmoid(prev, INV_EPS)).sigmoid()  # 予測(正規化の後の出力。公式と同じ)
            layers.append({"hs": hs, "boxes": out_boxes, "mask_embed": self.mask_embed(hs)})
            prev, boxes = new, new.detach()
        for i, lay in enumerate(layers[1:], start=1):
            lay["logits"] = self.cls_embed[i](lay.pop("hs"), text, pad)
        # 画素の埋め込み: backbone の stride 4 + encoder の stride 8 の出力の拡大
        h0, w0 = shapes[0]
        m8 = rearrange(memory[:, :h0 * w0], "b (h w) c -> b c h w", h=h0)
        lat = self.lateral(c2)
        y = self.output_conv(lat + F.interpolate(m8.to(lat.dtype), size=lat.shape[-2:], mode="bilinear", align_corners=False))
        return {"layers": layers, "num_dn": num_dn, "mask_features": self.mask_features(y)}

    def forward(self, images: torch.Tensor, targets: list[dict]) -> dict:
        """学習の forward。

        Args:
            images: (B, 3, S, S)。
            targets: 画像ごとの {"labels": (T_i,) クラスの番号, "masks": (T_i, S, S)}(枠はマスクから作る)。

        Returns:
            run の出力 + {"positive_maps": 画像ごとの (T_i, L) の 0/1(正解ごとの名前のトークン), "text_pad": (B, L)}。
        """
        captions, maps, dn_labels = [], [], []
        for t in targets:
            labels = t["labels"].tolist()
            classes = self.sample_classes(labels)
            ids, spans = self.caption(classes)
            where = {k: i for i, k in enumerate(classes)}
            captions.append(ids)
            maps.append([spans[where[k]] for k in labels])
            dn_labels.append(torch.tensor([where[k] for k in labels], dtype=torch.long, device=images.device))
        tx = self.encode_text(captions)
        n = tx["text"].shape[1]
        positive = []
        for spans in maps:
            pm = torch.zeros(len(spans), n, device=images.device)
            for j, (s, e) in enumerate(spans):
                pm[j, s:min(e, n)] = 1
            positive.append(pm)
        boxes = targets_from_masks(targets, images.shape[-2:])["boxes"]  # (T, 4) マスクから作った正解の枠
        dn = denoising_queries({"labels": torch.cat(dn_labels), "boxes": boxes,
                                "counts": [len(t["labels"]) for t in targets]}, DN_LABELS, self.dn_embed, 1, NUM_DN)
        srcs, c2 = self.image_features(images)
        out = self.run(srcs, c2, tx, dn)
        out["positive_maps"], out["text_pad"] = positive, tx["pad"]
        out["dn_meta"] = dn[3] if dn is not None else None
        return out

    @torch.no_grad()
    def predict(self, images: torch.Tensor, top_k: int = 300, chunk: int = EVAL_CHUNK) -> dict:
        """推論: 全部のクラスを chunk 個ずつの文に分けて通し、クラスの点数(名前のトークンの確率の平均)の上位 top_k 個
        (クエリ, クラス)を残す。マスクは残した候補だけ計算する。

        Returns:
            {"logits": (B, top_k, K)(残した候補のクラスの列だけ点数の logit。ほかは −1e4), "boxes": (B, top_k, 4),
             "masks": (B, top_k, S/4, S/4)}。後処理は rfdetr_to_predictions。
        """
        srcs, c2 = self.image_features(images)
        b, k = len(images), len(self.names)
        best = None
        for c0 in range(0, k, chunk):
            cls = list(range(c0, min(c0 + chunk, k)))
            ids, spans = self.caption(cls)
            tx = {key: repeat(v, "1 ... -> b ...", b=b) for key, v in self.encode_text([ids]).items()}
            out = self.run(srcs, c2, tx, None)
            last = out["layers"][-1]
            prob = last["logits"].float().sigmoid()  # (B, Q, L)
            score = torch.stack([prob[..., s:e].mean(-1) for s, e in spans], -1)  # (B, Q, chunk)
            s, idx = score.flatten(1).topk(min(top_k, score[0].numel()), dim=1)  # (B, top_k)
            qi, ci = idx // len(cls), idx % len(cls)
            emb = torch.gather(last["mask_embed"], 1, repeat(qi, "b r -> b r c", c=C))
            cand = (s, ci + c0, torch.gather(last["boxes"], 1, repeat(qi, "b r -> b r f", f=4)).float(),
                    torch.einsum("brc,bchw->brhw", emb, out["mask_features"]).float())
            if best is not None:
                cand = tuple(torch.cat([a, c], 1) for a, c in zip(best, cand))
            keep = cand[0].topk(min(top_k, cand[0].shape[1]), dim=1).indices
            best = tuple(torch.gather(a, 1, keep.view(*keep.shape, *[1] * (a.dim() - 2)).expand(-1, -1, *a.shape[2:]))
                         for a in cand)
        s, c, boxes, masks = best
        logits = torch.full((b, s.shape[1], k), -1e4, device=images.device)
        logits.scatter_(2, c[..., None], inverse_sigmoid(s, eps=1e-6)[..., None])
        return {"logits": logits, "boxes": boxes, "masks": masks}
