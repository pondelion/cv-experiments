"""GTR 系(gtr_seg.GTRSeg)の分類の部分を、クラスの名前の文の特徴との類似度に替えたオープンボキャブラリーの版(exp00402 の S1〜S4)。

S1: 分類の線形層(encoder の候補のスコア・decoder の層ごとのスコア)を TextClassifier に替える。クエリの特徴を線形の層で文の特徴の
    次元に写して L2 正規化し、クラスごとの文の特徴(固定。L2 正規化済み)との cos の類似度 × 温度 + バイアスをロジットにする
    (温度は CLIP と同じく学習する。バイアスは元の線形層と同じく最初の確率 0.01 から学習する)。denoising に入れるクラスの埋め込みも、
    文の特徴を線形の層で写したもの(TextEmbed)に替える
S2: S1 + encoder の出力の画像の特徴が、使えるクラスの文の特徴に cross-attention する層(TextFusion)を 1 つ足す
S3: S1 の重みのまま、推論のときだけ、凍結した CLIP の画像の特徴をマスクの中で平均した分類と掛け合わせる(clip_dense.py)
S4: S1 + 学習で 1 枚のまとめごとに、使えるクラスを「写っているクラス + 無作為に選んだクラス」の vocab_size 個に絞る

使えるクラス(active): ロジットを出すクラスの集まり。学習では学習に含まれるクラスだけ(学習に含まれないクラスの名前を学習で見せない)、
推論では全部のクラス。使えないクラスのロジットは、勾配の流れない定数 MASKED_LOGIT にする(確率 ≈ 0 なので、損失・候補の選び方・
正解の割り当てに効かない)。クラスの番号はデータと同じ(COCO の category_id − 1)のまま。

形の記号: B = まとめの画像の数、N = 画像の特徴の位置の数、M = クエリの数、K = 全部のクラスの数、E = 文の特徴の次元、
C = モデルの特徴の次元
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from segmentation.instance_segmentation.lib_common.models.gtr_seg import GTRSeg

MASKED_LOGIT = -30.0  # 使えないクラスのロジット(sigmoid で約 1e-13)
# cos の類似度に掛ける温度は学習する(CLIP と同じ初期値 1/0.07・上限 100)。固定の 50(Detic の値)では、CLIP の文の特徴はクラスどうしの
# cos が高い(dog と airplane でも 0.84)ため最初のロジットのばらつきが線形層の約 4 倍(標準偏差 2.2 と 0.57)になり、損失が約 75,000
# (線形層は約 210)になった。初期値 1/0.07 ではばらつきが線形層とほぼ同じになる
INIT_SCALE, MAX_SCALE = 1 / 0.07, 100.0


class Vocabulary(nn.Module):
    """クラスの文の特徴と、使えるクラスの印を持つ(全部の分類の層で共有する)。

    Args:
        text: (K, E) の文の特徴(L2 正規化済み)。
        train_ids: 学習に含まれるクラスの番号(0 始まり)。学習のときは、このクラスだけを使える。
    """

    def __init__(self, text: torch.Tensor, train_ids: list[int]):
        super().__init__()
        self.register_buffer("text", text.float(), persistent=False)  # (K, E)
        in_train = torch.zeros(len(text), dtype=torch.bool)
        in_train[train_ids] = True
        self.register_buffer("in_train", in_train, persistent=False)  # (K,)
        self.register_buffer("active", in_train.clone(), persistent=False)  # (K,) 今ロジットを出すクラス
        self.train_ids = torch.as_tensor(train_ids)

    def current(self) -> torch.Tensor:
        """今使えるクラスの印。学習では active(S4 で絞ることがある)、推論では全部のクラス。

        Returns:
            (K,) の bool。
        """
        return self.active if self.training else torch.ones_like(self.active)


class TextClassifier(nn.Module):
    """nn.Linear(C, K) の代わりの、文の特徴との類似度の分類。

    Args:
        vocab: 共有する Vocabulary(この層の子にはしない。重みの名前が層ごとに重ならないように)。
        dim: 入力の特徴の次元 C。
        prior_prob: 最初のクラスの確率(バイアスの初期値)。
    """

    def __init__(self, vocab: Vocabulary, dim: int, prior_prob: float = 0.01):
        super().__init__()
        object.__setattr__(self, "vocab", vocab)
        self.proj = nn.Linear(dim, vocab.text.shape[1])
        self.bias = nn.Parameter(torch.tensor(-math.log((1 - prior_prob) / prior_prob)))
        self.log_scale = nn.Parameter(torch.tensor(math.log(INIT_SCALE)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ロジットを出す。

        Args:
            x: (..., C)。

        Returns:
            (..., K)。使えないクラスは MASKED_LOGIT。
        """
        z = F.normalize(self.proj(x), dim=-1)  # (..., E)
        scale = self.log_scale.clamp(max=math.log(MAX_SCALE)).exp()
        logits = scale * z @ self.vocab.text.to(z.dtype).T + self.bias  # (..., K)
        active = self.vocab.current()
        return torch.where(active, logits, torch.full_like(logits, MASKED_LOGIT))


class TextEmbed(nn.Module):
    """denoising のクエリに入れるクラスの埋め込み(nn.Embedding(K + 1, C, padding_idx=K) の代わり)。

    Args:
        vocab: 共有する Vocabulary。
        dim: 出力の次元 C。
    """

    def __init__(self, vocab: Vocabulary, dim: int):
        super().__init__()
        object.__setattr__(self, "vocab", vocab)
        self.proj = nn.Linear(vocab.text.shape[1], dim)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """クラスの番号を埋め込みにする。

        学習では、denoising のクラスの入れ替え(gtr_seg.denoising_queries)で使えないクラスが選ばれたら、使えるクラスから無作為に
        選び直す(学習に含まれないクラスの名前を学習で見せないため)。番号 K(埋めた所)は 0 のベクトル。

        Args:
            idx: クラスの番号 (...)(0〜K)。

        Returns:
            (..., C)。
        """
        k = len(self.vocab.text)
        pad = idx >= k
        idx = idx.clamp(max=k - 1)
        if self.training:
            ok = self.vocab.current()
            bad = ~ok[idx] & ~pad
            if bad.any():
                choices = ok.nonzero()[:, 0]  # 使えるクラスの番号
                idx = idx.clone()
                idx[bad] = choices[torch.randint(len(choices), (int(bad.sum()),), device=idx.device)]
        emb = self.proj(self.vocab.text[idx])  # (..., C)
        return emb * (~pad)[..., None].to(emb.dtype)


class TextFusion(nn.Module):
    """画像の特徴が、使えるクラスの文の特徴に cross-attention する層(S2)。pre-norm の注意 + FFN、どちらも残差。

    Args:
        vocab: 共有する Vocabulary。
        dim: 画像の特徴の次元 C。
        heads: 注意の頭の数。
        ffn: FFN の中間の次元。
    """

    def __init__(self, vocab: Vocabulary, dim: int, heads: int = 8, ffn: int = 1024):
        super().__init__()
        object.__setattr__(self, "vocab", vocab)
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv = nn.Linear(dim, dim), nn.Linear(vocab.text.shape[1], 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)  # 最初は何も足さない(S1 と同じ出力から始める)
        nn.init.zeros_(self.ffn[-1].weight), nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """画像の特徴に、文の特徴から集めたものを足す。

        Args:
            x: (B, N, C)。

        Returns:
            (B, N, C)。
        """
        active = self.vocab.current()
        text = self.vocab.text[active].to(x.dtype)  # (K', E) 使えるクラスだけ
        k, v = rearrange(self.kv(text), "k (two h d) -> two 1 h k d", two=2, h=self.heads)  # 2 × (1, H, K', D)
        q = rearrange(self.q(self.norm1(x)), "b n (h d) -> b h n d", h=self.heads)  # (B, H, N, D)
        a = F.scaled_dot_product_attention(q, k.expand(len(x), -1, -1, -1), v.expand(len(x), -1, -1, -1))
        x = x + self.out(rearrange(a, "b h n d -> b n (h d)"))  # (B, N, C)
        return x + self.ffn(self.norm2(x))


class OVGTRSeg(GTRSeg):
    """オープンボキャブラリーの GTR 系(モジュールの説明の S1・S2・S4)。

    Args:
        text: (K, E) のクラスの文の特徴(vision_language_encoders.load_or_build)。
        train_ids: 学習に含まれるクラスの番号(0 始まり)。
        fusion: S2 の TextFusion を encoder の後に足すか。
        vocab_size: S4: 学習でまとめごとに使うクラスの数(写っているクラス + 無作為のクラス)。0 なら絞らない(S1・S2)。
        **kwargs: GTRSeg の引数(num_classes は text の数にする)。
    """

    def __init__(self, text: torch.Tensor, train_ids: list[int], fusion: bool = False, vocab_size: int = 0, **kwargs):
        kwargs["num_classes"] = len(text)
        super().__init__(**kwargs)
        dim = self.query_pos_head.layers[-1].out_features
        self.vocab = Vocabulary(text, train_ids)
        self.vocab_size = vocab_size
        self.enc_score_head = nn.ModuleList(TextClassifier(self.vocab, dim) for _ in self.enc_score_head)
        self.score_head = nn.ModuleList(TextClassifier(self.vocab, dim) for _ in self.score_head)
        self.denoising_class_embed = TextEmbed(self.vocab, dim)
        self.fusion = TextFusion(self.vocab, dim) if fusion else None

    def encode(self, images: torch.Tensor) -> list[torch.Tensor]:
        """backbone と encoder を通し、S2 なら全部の段の特徴をまとめて TextFusion に通す。

        Args:
            images: (B, 3, S, S)。

        Returns:
            段ごとの特徴 L × (B, C, h_l, w_l)。
        """
        feats = super().encode(images)
        if self.fusion is None:
            return feats
        shapes = [f.shape[-2:] for f in feats]
        x = self.fusion(torch.cat([rearrange(f, "b c h w -> b (h w) c") for f in feats], 1))  # (B, N, C)
        out, i = [], 0
        for h, w in shapes:
            out.append(rearrange(x[:, i:i + h * w], "b (h w) c -> b c h w", h=h, w=w))
            i += h * w
        return out

    def sample_vocabulary(self, targets: dict | None) -> None:
        """S4: このまとめで使うクラスを、写っているクラス + 学習に含まれるクラスから無作為に選んだクラスの vocab_size 個にする。

        Args:
            targets: denoising の正解(rfdetr_criterion.targets_from_masks の出力。"labels" はまとめの全部の物体の (T,))。
        """
        v = self.vocab
        if not self.vocab_size or targets is None:
            v.active.copy_(v.in_train)
            return
        active = torch.zeros_like(v.in_train)
        active[targets["labels"].long()] = True
        rest = (v.in_train & ~active).nonzero()[:, 0]
        n_more = max(self.vocab_size - int(active.sum()), 0)
        active[rest[torch.randperm(len(rest), device=rest.device)[:n_more]]] = True
        v.active.copy_(active)

    def forward(self, images: torch.Tensor, targets: dict | None = None, **kwargs) -> dict:
        """学習なら、使えるクラスを決めてから GTRSeg の forward を呼ぶ(引数・出力は GTRSeg と同じ)。

        Args:
            images: (B, 3, S, S)。
            targets: 学習のときの正解(GTRSeg.forward と同じ)。
            **kwargs: GTRSeg.forward のほかの引数。

        Returns:
            GTRSeg.forward と同じ。
        """
        if self.training:
            self.sample_vocabulary(targets)
        return super().forward(images, targets, **kwargs)
