"""FC-CLIP(exp00402 の P2。Yu ら NeurIPS 2023、"Convolutions Die Hard")の自作のモデル。

参考: 論文と公式のコード(bytedance/fc-clip の fcclip.py・modeling/backbone/clip.py・
modeling/transformer_decoder/fcclip_transformer_decoder.py、configs の ConvNeXt-L の値)。
自作の Mask2Former(models/mask2former.py)に、次の 3 つを入れる:
    1. backbone: 凍結した CLIP の ConvNeXt-L(open_clip の convnext_large_d_320 / laion2b_s29b_b131k_ft_soup)。
       stride 4・8・16・32 の段を pixel decoder(MSDeformAttn。公式と同じ)に渡す
    2. 分類(学習する分類): decoder のクエリ(LayerNorm の後)に、マスクの中の画素の特徴の平均(LayerNorm + 線形)を足して
       MLP で CLIP の埋め込みの次元(768)にし、クラスの文の特徴との cos × 学習する温度(最初 1/0.07、上限 100)。
       クラスの文の特徴は、クラスの同義語ごとに 14 個の型(ViLD の型)の平均、同義語の中の最大をとる。物体なしは学習する埋め込み
    3. 推論の掛け合わせ: 凍結した CLIP の最後の段の特徴を予測マスクの中で平均し、CLIP の head に通して分類した確率(固定の分類)と、
       学習する分類の確率を、学習に含まれるクラスは 学習^0.6 × 固定^0.4、学習に含まれないクラスは 学習^0.2 × 固定^0.8 で
       掛け合わせる(公式の ConvNeXt-L の設定は、マスクが空のクエリも同じ重み)。物体なしの確率は学習する分類のまま
学習で分類に使うクラスは、学習のセットに含まれるクラスだけ(公式と同じく学習のクラスの名前だけを分類の相手にする。ほかのクラスの
値は、softmax で 0 になる定数にする)。公式の学習は CLIP の stochastic depth(0.1)が学習のモードで動く(重みは固定)。ここも同じ。

形の記号: B = 画像の数、Q = クエリの数、K = クラスの数、N = 全部のクラスの同義語の数、E = CLIP の埋め込みの次元、
C = decoder の次元
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from segmentation.instance_segmentation.lib_common.models.mask2former import D_MODEL, Mask2Former

CLIP_NAME, CLIP_WEIGHTS = "convnext_large_d_320", "laion2b_s29b_b131k_ft_soup"
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ALPHA, BETA = 0.4, 0.8  # 掛け合わせの固定の分類の重み(学習に含まれるクラス / 含まれないクラス)
MASKED_LOGIT = -1e4  # 学習で分類の相手にしないクラスの値(softmax で 0)
VILD_PROMPT = ["a photo of a {}.", "This is a photo of a {}", "There is a {} in the scene", "There is the {} in the scene",
               "a photo of a {} in the scene", "a photo of a small {}.", "a photo of a medium {}.", "a photo of a large {}.",
               "This is a photo of a small {}.", "This is a photo of a medium {}.", "This is a photo of a large {}.",
               "There is a small {} in the scene.", "There is a medium {} in the scene.", "There is a large {} in the scene."]


def class_synonyms(categories: list[dict]) -> list[list[str]]:
    """クラスごとの同義語(LVIS の synonyms。"_" は空白)。"""
    return [[s.replace("_", " ") for s in (c.get("synonyms") or [c["name"]])] for c in categories]


class FrozenCLIP(nn.Module):
    """凍結した CLIP の ConvNeXt(画像の段の特徴、マスクの中の分類、文の特徴)。"""

    def __init__(self, pretrained: bool = True, lora_rank: int = 0):
        """
        Args:
            pretrained: 公式の重みを読むか。
            lora_rank: 0 より大きければ、画像の部分の全ブロックの MLP(fc1・fc2)に peft の LoRA(この rank、alpha = 2 × rank)を
                足して学習できるようにする(ほかの方式と同じく画像の backbone を学習するための版。元の重みは凍結のまま)。
                学習に含まれないクラスの分類(推論の掛け合わせ)は、LoRA を外した元の CLIP の特徴で行う(frozen_last)。
        """
        super().__init__()
        import open_clip
        weight = None
        if pretrained:  # 公式の重み(Hugging Face の safetensors。open_clip に場所を渡して読ませる)
            from huggingface_hub import hf_hub_download
            weight = hf_hub_download(open_clip.get_pretrained_cfg(CLIP_NAME, CLIP_WEIGHTS)["hf_hub"].strip("/"),
                                     "open_clip_model.safetensors")
        self.clip = open_clip.create_model(CLIP_NAME, pretrained=weight)
        self.tokenizer = open_clip.get_tokenizer(CLIP_NAME)
        for p in self.clip.parameters():
            p.requires_grad_(False)
        self.lora = lora_rank > 0
        if self.lora:  # LoRA の重みだけが学習される(元の重みは上で凍結した)
            from peft import LoraConfig, inject_adapter_in_model
            inject_adapter_in_model(LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, target_modules=["mlp.fc1", "mlp.fc2"]),
                                    self.clip.visual.trunk)
        trunk = self.clip.visual.trunk
        self.feature_info = type("Info", (), {"channels": lambda _: [s.blocks[-1].mlp.fc2.out_features
                                                                       for s in trunk.stages]})()
        # データの正規化(ImageNet の平均・標準偏差)を CLIP の正規化に直す: x_clip = x × a + b
        a = torch.tensor(IMAGENET_STD) / torch.tensor(CLIP_STD)
        b = (torch.tensor(IMAGENET_MEAN) - torch.tensor(CLIP_MEAN)) / torch.tensor(CLIP_STD)
        self.register_buffer("a", a[None, :, None, None], persistent=False)
        self.register_buffer("b", b[None, :, None, None], persistent=False)

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """stride 4・8・16・32 の段の特徴(公式の res2〜res5)。最後の段は分類の掛け合わせにも使う(公式の clip_vis_dense)。"""
        trunk = self.clip.visual.trunk
        x = trunk.stem(images * self.a + self.b)
        feats = []
        for stage in trunk.stages:
            x = stage(x)
            feats.append(x)
        feats[-1] = trunk.norm_pre(feats[-1])
        return feats

    @torch.no_grad()
    def frozen_last(self, images: torch.Tensor) -> torch.Tensor:
        """LoRA を外した元の CLIP の最後の段の特徴(学習に含まれないクラスの分類に使う。LoRA がなければ forward と同じ)。"""
        from peft.tuners.tuners_utils import BaseTunerLayer
        layers = [m for m in self.clip.visual.trunk.modules() if isinstance(m, BaseTunerLayer)]
        for m in layers:
            m.enable_adapters(False)
        try:
            return self.forward(images)[-1]
        finally:
            for m in layers:
                m.enable_adapters(True)

    def classify_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        """マスクの中で平均した最後の段の特徴 (B, Q, C5) を、CLIP の head に通して埋め込み (B, Q, E) にする。"""
        b, q, c = pooled.shape
        x = self.clip.visual.trunk.head(rearrange(pooled, "b q c -> (b q) c 1 1"))
        return rearrange(self.clip.visual.head(x), "(b q) e -> b q e", b=b)

    @torch.no_grad()
    def text_classifier(self, synonyms: list[list[str]], batch: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        """クラスの文の特徴: 同義語ごとに 14 個の型の特徴を正規化して平均し、もう一度正規化する。

        Returns:
            (同義語ごとの特徴 (N, E), 同義語のクラスの番号 (N,))。
        """
        names = [s for syn in synonyms for s in syn]
        owner = torch.tensor([k for k, syn in enumerate(synonyms) for _ in syn])
        texts = [t.format(n) for n in names for t in VILD_PROMPT]
        dev = self.a.device
        feats = torch.cat([F.normalize(self.clip.encode_text(self.tokenizer(texts[i:i + batch]).to(dev)).float(), dim=-1)
                           for i in range(0, len(texts), batch)])
        feats = F.normalize(rearrange(feats, "(n t) e -> n t e", t=len(VILD_PROMPT)).mean(1), dim=-1)
        return feats.cpu(), owner


def classify(emb: torch.Tensor, text: torch.Tensor, owner: torch.Tensor, num_classes: int, scale: torch.Tensor) -> torch.Tensor:
    """埋め込みとクラスの文の特徴の cos × 温度。クラスの値は同義語の中の最大(公式の max の ensemble)。

    Args:
        emb: (B, Q, E)。text: (N, E)。owner: (N,)。num_classes: K。scale: 温度(exp の後)。

    Returns:
        (B, Q, K)。
    """
    s = scale * F.normalize(emb, dim=-1) @ text.to(emb.dtype).T  # (B, Q, N)
    out = s.new_full((*s.shape[:2], num_classes), float("-inf"))
    return out.scatter_reduce(2, owner.expand(*s.shape[:2], -1), s, reduce="amax", include_self=True)


class FCCLIP(Mask2Former):
    """FC-CLIP(モジュールの説明)。

    Args:
        categories: クラスの一覧(id の順。同義語を使う)。
        train_ids: 学習に含まれるクラスの番号(0 始まり)。
        text_cache: クラスの文の特徴(FrozenCLIP.text_classifier の出力)の保存先。あれば読み、なければ作って保存する
            (14 個の型 × 全部の同義語を CLIP の文の部分に通すので、GPU があれば GPU で計算する)。None なら毎回作る。
        pretrained: CLIP の学習済みの重みを読むか。
        init_logit_scale: 学習した分類の cos 類似度に掛ける倍率(温度の逆数)の初期値。公式は 1/0.07 ≈ 14.3(上限 100)。
            似た名前のクラスが多い(LVIS)と、14.3 では正解のクラスの確率が上がりにくい。
        clip_lora_rank: 0 より大きければ CLIP の画像の部分に LoRA を足して学習する(FrozenCLIP の lora_rank)。
        **kwargs: Mask2Former の引数(既定は公式の ConvNeXt-L の設定: クエリ 250、decoder 9 層、MSDeformAttn)。
    """

    def __init__(self, categories: list[dict], train_ids: list[int], text_cache: Path | None = None, pretrained: bool = True,
                 init_logit_scale: float = 1 / 0.07, clip_lora_rank: int = 0, num_queries: int = 250, dec_layers: int = 9,
                 pixel_decoder: str = "msdeform", **kwargs):
        clip = FrozenCLIP(pretrained, lora_rank=clip_lora_rank)
        super().__init__(len(categories), clip, num_queries=num_queries, dec_layers=dec_layers, pixel_decoder=pixel_decoder,
                         **kwargs)
        embed = clip.clip.visual.head.mlp.fc2.out_features
        del self.class_embed
        self.class_embed = nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.ReLU(), nn.Linear(D_MODEL, D_MODEL), nn.ReLU(),
                                         nn.Linear(D_MODEL, embed))
        self.pool_proj = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, D_MODEL))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(init_logit_scale)))
        self.void = nn.Embedding(1, embed)
        if text_cache is not None and text_cache.exists():
            feats, owner = torch.load(text_cache)
        else:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            feats, owner = clip.to(dev).text_classifier(class_synonyms(categories))
            clip.cpu()
            if text_cache is not None:
                text_cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save((feats, owner), text_cache)
        self.register_buffer("text", feats, persistent=False)
        self.register_buffer("owner", owner, persistent=False)
        in_train = torch.zeros(len(categories), dtype=torch.bool)
        in_train[train_ids] = True
        self.register_buffer("in_train", in_train, persistent=False)
        # 公式の category_overlapping_mask: 学習のクラスの名前(同義語)と名前が 1 つでも重なるクラスを「学習に含まれる」扱いにする
        syn = class_synonyms(categories)
        train_names = {s for k in train_ids for s in syn[k]}
        self.register_buffer("overlap", torch.tensor([not train_names.isdisjoint(s) for s in syn]), persistent=False)
        self.num_classes = len(categories)

    def _logits(self, emb: torch.Tensor) -> torch.Tensor:
        """学習する分類の値 (B, Q, K+1)(最後が物体なし)。学習では学習に含まれないクラスを相手にしない。"""
        scale = self.logit_scale.exp().clamp(max=100)
        cls = classify(emb, self.text, self.owner, self.num_classes, scale)
        if self.training:
            cls = cls.masked_fill(~self.in_train, MASKED_LOGIT)
        void = scale * F.normalize(emb, dim=-1) @ F.normalize(self.void.weight, dim=-1).to(emb.dtype).T  # (B, Q, 1)
        return torch.cat([cls, void], dim=-1)

    def _predict(self, q: torch.Tensor, mask_feat: torch.Tensor, next_size):
        """Mask2Former._predict の分類を、マスクの中の平均 + クエリ → 文の特徴との cos に替えたもの(戻り値は同じ)。"""
        q = self.decoder_norm(q)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_embed(q), mask_feat)
        with torch.no_grad():  # 公式の MaskPooling: マスク(> 0、勾配を切る)の中の画素の特徴の平均
            m = (masks.detach() > 0).to(mask_feat.dtype)
            m = m / (m.sum((-2, -1), keepdim=True) + 1e-8)
        pooled = torch.einsum("bchw,bqhw->bqc", mask_feat, m)
        logits = self._logits(self.class_embed(self.pool_proj(pooled) + q))
        attn = F.interpolate(masks, size=next_size, mode="bilinear", align_corners=False)
        attn = rearrange(attn.sigmoid() < 0.5, "b q h w -> b q (h w)")
        attn[attn.all(-1)] = False
        attn = attn.repeat_interleave(self.nhead, dim=0).detach()
        return logits, masks, attn

    def forward(self, images: torch.Tensor) -> list[dict]:
        """Mask2Former.forward と同じ。推論では最後の層の logits を、掛け合わせた確率の log にする(物体なしを最後に含む)。"""
        if self.training:
            return super().forward(images)
        feats = self.backbone(images)
        # 凍結した CLIP の最後の段 (B, C5, h, w)。LoRA の版は、LoRA を外した元の CLIP の特徴を別に計算する
        dense = self.backbone.frozen_last(images) if self.backbone.lora else feats[-1]
        cache = self.backbone.forward
        self.backbone.forward = lambda _: feats  # 同じ画像の特徴を Mask2Former.forward で使い回す
        try:
            outs = super().forward(images)
        finally:
            self.backbone.forward = cache
        last = outs[-1]
        masks = F.interpolate(last["masks"], size=dense.shape[-2:], mode="bilinear", align_corners=False)
        m = (masks > 0).to(dense.dtype)
        pooled = torch.einsum("bchw,bqhw->bqc", dense, m / (m.sum((-2, -1), keepdim=True) + 1e-8))
        out_vocab = classify(self.backbone.classify_pooled(pooled), self.text, self.owner, self.num_classes,
                             self.backbone.clip.logit_scale.exp()).float().softmax(-1)  # (B, Q, K) 固定の分類
        in_vocab = last["logits"][..., :-1].float().softmax(-1)  # (B, Q, K) 学習する分類(物体なしを除く)
        w = torch.where(self.overlap, ALPHA, BETA)  # (K,)
        cls = (in_vocab ** (1 - w) * out_vocab ** w).log()
        void = last["logits"].float().softmax(-1)[..., -1:]
        last["logits"] = torch.log(torch.cat([cls.softmax(-1) * (1 - void), void], dim=-1) + 1e-8)
        return outs
