"""凍結した CLIP の画像の特徴で、予測したマスクの分類を補う(exp00402 の S3。推論のときだけ使う)。

手順:
1. 画像を CLIP ViT-B/16(OpenAI。文の特徴と同じ組の画像の部分)に通し、位置ごとの特徴を取る。CLIP の ViT は最後の層の注意で
   位置ごとの特徴が文と揃わなくなるので、MaskCLIP と同じく最後の層の注意の value だけを使う(問いと鍵の注意・残差・FFN を通さず、
   value → 出力の射影 → 最後の LayerNorm → 文の空間への射影)。位置の埋め込みは入力の大きさに補間する
2. 予測したマスク(sigmoid の値)で、位置ごとの特徴を重み付きで平均し、L2 正規化してクラスの文の特徴との cos の類似度を出す。
   CLIP の温度(100)を掛けてクラスの softmax にする
3. 学習したモデルの確率 p と、CLIP の確率 q を幾何平均で掛け合わせる: 学習に含まれるクラスは p^(1−α)·q^α、含まれないクラスは
   p^(1−β)·q^β(FC-CLIP と同じ形と値: α = 0.4、β = 0.8)

形の記号: B = 画像の数、M = クエリの数、K = クラスの数、E = 文の特徴の次元、h・w = CLIP の位置の縦・横の数
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

CLIP_NAME = "openai/clip-vit-base-patch16"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ALPHA, BETA = 0.4, 0.8  # 学習に含まれる / 含まれないクラスの CLIP の重み(FC-CLIP の既定)
CLIP_TEMPERATURE = 100.0


class CLIPDense(nn.Module):
    """凍結した CLIP の画像の部分で、位置ごとの、文と揃った特徴を出す(MaskCLIP の取り出し方)。"""

    def __init__(self, model_name: str = CLIP_NAME):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        m = CLIPVisionModelWithProjection.from_pretrained(model_name, local_files_only=True)
        self.vision, self.proj = m.vision_model, m.visual_projection
        self.requires_grad_(False).eval()
        # 入力(ImageNet の平均・標準偏差で正規化済み)を CLIP の正規化に直す: x_clip = x · scale + shift
        mi, si, mc, sc = (torch.tensor(v).view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD, CLIP_MEAN, CLIP_STD))
        self.register_buffer("scale", si / sc, persistent=False)
        self.register_buffer("shift", (mi - mc) / sc, persistent=False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """位置ごとの特徴を出す。

        Args:
            images: (B, 3, S, S)(ImageNet の正規化)。

        Returns:
            (B, E, h, w)(L2 正規化済み。h = w = S / 16)。
        """
        x = images * self.scale + self.shift
        v = self.vision
        h, w = x.shape[-2] // 16, x.shape[-1] // 16
        t = v.pre_layrnorm(v.embeddings(x, interpolate_pos_encoding=True))  # (B, 1 + h·w, 768)
        for layer in v.encoder.layers[:-1]:
            out = layer(t, None)
            t = out[0] if isinstance(out, tuple) else out
        last = v.encoder.layers[-1]
        attn = last.self_attn
        t = attn.out_proj(attn.v_proj(last.layer_norm1(t)))  # 最後の層は value だけ(MaskCLIP)
        f = self.proj(v.post_layernorm(t[:, 1:]))  # (B, h·w, E) 先頭(CLS)を除く
        return rearrange(F.normalize(f, dim=-1), "b (h w) e -> b e h w", h=h, w=w)


def clip_ensemble(logits: torch.Tensor, masks: torch.Tensor, dense: torch.Tensor, text: torch.Tensor,
                  in_train: torch.Tensor) -> torch.Tensor:
    """学習したモデルのクラスの確率を、CLIP のマスクの中の分類と掛け合わせる。

    Args:
        logits: 学習したモデルのロジット (B, M, K)(sigmoid で確率にする)。
        masks: 予測したマスクのロジット (B, M, mh, mw)。
        dense: CLIPDense の出力 (B, E, h, w)。
        text: クラスの文の特徴 (K, E)(L2 正規化済み)。
        in_train: 学習に含まれるクラスの印 (K,)。

    Returns:
        掛け合わせた確率のロジット (B, M, K)(後処理は sigmoid をかけるので、確率を logit に戻して返す)。
    """
    m = F.interpolate(masks.float().sigmoid(), size=dense.shape[-2:], mode="bilinear", align_corners=False)  # (B, M, h, w)
    pooled = torch.einsum("bmhw,behw->bme", m, dense.float()) / m.sum((-2, -1))[..., None].clamp(min=1e-6)  # (B, M, E)
    q = (CLIP_TEMPERATURE * F.normalize(pooled, dim=-1) @ text.float().T).softmax(-1)  # (B, M, K)
    p = logits.float().sigmoid()
    w = torch.where(in_train, ALPHA, BETA).to(p)  # (K,)
    prob = p.clamp(min=1e-8) ** (1 - w) * q.clamp(min=1e-8) ** w
    return torch.logit(prob.clamp(1e-8, 1 - 1e-6))
