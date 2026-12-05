"""CLIP-ReID(L5)のモデル: 公式(Syliz517/CLIP-ReID の model/make_model_clipreid.py・model/clip/model.py)の ViT-B/16 の形を、
Hugging Face の CLIP(openai/clip-vit-base-patch16。OpenAI の CLIP と同じ重み)の部品で組んだもの。

公式と同じにしたところ(公式のコードと同じ入力で出力を突き合わせて確かめた):
    - 画像: 位置の埋め込みを、元の 14 × 14 から入力の 16 × 8(256 × 128 の画素)へ bilinear で拡大・縮小する。12 層のうち
      11 層目の出力の CLS(img_feature_last)、12 層目の出力を LayerNorm に通した CLS(img_feature)、それを 512 次元に射影したもの
      (img_feature_proj)の 3 つを出す
    - 文: 「A photo of a X X X X person.」の X の 4 つのトークンを、物体ごとに学習する埋め込み(cls_ctx。平均 0・標準偏差 0.02 で
      初期化)に置き換えて、CLIP の文の encoder(因果的な注意)に通し、文の終わりのトークンの出力を 512 次元に射影する
    - head: img_feature と img_feature_proj それぞれに BNNeck(bias は学習しない)と分類(bias なし、標準偏差 0.001 で初期化)
    - 評価の特徴: BNNeck の前の img_feature と img_feature_proj をつないだもの(公式の TEST.NECK_FEAT: before。768 + 512 次元)
この exp で変えたところ: 公式は人のデータでは文の終わりの語を "person"、車のデータでは "vehicle" にする(データセットごとに別の
モデル)。ここは人と車を 1 つのモデルで学習するので、物体のクラスごとに "person" / "vehicle" を選ぶ(「a photo of a」の部分は共通)。
形の記号: B = batch の切り出しの数、L = トークンの数、C = 特徴の次元、K = 学習の物体の数。
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from transformers import CLIPModel, CLIPTokenizer

HF_NAME = "openai/clip-vit-base-patch16"
N_CTX = 4  # 「a photo of a」のトークンの数(公式の n_ctx)
N_CLS_CTX = 4  # 物体ごとに学習するトークンの数(公式の n_cls_ctx)


def resize_pos_embed(pos: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """位置の埋め込みの格子を (h, w) へ bilinear で拡大・縮小する(公式の resize_pos_embed)。

    Args:
        pos: (1 + g × g, C)(先頭は CLS の位置)。
        h: 新しい縦の数。
        w: 新しい横の数。

    Returns:
        (1 + h × w, C)。
    """
    tok, grid = pos[:1], pos[1:]
    g = int(round(grid.shape[0] ** 0.5))
    grid = rearrange(grid, "(gh gw) c -> 1 c gh gw", gh=g)  # (g×g, C) -> (1, C, g, g)
    grid = F.interpolate(grid, size=(h, w), mode="bilinear")
    return torch.cat([tok, rearrange(grid, "1 c h w -> (h w) c")])


def causal_mask(n: int, device, dtype) -> torch.Tensor:
    """文の encoder の因果的な注意の加算のマスク(公式の build_attention_mask: 上三角を -inf)。

    Args:
        n: トークンの数。
        device: 置き場。
        dtype: 型。

    Returns:
        (1, 1, n, n)。
    """
    return torch.full((n, n), float("-inf"), device=device, dtype=dtype).triu(1)[None, None]


class CLIPReID(nn.Module):
    """CLIP-ReID の ViT-B/16。

    Args:
        num_classes: 学習の物体の数(K)。
        class_words: 物体ごとの文の終わりの語("person" / "vehicle")の並び(長さ K)。
        size: 入力の (縦, 横)。
        stride: patch の stride(公式の STRIDE_SIZE。16 で重なりなし)。
    """

    def __init__(self, num_classes: int, class_words: list[str], size: tuple[int, int] = (256, 128), stride: int = 16):
        super().__init__()
        clip = CLIPModel.from_pretrained(HF_NAME, dtype=torch.float32, attn_implementation="eager")
        v, t = clip.vision_model, clip.text_model
        # 画像の encoder(公式の clip_model.visual)
        self.conv1 = v.embeddings.patch_embedding
        self.conv1.stride = (stride, stride)
        self.class_embedding = v.embeddings.class_embedding
        h, w = (size[0] - 16) // stride + 1, (size[1] - 16) // stride + 1
        self.positional_embedding = nn.Parameter(resize_pos_embed(v.embeddings.position_embedding.weight.detach(), h, w))
        self.ln_pre, self.blocks, self.ln_post = v.pre_layrnorm, v.encoder.layers, v.post_layernorm
        self.proj = clip.visual_projection  # (768 -> 512、bias なし。公式の proj の転置)
        # 文の encoder(公式の TextEncoder)。prompt_learner と同じく、2 段目では学習しない
        self.text_pos = nn.Parameter(t.embeddings.position_embedding.weight.detach().clone())
        self.text_blocks, self.ln_final, self.text_projection = t.encoder.layers, t.final_layer_norm, clip.text_projection
        # prompt(公式の PromptLearner)
        tok = CLIPTokenizer.from_pretrained(HF_NAME)
        words = sorted(set(class_words))
        ids = tok([f"A photo of a X X X X {wd}." for wd in words], padding="max_length", max_length=77, return_tensors="pt").input_ids
        eot = tok.eos_token_id
        self.register_buffer("eot_pos", (ids == eot).int().argmax(1)[torch.tensor([words.index(wd) for wd in class_words])])
        with torch.no_grad():
            emb = t.embeddings.token_embedding(ids)  # (語の数, 77, 512)
        assert torch.equal(emb[0, :N_CTX + 1], emb[-1, :N_CTX + 1])  # 「<始め> a photo of a」はどの語でも同じ
        word_of = torch.tensor([words.index(wd) for wd in class_words])
        self.register_buffer("token_prefix", emb[:1, :N_CTX + 1].clone())  # (1, 5, 512)
        self.register_buffer("token_suffix", emb[word_of, N_CTX + 1 + N_CLS_CTX:].clone())  # (K, 68, 512) 物体ごとの語
        self.cls_ctx = nn.Parameter(torch.empty(num_classes, N_CLS_CTX, 512).normal_(std=0.02))
        # head
        self.bottleneck, self.bottleneck_proj = nn.BatchNorm1d(768), nn.BatchNorm1d(512)
        for bn in (self.bottleneck, self.bottleneck_proj):
            bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(768, num_classes, bias=False)
        self.classifier_proj = nn.Linear(512, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        nn.init.normal_(self.classifier_proj.weight, std=0.001)

    def text_params(self) -> list[nn.Parameter]:
        """文の側のパラメータ(公式の text_encoder と prompt_learner。2 段目では学習しない)。

        Returns:
            パラメータの並び。
        """
        mods = [self.text_blocks, self.ln_final, self.text_projection]
        return [self.text_pos, self.cls_ctx] + [p for m in mods for p in m.parameters()]

    def image_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """画像の encoder(公式の VisionTransformer.forward の CLS の部分)。

        Args:
            x: 画像 (B, 3, H, W)(平均 0.5・標準偏差 0.5 で正規化したもの)。

        Returns:
            (11 層目の CLS (B, 768), LayerNorm の後の 12 層目の CLS (B, 768), 射影 (B, 512))。
        """
        x = rearrange(self.conv1(x), "b c h w -> b (h w) c")  # (B, C, h, w) -> (B, h×w, C)
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = self.ln_pre(torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype))  # (B, 1 + h×w, C)
        for blk in self.blocks[:11]:
            x = blk(x, attention_mask=None)
        x11 = x[:, 0]
        x12 = self.ln_post(self.blocks[11](x, attention_mask=None))[:, 0]
        return x11, x12, self.proj(x12)

    def text_features(self, labels: torch.Tensor) -> torch.Tensor:
        """物体ごとの prompt の文の特徴(公式の get_text)。

        Args:
            labels: 物体の番号 (B,)。

        Returns:
            (B, 512)。
        """
        b = labels.shape[0]
        x = torch.cat([self.token_prefix.expand(b, -1, -1), self.cls_ctx[labels], self.token_suffix[labels]], dim=1)  # (B, 77, 512)
        x = x + self.text_pos.to(x.dtype)
        mask = causal_mask(x.shape[1], x.device, x.dtype)
        for blk in self.text_blocks:
            x = blk(x, attention_mask=mask)
        x = self.ln_final(x)
        return self.text_projection(x[torch.arange(b, device=x.device), self.eot_pos[labels]])

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor] | torch.Tensor:
        """学習のとき: (分類の 2 つの logits, triplet にかける 3 つの特徴, 射影の特徴)。評価のとき: 評価の特徴 (B, 1280)。

        Args:
            x: 画像 (B, 3, H, W)。
        """
        last, feat, proj = self.image_features(x)
        if not self.training:
            return torch.cat([feat, proj], dim=1)
        scores = [self.classifier(self.bottleneck(feat)), self.classifier_proj(self.bottleneck_proj(proj))]
        return scores, [last, feat, proj], proj
