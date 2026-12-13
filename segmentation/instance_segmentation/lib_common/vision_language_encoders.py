"""言葉を、固定した文の符号化器(CLIP・MobileCLIP2 の文の部分)で特徴にする(exp004xx の言葉と画像のモデルで共通)。

今あるのはオープンボキャブラリー(exp00402)のクラスの名前の特徴。クラスの名前は LVIS の名前(同義語の先頭。"_" は空白に直す)を「a photo of a {名前}」の型に入れ、CLIP の文の部分の出力
(文の終わりのトークンの特徴を射影したもの)を L2 正規化する。一度計算したらファイルに保存して使い回す(クラスの名前の一覧は
1 回だけ変換すればよいので、推論の速さには入れない)。

形の記号: K = クラスの数、E = 文の特徴の次元(CLIP ViT-B/16 は 512)
"""
from pathlib import Path

import torch
import torch.nn.functional as F

TEMPLATE = "a photo of a {}."
CLIP_NAME = "openai/clip-vit-base-patch16"


def class_prompts(categories: list[dict]) -> list[str]:
    """COCO 形式の categories から、文の符号化器に入れる文を作る。

    Args:
        categories: {"id", "name", ("synonyms")} のリスト(id の順に並べたもの)。

    Returns:
        クラスごとの文のリスト。
    """
    names = [(c.get("synonyms") or [c["name"]])[0].replace("_", " ") for c in categories]
    return [TEMPLATE.format(n) for n in names]


@torch.no_grad()
def clip_text_features(prompts: list[str], model_name: str = CLIP_NAME, device: str = "cpu",
                       batch: int = 256) -> torch.Tensor:
    """CLIP の文の部分で、文ごとの特徴を出す(L2 正規化済み)。

    Args:
        prompts: 文のリスト(K 個)。
        model_name: Hugging Face の CLIP のモデル名(手元の cache から読む)。
        device: 計算する装置。
        batch: 1 回に通す文の数。

    Returns:
        (K, E) の float32。
    """
    from transformers import CLIPModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(model_name, local_files_only=True)
    model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    out = []
    for i in range(0, len(prompts), batch):
        t = tok(prompts[i:i + batch], padding=True, return_tensors="pt").to(device)
        out.append(model.get_text_features(**t).pooler_output.float().cpu())  # (b, E) 射影した文の特徴
    return F.normalize(torch.cat(out), dim=-1)


@torch.no_grad()
def clip_token_features(prompts: list[str], model_name: str = CLIP_NAME) -> dict:
    """CLIP の文の部分の、トークンごとの最後の層の特徴(最後の LayerNorm の後。射影の前)を出す(P4 の SAM 3 型。
    SAM 3 は文を 1 つのベクトルにまとめず、トークンの並びのまま注意で参照する)。

    Args:
        prompts: 文のリスト(K 個)。
        model_name: Hugging Face の CLIP のモデル名(手元の cache から読む)。

    Returns:
        {"tokens": (K, L, C) の float32(L = いちばん長い文のトークンの数。C = 512), "pad": (K, L) の bool(True = 埋めたトークン)}。
    """
    from transformers import CLIPTokenizer, CLIPTextModel
    tok = CLIPTokenizer.from_pretrained(model_name, local_files_only=True)
    model = CLIPTextModel.from_pretrained(model_name, local_files_only=True).eval()
    t = tok(prompts, padding=True, return_tensors="pt")
    return {"tokens": model(**t).last_hidden_state.float(), "pad": ~t["attention_mask"].bool()}


def load_or_build_tokens(path: Path, categories: list[dict]) -> dict:
    """保存したトークンごとの文の特徴(clip_token_features。文はクラスの名前だけ。SAM 3 と同じく名詞句)を読む。なければ作る。

    Args:
        path: 保存先(.pt)。
        categories: クラスの一覧(id の順)。

    Returns:
        clip_token_features と同じ。
    """
    if path.exists():
        return torch.load(path, map_location="cpu")
    feats = clip_token_features(class_names(categories))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, path)
    return feats


@torch.no_grad()
def mobileclip2_text_features(names: list[str], weight: Path, batch: int = 256) -> torch.Tensor:
    """YOLOE-26 の公式の文の符号化器(MobileCLIP2-B の TorchScript。Ultralytics の MobileCLIPTS をそのまま使う)で、
    クラスの名前の特徴を出す(公式と同じく型に入れず、名前だけ。L2 正規化済み)。

    Args:
        names: クラスの名前のリスト。
        weight: mobileclip2_b.ts のパス(リポジトリの vendor/weights/)。
        batch: 1 回に通す名前の数。

    Returns:
        (K, E) の float32(E = 512)。
    """
    from ultralytics.nn.text_model import MobileCLIPTS
    model = MobileCLIPTS(torch.device("cpu"), weight=str(weight))
    tokens = model.tokenize(names)
    return torch.cat([model.encode_text(t).float() for t in tokens.split(batch)])


def class_names(categories: list[dict]) -> list[str]:
    """クラスの名前(同義語の先頭。"_" は空白)を、型に入れずに返す。

    Args:
        categories: {"id", "name", ("synonyms")} のリスト。

    Returns:
        名前のリスト。
    """
    return [(c.get("synonyms") or [c["name"]])[0].replace("_", " ") for c in categories]


def load_or_build(path: Path, categories: list[dict], encoder: str = "clip_b16") -> torch.Tensor:
    """保存した文の特徴を読む。なければ作って保存する。

    Args:
        path: 保存先(.pt)。
        categories: クラスの一覧(id の順)。
        encoder: "clip_b16"(CLIP ViT-B/16、型に入れた文)/ "mobileclip2_b"(YOLOE-26 の公式、名前だけ)。

    Returns:
        (K, E) の float32(L2 正規化済み)。
    """
    if path.exists():
        feats = torch.load(path, map_location="cpu")
        assert feats.shape[0] == len(categories), (feats.shape, len(categories))
        return feats
    if encoder == "mobileclip2_b":
        weight = Path(__file__).resolve().parents[3] / "vendor" / "weights" / "mobileclip2_b.ts"
        feats = F.normalize(mobileclip2_text_features(class_names(categories), weight), dim=-1)
    else:
        feats = clip_text_features(class_prompts(categories))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, path)
    return feats
