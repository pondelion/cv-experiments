"""Standard CLIP visual tokens and projected image embeddings from one pass."""

import torch
from torch import nn
from timm.data import create_transform
from transformers import AutoImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection


class CLIPBackbone(nn.Module):
    """Share one frozen CLIP vision encoder between captioning and retrieval."""

    def __init__(self, name: str = "openai/clip-vit-base-patch32", image_size: int = 384,
                 pretrained: bool = True, config: dict | None = None):
        """Construct the standard model using its default model cache.

        Args:
            name: CLIP checkpoint identifier.
            image_size: Downstream resolution; CLIP position embeddings are interpolated.
            pretrained: Load pretrained weights or a tiny explicit random configuration.
            config: Explicit CLIPVisionConfig for random controls and CPU tests.

        Raises:
            ValueError: Random construction has no explicit configuration.
        """
        super().__init__()
        if pretrained:
            self.encoder = CLIPVisionModelWithProjection.from_pretrained(name)
            processor = AutoImageProcessor.from_pretrained(name)
            mean, std = processor.image_mean, processor.image_std
        else:
            if config is None:
                raise ValueError("Random CLIP requires clip_config")
            self.encoder = CLIPVisionModelWithProjection(CLIPVisionConfig(**config))
            mean = (0.48145466, 0.4578275, 0.40821073)
            std = (0.26862954, 0.26130258, 0.27577711)
        self.encoder.requires_grad_(False)
        self.feature_dim = self.encoder.config.hidden_size
        self.retrieval_dim = self.encoder.config.projection_dim
        self.transform_config = {"input_size": (3, image_size, image_size),
                                 "mean": tuple(mean), "std": tuple(std),
                                 "interpolation": "bicubic", "crop_pct": 1.0}
        self.transform = create_transform(**self.transform_config, is_training=False)
        self.train(False)

    def train(self, mode: bool = True):
        """Keep CLIP deterministic because the retrieval space is fixed.

        Args:
            mode: Requested training mode, ignored for the frozen encoder.

        Returns:
            This frozen backbone.
        """
        super().train(False)
        return self

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return captioning features and CLIP-space query embeddings together.

        Args:
            images: CLIP-normalized pixel values B,3,H,W.

        Returns:
            CLS/patch tokens B,N,C and projected retrieval vectors B,D.
        """
        output = self.encoder(pixel_values=images, interpolate_pos_encoding=True, return_dict=True)
        return output.last_hidden_state, output.image_embeds

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return visual tokens for standard captioning use.

        Args:
            images: Normalized image batch.

        Returns:
            CLS and patch tokens.
        """
        return self.encode_images(images)[0]


class CLIPTextEncoder(nn.Module):
    """Encode joined retrieved captions through the matching frozen CLIP text tower."""

    def __init__(self, name: str, pretrained: bool = True, config: dict | None = None,
                 tokenizer=None):
        """Construct a standard text tower and tokenizer through their default caches.

        Args:
            name: Same CLIP checkpoint identifier as the image/query encoder.
            pretrained: Whether to restore pretrained text weights.
            config: Explicit CLIPTextConfig for random CPU controls.
            tokenizer: Optional local tokenizer for download-free tests.

        Raises:
            ValueError: Random construction omits a text configuration.
        """
        from transformers import AutoTokenizer, CLIPTextConfig, CLIPTextModelWithProjection

        super().__init__()
        if pretrained:
            self.encoder = CLIPTextModelWithProjection.from_pretrained(name)
        else:
            if config is None:
                raise ValueError("Random CLIP text requires clip_text_config")
            self.encoder = CLIPTextModelWithProjection(CLIPTextConfig(**config))
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(name)
        self.feature_dim = self.encoder.config.projection_dim
        self.encoder.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """Keep frozen text features deterministic in both training and evaluation.

        Args:
            mode: Requested mode; ignored for this frozen tower.

        Returns:
            This frozen text encoder.
        """
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, captions: list[str]) -> torch.Tensor:
        """Embed joined raw retrieval text, with CLIP's native context limit.

        Args:
            captions: One concatenated retrieval string per query image.

        Returns:
            Projected, unnormalized CLIP text embeddings B,D.
        """
        inputs = self.tokenizer(captions, padding=True, truncation=True,
                                max_length=self.encoder.config.max_position_embeddings,
                                return_tensors="pt")
        device = next(self.encoder.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()
                  if key in ("input_ids", "attention_mask")}
        return self.encoder(**inputs).text_embeds
