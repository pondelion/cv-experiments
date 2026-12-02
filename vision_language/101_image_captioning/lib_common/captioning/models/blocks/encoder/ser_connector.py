"""Caption-conditioned fusion of channel-concatenated multi-level image tokens."""

import torch
from torch import nn

from .mlp_projector import MLPProjector


class SeRConnector(nn.Module):
    """Refine visual tokens with bidirectional self-attention over image and draft."""

    def __init__(self, visual_dim: int, text_dim: int, num_levels: int,
                 dim: int = 768, heads: int = 8, layers: int = 2,
                 max_visual_tokens: int = 1024, max_text_tokens: int = 77,
                 dropout: float = 0.1):
        """Build a configurable connector based on the MM-SeR design.

        Args:
            visual_dim: Feature width of each selected image layer.
            text_dim: LM token embedding width and connector output width.
            num_levels: Number of image layers concatenated per spatial position.
            dim: Connector hidden width, independently configurable from the paper.
            heads: Self-attention heads.
            layers: Number of transformer blocks.
            max_visual_tokens: Positional embedding capacity for image patches.
            max_text_tokens: Positional embedding capacity for draft captions.
            dropout: Transformer dropout probability.

        Raises:
            ValueError: Connector dimensions or dropout are invalid.
        """
        super().__init__()
        if (min(visual_dim, text_dim, num_levels, dim, heads, layers,
                max_visual_tokens, max_text_tokens) < 1 or dim % heads
                or not 0 <= dropout < 1):
            raise ValueError("Invalid SeR-Connector configuration")
        self.num_levels = num_levels
        self.visual = MLPProjector(visual_dim * num_levels, dim, depth=2)
        self.text = MLPProjector(text_dim, dim, depth=2)
        self.visual_position = nn.Embedding(max_visual_tokens, dim)
        self.text_position = nn.Embedding(max_text_tokens, dim)
        nn.init.normal_(self.visual_position.weight, std=0.02)
        nn.init.normal_(self.text_position.weight, std=0.02)
        block = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(dim),
                                                  enable_nested_tensor=False)
        # TransformerEncoder clones its prototype; independently initialize each block.
        for layer in self.transformer.layers:
            for parameter in layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.output = nn.Linear(dim, text_dim)

    def forward(self, features: list[torch.Tensor], draft: torch.Tensor,
                draft_mask: torch.Tensor) -> torch.Tensor:
        """Fuse multi-level image tokens with a masked draft-caption sequence.

        Args:
            features: Aligned patch tensors, each B,N,C, one per selected layer.
            draft: Initial-caption token embeddings B,T,D from the shared LM.
            draft_mask: Boolean B,T mask that is true for real draft tokens.

        Returns:
            Refined image tokens B,N,D; draft outputs are not passed as visual tokens.

        Raises:
            ValueError: Input shapes exceed the configured capacities or do not align.
        """
        if len(features) != self.num_levels or any(x.shape != features[0].shape for x in features):
            raise ValueError("Multi-level features must have matching patch positions")
        visual = self.visual(torch.cat(features, dim=-1))
        batch, patches = visual.shape[:2]
        if (draft.ndim != 3 or draft.shape[0] != batch or draft.shape[1] == 0
                or draft_mask.shape != draft.shape[:2]
                or patches > self.visual_position.num_embeddings
                or draft.shape[1] > self.text_position.num_embeddings):
            raise ValueError("Image/draft shapes exceed SeR-Connector capacities")
        visual = visual + self.visual_position(torch.arange(patches, device=visual.device))
        text = self.text(draft) + self.text_position(torch.arange(draft.shape[1], device=draft.device))
        padding = torch.cat((torch.zeros(batch, patches, device=visual.device, dtype=torch.bool),
                             ~draft_mask.bool()), dim=1)
        fused = self.transformer(torch.cat((visual, text), dim=1), src_key_padding_mask=padding)
        return self.output(fused[:, :patches])
