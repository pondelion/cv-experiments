"""Learned visual queries with bidirectional self-attention and image cross-attention."""

import torch
from torch import nn


class QueryConnector(nn.Module):
    """Compress a variable number of image patches into a fixed LM prefix."""

    def __init__(self, input_dim: int, output_dim: int, num_queries: int = 32,
                 dim: int = 256, heads: int = 8, layers: int = 4, dropout: float = 0.1):
        """Build a random-initialized query transformer and an LM output projection.

        Args:
            input_dim: Image encoder feature width.
            output_dim: Native LM embedding width.
            num_queries: Fixed number of visual prefix tokens passed to the LM.
            dim: Query transformer hidden width.
            heads: Self/cross-attention head count.
            layers: Number of query transformer blocks.
            dropout: Attention and feed-forward dropout probability.

        Raises:
            ValueError: Dimensions, depth or dropout are invalid.
        """
        super().__init__()
        if (min(input_dim, output_dim, num_queries, dim, heads, layers) < 1
                or dim % heads or not 0 <= dropout < 1):
            raise ValueError("Invalid query connector dimensions or dropout")
        self.input_dim = input_dim
        self.queries = nn.Parameter(torch.empty(num_queries, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.visual = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, dim))
        block = nn.TransformerDecoderLayer(dim, heads, dim * 4, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerDecoder(block, layers, norm=nn.LayerNorm(dim))
        # Native TransformerDecoder clones its prototype; initialize blocks independently.
        for layer in self.transformer.layers:
            for parameter in layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.output = nn.Linear(dim, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Attend to image patches without receiving caption or reference text.

        Args:
            features: Image features B,N,C in their encoder-provided spatial order.

        Returns:
            Fixed-length visual prefix B,Q,D in native LM embedding space.

        Raises:
            ValueError: Input features are empty or have an incompatible width.
        """
        if (features.ndim != 3 or features.shape[1] == 0
                or features.shape[-1] != self.input_dim):
            raise ValueError("Query connector requires nonempty image tokens B,N,C")
        queries = self.queries.unsqueeze(0).expand(features.shape[0], -1, -1)
        # No causal mask: queries exchange information and all attend to every image patch.
        encoded = self.transformer(tgt=queries, memory=self.visual(features))
        return self.output(encoded)
