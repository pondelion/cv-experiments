"""Per-patch projection from visual features to language-model embeddings."""

from torch import nn


class MLPProjector(nn.Sequential):
    """Apply a configurable GELU MLP to every image patch."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int | None = None,
                 depth: int = 4):
        """Build a visual-to-language projector.

        Args:
            input_dim: Image backbone feature width.
            output_dim: Language-model input embedding width.
            hidden_dim: Intermediate width, defaulting to output_dim.
            depth: Number of affine layers; four follows the captioner reference.

        Raises:
            ValueError: A projection dimension is not positive.
        """
        hidden_dim = output_dim if hidden_dim is None else hidden_dim
        if min(input_dim, output_dim, hidden_dim, depth) < 1:
            raise ValueError("Projector dimensions must be positive")
        dimensions = [input_dim] + [hidden_dim] * (depth - 1) + [output_dim]
        layers = []
        for index in range(depth):
            layers.append(nn.Linear(dimensions[index], dimensions[index + 1]))
            if index + 1 < depth:
                layers.append(nn.GELU())
        super().__init__(*layers)
