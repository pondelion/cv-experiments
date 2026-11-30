"""Project visual backbone tokens into a caption decoder's hidden dimension."""

from torch import nn


class VisualProjection(nn.Sequential):
    """LayerNorm, linear projection and LayerNorm for spatial image tokens."""

    def __init__(self, input_dim: int, output_dim: int):
        """Create the visual-to-language projection.

        Args:
            input_dim: Backbone feature dimension.
            output_dim: Caption decoder hidden dimension.
        """
        super().__init__(nn.LayerNorm(input_dim), nn.Linear(input_dim, output_dim),
                         nn.LayerNorm(output_dim))
