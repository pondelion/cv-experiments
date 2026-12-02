"""BLIP-2-inspired small query connector with a standard image encoder and causal LM."""

from functools import partial

from .visual_prefix_captioner import VisualPrefixCaptioner
from .blocks.encoder.query_connector import QueryConnector


class QueryCaptioner(VisualPrefixCaptioner):
    """Replace the all-patch MLP prefix with learned visual query tokens."""

    def __init__(self, num_queries: int = 32, query_dim: int = 256,
                 query_heads: int = 8, query_layers: int = 4,
                 query_dropout: float = 0.1, **caption_config):
        """Assemble query compression without constructing an unused MLP projector.

        Args:
            num_queries: Number of visual prefix tokens passed to the LM.
            query_dim: Query transformer hidden width.
            query_heads: Self/cross-attention heads per block.
            query_layers: Query transformer depth.
            query_dropout: Connector dropout probability.
            caption_config: Complete VisualPrefixCaptioner settings for the shared
                backbone, native LM, tokenizer, update policy and caption limit.

        Raises:
            ValueError: MLP-specific options are supplied for the query connector.
        """
        if any(key in caption_config for key in (
            "projector_factory", "projector_hidden_dim", "projector_depth",
        )):
            raise ValueError("E uses query options rather than MLP projector options")
        factory = partial(QueryConnector, num_queries=num_queries, dim=query_dim,
                          heads=query_heads, layers=query_layers, dropout=query_dropout)
        super().__init__(projector_factory=factory, **caption_config)
        for key in ("projector_hidden_dim", "projector_depth"):
            self.configuration.pop(key)
        self.configuration.update(num_queries=num_queries, query_dim=query_dim,
                                  query_heads=query_heads, query_layers=query_layers,
                                  query_dropout=query_dropout)
        capacity = getattr(self.language_model.config, "max_position_embeddings", None)
        if capacity is not None and num_queries + self.configuration["max_length"] > capacity:
            raise ValueError("Query prefix and caption exceed the native LM context window")

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Use B's backbone/LM policies while selecting query-specific connector settings.

        Args:
            options: Shared experiment command arguments.
            vocabulary_size: Complete native LM tokenizer size including PAD.

        Returns:
            Serializable full-model constructor arguments.
        """
        config = super().training_config(options, vocabulary_size)
        for key in ("projector_hidden_dim", "projector_depth"):
            config.pop(key)
        config.update(num_queries=options.num_queries, query_dim=options.query_dim,
                      query_heads=options.query_heads, query_layers=options.query_layers,
                      query_dropout=options.query_dropout)
        return config

    def experiment_metadata(self, options) -> dict:
        """Describe the query prefix and distinguish this derivative from pretrained BLIP-2.

        Args:
            options: Shared experiment command arguments.

        Returns:
            Full-model settings, update policies and parameter counts.
        """
        result = super().experiment_metadata(options)
        config = self.configuration
        result["condition"]["description"] = result["condition"]["description"].replace(
            "MLP prefix", f'query prefix（Q={config["num_queries"]}）',
        )
        result["initialization"] = "random visual queries, query transformer and LM projection"
        result["query_connector"] = {
            "reference": "BLIP-2, ICML 2023, arXiv:2301.12597",
            "training": "COCO caption NTP only; no original two-stage Q-Former pretraining",
            "pretrained_qformer": False,
        }
        return result
