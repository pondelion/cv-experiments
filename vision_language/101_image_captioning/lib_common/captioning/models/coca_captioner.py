"""Small CoCa-style complete caption model with an interchangeable contrastive objective."""

from functools import partial

from .transformer_captioner import TransformerCaptioner
from .blocks.decoder.coca import CoCaDecoder


class CoCaCaptioner(TransformerCaptioner):
    """Combine a timm encoder with random text-only and multimodal caption decoders."""

    default_loss = "coca"

    def __init__(self, unimodal_layers: int = 2, caption_queries: int = 32,
                 contrastive_dim: int = 256, initial_temperature: float = 0.07,
                 **caption_config):
        """Assemble a CoCa decoder without constructing an unused baseline decoder.

        Args:
            unimodal_layers: Number of causal text-only decoder blocks.
            caption_queries: Generative image pooling token count.
            contrastive_dim: Shared image/text alignment width.
            initial_temperature: Initial learned contrastive temperature.
            caption_config: TransformerCaptioner backbone and multimodal decoder settings.
        """
        factory = partial(CoCaDecoder, unimodal_layers=unimodal_layers,
                          caption_queries=caption_queries, contrastive_dim=contrastive_dim,
                          initial_temperature=initial_temperature)
        super().__init__(decoder_factory=factory, **caption_config)
        self.configuration.update(unimodal_layers=unimodal_layers, caption_queries=caption_queries,
                                  contrastive_dim=contrastive_dim, initial_temperature=initial_temperature)

    @classmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Split the configured total decoder depth into text-only and multimodal parts.

        Args:
            options: Shared CLI options.
            vocabulary_size: Complete training tokenizer vocabulary size.

        Returns:
            Serializable complete-model constructor arguments.

        Raises:
            ValueError: Either decoder part would have no layers.
        """
        config = super().training_config(options, vocabulary_size)
        unimodal = options.unimodal_layers if options.unimodal_layers is not None else options.layers // 2
        if not 0 < unimodal < options.layers:
            raise ValueError("F requires positive unimodal and multimodal decoder layer counts")
        config["decoder"]["layers"] = options.layers - unimodal
        config.update(unimodal_layers=unimodal, caption_queries=options.caption_queries,
                      contrastive_dim=options.contrastive_dim,
                      initial_temperature=options.contrastive_temperature)
        return config

    def forward_train(self, batch: dict) -> dict:
        """Produce shared caption and alignment tensors without embedding loss logic.

        Args:
            batch: Images, full caption tokens and image identities.

        Returns:
            Named outputs consumed by the chosen common loss wrapper.
        """
        return self.decoder.training_outputs(self.backbone(batch["images"]), batch["tokens"])

    def experiment_metadata(self, options) -> dict:
        """Record CoCa-derived architecture separately from the chosen training loss.

        Args:
            options: Shared run options.

        Returns:
            Backbone provenance, complete-model settings and trainable parameter counts.
        """
        result = super().experiment_metadata(options)
        config = self.configuration
        result["condition"]["description"] = (
            f'{config["backbone_name"]}＋自作CoCa系decoder（text-only {config["unimodal_layers"]}層＋'
            f'multimodal {config["decoder"]["layers"]}層、pooling Q={config["caption_queries"]}、'
            f'画像encoder{"非凍結" if config["train_backbone"] else "凍結"}、lossはloss設定参照）'
        )
        result["coca"] = {"reference": "CoCa, arXiv:2205.01917", "visual_pooling": "cascade",
                          "text_pooling": "trailing learned CLS; caption positions cannot attend to CLS",
                          "pretrained_text_decoder": False}
        return result
