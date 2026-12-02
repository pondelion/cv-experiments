"""Construction of complete image captioning models, not individual decoder blocks."""

from .base import CaptionModel
from .masked_diffusion_captioner import MaskedDiffusionCaptioner
from .diffusion_captioner import DiffusionCaptioner
from .refined_captioner import RefinedCaptioner
from .coca_captioner import CoCaCaptioner
from .query_captioner import QueryCaptioner
from .visual_prompt_captioner import VisualPromptCaptioner
from .retrieval_captioner import RetrievalCaptioner
from .transformer_captioner import TransformerCaptioner
from .visual_prefix_captioner import VisualPrefixCaptioner
from .self_refining_captioner import SelfRefiningCaptioner


MODEL_BUILDERS = {"I": MaskedDiffusionCaptioner, "masked_diffusion_captioner": MaskedDiffusionCaptioner,
                  "H": DiffusionCaptioner, "diffusion_captioner": DiffusionCaptioner,
                  "G": RefinedCaptioner, "refined_captioner": RefinedCaptioner,
                  "F": CoCaCaptioner, "coca_captioner": CoCaCaptioner,
                  "A": TransformerCaptioner, "transformer_captioner": TransformerCaptioner,
                  "B": VisualPrefixCaptioner, "visual_prefix_captioner": VisualPrefixCaptioner,
                  "E": QueryCaptioner, "query_captioner": QueryCaptioner,
                  "D": VisualPromptCaptioner, "visual_prompt_captioner": VisualPromptCaptioner,
                  "D0": RetrievalCaptioner, "retrieval_captioner": RetrievalCaptioner,
                  "C": SelfRefiningCaptioner, "self_refining_captioner": SelfRefiningCaptioner}


def build_model(candidate: str, configuration: dict) -> CaptionModel:
    """Construct a complete model from its serializable architecture settings.

    Args:
        candidate: Registered model name; A remains an experiment alias.
        configuration: Complete model constructor arguments.

    Returns:
        Newly assembled image captioning model.

    Raises:
        ValueError: The model name has not been registered.
    """
    if candidate not in MODEL_BUILDERS:
        raise ValueError(f"Unregistered caption model: {candidate}")
    return MODEL_BUILDERS[candidate](**configuration)


def build_training_model(candidate: str, options, vocabulary_size: int) -> tuple[CaptionModel, dict]:
    """Delegate architecture-specific configuration to the complete model class.

    Args:
        candidate: Registered model name.
        options: Experiment options.
        vocabulary_size: Training vocabulary size.

    Returns:
        Complete model and its resolved configuration.
    """
    if candidate not in MODEL_BUILDERS:
        raise ValueError(f"Unregistered caption model: {candidate}")
    configuration = MODEL_BUILDERS[candidate].training_config(options, vocabulary_size)
    configuration.update(getattr(options, "model_options", {}))
    model = build_model(candidate, configuration)
    return model, model.configuration


def model_config_from_metadata(metadata: dict) -> dict:
    """Read current configuration or translate the previous experiment schema.

    Args:
        metadata: Saved checkpoint metadata.

    Returns:
        Constructor settings for the complete caption model.
    """
    if "model_config" in metadata:
        return metadata["model_config"]
    condition = metadata["condition"]
    return {"backbone_name": metadata["backbone"]["model"],
            "image_size": condition["image_size"], "train_backbone": condition["train_backbone"],
            "decoder": metadata["decoder"], "pretrained": True, "backbone_kwargs": {}}
