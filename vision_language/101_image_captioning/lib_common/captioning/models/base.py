"""Common interface for complete image captioning models."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn


class CaptionModel(nn.Module, ABC):
    """Own image processing, training outputs, generation and trainable parameters.

    Implementations expose configuration, transform and transform_config so the
    common dataset and checkpoint code do not need architecture-specific branches.
    Refinement models declare their initialization and draft-data requirements.
    """

    default_sampling_steps = 100
    default_loss = "cross_entropy"
    default_lm_name = "facebook/opt-125m"
    default_train_lm = True
    default_train_backbone = True
    default_tokenizer = "word"
    requires_initial_captions = False
    requires_initial_checkpoint = False

    configuration: dict
    transform: Any
    transform_config: dict

    @classmethod
    @abstractmethod
    def training_config(cls, options, vocabulary_size: int) -> dict:
        """Translate experiment options into this complete model's configuration.

        Args:
            options: Parsed experiment options.
            vocabulary_size: Training vocabulary size.

        Returns:
            Serializable model constructor arguments.
        """
        raise NotImplementedError

    @abstractmethod
    def forward_train(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """Compute named training outputs directly from an image-caption batch.

        Args:
            batch: Images, tokens and CPU metadata.

        Returns:
            Named tensors consumed by the selected loss.
        """
        raise NotImplementedError

    @abstractmethod
    def generate(self, images: Tensor) -> Tensor:
        """Generate captions from normalized images without reference captions.

        Args:
            images: Image batch B,3,H,W.

        Returns:
            Autoregressively generated token sequences.
        """
        raise NotImplementedError

    def generate_batch(self, images: Tensor, image_ids=None) -> Tensor:
        """Generate captions while accepting shared inference metadata.

        Args:
            images: Normalized image batch.
            image_ids: Optional query IDs used by retrieval-aware subclasses.

        Returns:
            Generated caption token sequences.
        """
        return self.generate(images)

    def optimizer_groups(self, learning_rate: float, backbone_lr: float) -> list[dict]:
        """Provide the model's trainable parameter groups.

        Args:
            learning_rate: Default parameter learning rate.
            backbone_lr: Optional backbone-specific learning rate.

        Returns:
            Optimizer parameter groups with warmup base learning rates.
        """
        return [{"params": self.parameters(), "lr": learning_rate, "base_lr": learning_rate}]

    def experiment_metadata(self, options) -> dict:
        """Describe the model independently of trainer implementation details.

        Args:
            options: Experiment options relevant to model provenance.

        Returns:
            Serializable architecture configuration and parameter counts.
        """
        return {"model_config": self.configuration, "condition": {},
                "parameters": {"total": sum(p.numel() for p in self.parameters()),
                               "trainable": sum(
                                   (p.numel() for p in self.parameters() if p.requires_grad),
                               )}}

    def initialize_from_checkpoint(self, checkpoint: dict) -> None:
        """Initialize weights without restoring optimizer or training progress.

        Args:
            checkpoint: Compatible model checkpoint used as a weight initialization.
        """
        self.load_weights(checkpoint)

    def checkpoint_state(self) -> dict:
        """Return model weights needed for exact reconstruction.

        Returns:
            Model state dictionary.
        """
        return self.state_dict()

    def load_weights(self, checkpoint: dict) -> None:
        """Restore this model's serialized weights.

        Args:
            checkpoint: Loaded checkpoint containing a model state dictionary.
        """
        self.load_state_dict(checkpoint["model"])
