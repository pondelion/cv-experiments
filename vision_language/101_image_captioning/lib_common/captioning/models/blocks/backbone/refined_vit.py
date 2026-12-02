"""Native timm ViT execution with staged RFI-inspired sequence refinement."""

import torch
from torch import nn
from timm.models.vision_transformer import VisionTransformer, Block

from .timm_backbone import TimmBackbone
from ..encoder.token_refinement import TokenRefinement


class RefinedViTBackbone(TimmBackbone):
    """Apply refinement inside a ViT so later visual blocks process shorter sequences."""

    def __init__(self, model_name: str, image_size: int = 384,
                 train_backbone: bool = True, pretrained: bool = True,
                 model_kwargs: dict | None = None, stages: list[int] | None = None,
                 keep_ratio: float = 0.7, scorer_dim: int = 128, enabled: bool = True):
        """Create a standard ViT and independent reduction/fusion/insertion stages.

        Args:
            model_name: Native timm ViT model identifier.
            image_size: Input image size handled by timm's positional interpolation.
            train_backbone: Update original ViT weights, independently of new RFI modules.
            pretrained: Load standard pretrained image weights through timm's default cache.
            model_kwargs: Additional timm model options.
            stages: Zero-based block indices after which refinement runs; default [2,5,8].
            keep_ratio: Per-stage retained candidate fraction, excluding fusion/insertion tokens.
            scorer_dim: Importance MLP hidden width.
            enabled: Disable all refinement for equivalence checks against the original ViT.

        Raises:
            ValueError: The model type or stage indices cannot support masked refinement.
        """
        super().__init__(model_name, image_size, train_backbone, pretrained, model_kwargs)
        stages = [2, 5, 8] if stages is None else list(stages)
        if (not isinstance(self.encoder, VisionTransformer)
                or not all(isinstance(block, Block) for block in self.encoder.blocks)
                or not stages or stages != sorted(set(stages))
                or min(stages) < 0 or max(stages) >= len(self.encoder.blocks) - 1):
            raise ValueError("RFI requires a native timm ViT and stages before the final block")
        self.stages, self.enabled = stages, enabled
        self.refinements = nn.ModuleDict({str(stage): TokenRefinement(self.feature_dim, keep_ratio, scorer_dim)
                                         for stage in stages})
        self.refinements.requires_grad_(enabled)
        self.train(self.training)

    def train(self, mode: bool = True):
        """Train new refinement modules even when the original image encoder is frozen.

        Args:
            mode: Requested training mode.

        Returns:
            This backbone with its original encoder's freeze policy applied.
        """
        nn.Module.train(self, mode)
        self.encoder.train(mode and not self.is_frozen)
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Run native ViT blocks with a stage-local insertion visibility mask.

        Args:
            images: Normalized image batch B,3,H,W.

        Returns:
            Refined candidate/fusion/insertion tokens without the original prefix tokens.
        """
        if not self.enabled:
            return super().forward(images)
        encoder = self.encoder
        tokens = encoder.norm_pre(encoder.patch_drop(encoder._pos_embed(encoder.patch_embed(images))))
        mask, insertions = None, 0
        for index, block in enumerate(encoder.blocks):
            # Frozen blocks must retain autograd after trainable tokens have been introduced.
            tokens = block(tokens, attn_mask=mask)
            if str(index) in self.refinements:
                tokens = self.refinements[str(index)](tokens, self.prefix_tokens, insertions)
                insertions += 1
                mask = tokens.new_zeros(tokens.shape[1], tokens.shape[1])
                # New insertion reads this stage; all other tokens can use it only next stage.
                mask[:-1, -1] = -torch.inf
        return encoder.norm(tokens)[:, self.prefix_tokens:]
