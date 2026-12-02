"""Small discrete masked diffusion decoder inspired by LaViDa generation and training."""

import torch
from torch import nn
from torch.nn import functional as F

from .image_conditioned import ImageConditionedDenoiser
from .transformer import DecoderConfig
from ..diffusion.masking import complementary_masks, unmask_schedule


class MaskedDiffusionDecoder(ImageConditionedDenoiser):
    """Predict native token IDs at masked positions using image-conditioned bidirectional text."""

    def __init__(self, config: DecoderConfig, sampling_steps: int = 16,
                 schedule_shift: float = 1 / 3, minimum_mask_rate: float = 0.01,
                 pad_token_id: int = 0, bos_token_id: int = 1, eos_token_id: int = 2):
        """Build a random token denoiser with a separate learned input-only MASK vector.

        Args:
            config: Common native vocabulary, hidden dimensions and fixed caption limit.
            sampling_steps: Number of iterative prediction/unmasking passes.
            schedule_shift: Shift parameter for the remaining-mask schedule.
            minimum_mask_rate: Training probability cutoff to bound inverse-t weights.
            pad_token_id: Learned padding/response token ID.
            bos_token_id: Known unmasked caption start token ID.
            eos_token_id: Learned caption termination token ID.

        Raises:
            ValueError: Sampling or masking parameters are invalid.
        """
        if not 0 < minimum_mask_rate < .5:
            raise ValueError("minimum_mask_rate must lie strictly between zero and one half")
        counts = unmask_schedule(config.max_length - 1, sampling_steps, schedule_shift)
        super().__init__(config, pad_token_id, bos_token_id, eos_token_id)
        self.mask_counts = counts
        self.minimum_mask_rate = minimum_mask_rate
        self.mask_token_id = config.vocabulary_size
        self.mask_embedding = nn.Parameter(torch.empty(config.dim))
        nn.init.normal_(self.mask_embedding, std=0.02)

    def denoise(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Predict all native token logits with Prefix-DLM image-key visibility.

        Args:
            tokens: Partially masked native caption IDs B,L; MASK is internal ID V.
            condition: Uncorrupted image prefix B,1,D.

        Returns:
            Logits B,L,V; MASK is never a possible output class.
        """
        masked = tokens.eq(self.mask_token_id)
        safe = tokens.masked_fill(masked, self.pad_token_id)
        text = self.embedding(safe)
        text = torch.where(masked[..., None], self.mask_embedding, text)
        return self.head(self.encode_latents(text, condition, prefix_read_only=True))

    def training_outputs(self, features: torch.Tensor, tokens: torch.Tensor) -> dict:
        """Compute complementary masked views while encoding each image only once.

        Args:
            features: Backbone patch features B,N,V.
            tokens: Native full reference captions including BOS/EOS.

        Returns:
            Two-view logits, targets, masks and view-specific corruption probabilities.

        Raises:
            ValueError: Reference caption length exceeds the fixed target width.
        """
        if tokens.ndim != 2 or not 2 <= tokens.shape[1] <= self.config.max_length:
            raise ValueError("Invalid fixed-length masked caption targets")
        targets = F.pad(tokens, (0, self.config.max_length - tokens.shape[1]), value=self.pad_token_id)
        masks, rates = complementary_masks(len(tokens), self.config.max_length,
                                           tokens.device, self.minimum_mask_rate)
        views = targets[:, None, :].expand(-1, 2, -1).masked_fill(masks, self.mask_token_id)
        condition = self.image_condition(features)
        condition = condition[:, None].expand(-1, 2, -1, -1).reshape(len(tokens) * 2, 1, -1)
        logits = self.denoise(views.flatten(0, 1), condition)
        return {"logits": logits.reshape(len(tokens), 2, self.config.max_length, -1),
                "targets": targets, "masked_positions": masks, "mask_probabilities": rates}

    @torch.no_grad()
    def generate(self, features: torch.Tensor, image_ids=None) -> torch.Tensor:
        """Start from MASK-only responses and greedily commit high-confidence predictions.

        Args:
            features: Image encoder outputs without any caption or reference length.
            image_ids: Optional query metadata; greedy generation uses no RNG.

        Returns:
            Native BOS/caption/EOS/PAD token IDs, with no remaining MASK positions.

        Raises:
            RuntimeError: Generation is requested in training mode.
            ValueError: Query identity count differs from the image batch.
        """
        if self.training:
            raise RuntimeError("Call eval() before masked diffusion generation")
        if image_ids is not None and len(image_ids) != len(features):
            raise ValueError("Provide one query identity per image")
        tokens = torch.full((len(features), self.config.max_length), self.mask_token_id,
                            device=features.device, dtype=torch.long)
        tokens[:, 0] = self.bos_token_id
        condition = self.image_condition(features)
        for current, following in zip(self.mask_counts, self.mask_counts[1:]):
            logits = self.denoise(tokens, condition).float()
            logits[:, :, self.bos_token_id] = -torch.inf
            predictions = logits.argmax(dim=-1)
            confidence = logits.softmax(dim=-1).gather(-1, predictions[..., None]).squeeze(-1)
            confidence.masked_fill_(tokens.ne(self.mask_token_id), -torch.inf)
            positions = confidence.argsort(dim=-1, descending=True, stable=True)[:, :current - following]
            tokens.scatter_(1, positions, predictions.gather(1, positions))
        return self.finish_tokens(tokens)
