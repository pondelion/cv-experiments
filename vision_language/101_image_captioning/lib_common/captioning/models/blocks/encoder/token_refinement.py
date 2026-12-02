"""RFI-inspired importance reduction, discarded-token fusion and learned insertion."""

import math

import torch
from torch import nn


class TokenRefinement(nn.Module):
    """Reduce candidate tokens while preserving prefix and earlier insertion tokens."""

    def __init__(self, dim: int, keep_ratio: float = 0.7, hidden_dim: int = 128):
        """Build a local/global importance scorer and one learned insertion token.

        Args:
            dim: ViT hidden width.
            keep_ratio: Fraction of current candidate tokens retained by importance.
            hidden_dim: Scoring MLP hidden width.

        Raises:
            ValueError: Dimensions or retention ratio are invalid.
        """
        super().__init__()
        if min(dim, hidden_dim) < 1 or not math.isfinite(keep_ratio) or not 0 < keep_ratio <= 1:
            raise ValueError("Invalid token refinement dimensions or retention ratio")
        self.keep_ratio = keep_ratio
        self.norm = nn.LayerNorm(dim)
        self.scorer = nn.Sequential(nn.Linear(dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.insertion = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.insertion, std=0.02)

    def forward(self, tokens: torch.Tensor, prefix_tokens: int = 1,
                previous_insertions: int = 0) -> torch.Tensor:
        """Keep important tokens in sequence order and fuse all discarded content.

        Args:
            tokens: Sequence ordered as prefix, candidate tokens, earlier insertion tokens.
            prefix_tokens: Number of protected CLS/register prefix tokens.
            previous_insertions: Protected insertion tokens at the sequence end.

        Returns:
            Prefix, retained candidates, optional fusion, prior insertions and one new insertion.

        Raises:
            ValueError: The sequence has no candidates or protected-token counts are invalid.
        """
        if (tokens.ndim != 3 or prefix_tokens < 0 or previous_insertions < 0
                or tokens.shape[1] <= prefix_tokens + previous_insertions):
            raise ValueError("Token refinement requires nonempty candidate tokens")
        end = tokens.shape[1] - previous_insertions
        candidates = tokens[:, prefix_tokens:end]
        local = self.norm(candidates)
        context = local.mean(dim=1, keepdim=True).expand_as(local)
        scores = self.scorer(torch.cat((local, context), dim=-1)).squeeze(-1)
        keep = max(1, math.ceil(candidates.shape[1] * self.keep_ratio))
        ranking = scores.argsort(dim=-1, descending=True, stable=True)
        selected = ranking[:, :keep].sort(dim=-1).values
        retained = candidates.gather(1, selected[..., None].expand(-1, -1, tokens.shape[-1]))
        pieces = [tokens[:, :prefix_tokens], retained]
        if keep < candidates.shape[1]:
            discarded = ranking[:, keep:]
            values = candidates.gather(1, discarded[..., None].expand(-1, -1, tokens.shape[-1]))
            weights = scores.gather(1, discarded).float().softmax(dim=-1).to(values.dtype)
            pieces.append((values * weights[..., None]).sum(dim=1, keepdim=True))
        pieces.extend((tokens[:, end:], self.insertion.expand(len(tokens), -1, -1)))
        return torch.cat(pieces, dim=1)
