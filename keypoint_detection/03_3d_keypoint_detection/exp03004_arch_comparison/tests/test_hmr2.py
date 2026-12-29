"""P4 HMR 2.0: transformer decoder and discriminator against the official code."""

from __future__ import annotations

import unittest
from inspect import isfunction
from typing import Callable, Optional

import torch
from common import vendor
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn

from keypoints3d.models.hmr2 import DecoderLayer, Discriminator

SOURCE = vendor("4D-Humans") / "hmr2" / "models"


@unittest.skipUnless(SOURCE.exists(), "vendor/4D-Humans missing")
class HMR2Tests(unittest.TestCase):
    """Copy the official weights into ours and compare outputs."""

    def test_decoder_matches_official(self) -> None:
        """Token embedding + 2 decoder layers = official TransformerDecoder."""
        from reference_loader import load_definitions

        names = {"exists", "default", "PreNorm", "FeedForward", "Attention", "CrossAttention",
                 "TransformerCrossAttn", "DropTokenDropout", "ZeroTokenDropout", "TransformerDecoder"}
        space = {"torch": torch, "nn": nn, "rearrange": rearrange, "Rearrange": Rearrange,
                 "isfunction": isfunction, "Callable": Callable, "Optional": Optional,
                 "normalization_layer": lambda norm, dim, cond: nn.LayerNorm(dim),
                 "AdaptiveLayerNorm1D": type("Unused", (), {})}
        space = load_definitions(SOURCE / "components" / "pose_transformer.py", names, space)
        torch.manual_seed(0)
        dim, context_dim, heads, dim_head, mlp = 64, 48, 4, 16, 96
        reference = space["TransformerDecoder"](1, 1, dim, 2, heads, mlp, dim_head, context_dim=context_dim).eval()
        ours = nn.ModuleList(DecoderLayer(dim, context_dim, heads, dim_head, mlp) for _ in range(2))
        state = {}
        inner = heads * dim_head
        for i, (sa, ca, ff) in enumerate(reference.transformer.layers):
            qkv = sa.fn.to_qkv.weight
            state.update({
                f"{i}.norm_self.weight": sa.norm.weight, f"{i}.norm_self.bias": sa.norm.bias,
                f"{i}.self_attn.to_q.weight": qkv[:inner], f"{i}.self_attn.to_kv.weight": qkv[inner:],
                f"{i}.self_attn.to_out.weight": sa.fn.to_out[0].weight, f"{i}.self_attn.to_out.bias": sa.fn.to_out[0].bias,
                f"{i}.norm_cross.weight": ca.norm.weight, f"{i}.norm_cross.bias": ca.norm.bias,
                f"{i}.cross_attn.to_q.weight": ca.fn.to_q.weight, f"{i}.cross_attn.to_kv.weight": ca.fn.to_kv.weight,
                f"{i}.cross_attn.to_out.weight": ca.fn.to_out[0].weight, f"{i}.cross_attn.to_out.bias": ca.fn.to_out[0].bias,
                f"{i}.norm_ff.weight": ff.norm.weight, f"{i}.norm_ff.bias": ff.norm.bias,
                f"{i}.ff.0.weight": ff.fn.net[0].weight, f"{i}.ff.0.bias": ff.fn.net[0].bias,
                f"{i}.ff.2.weight": ff.fn.net[3].weight, f"{i}.ff.2.bias": ff.fn.net[3].bias,
            })
        ours.load_state_dict({k: v.detach() for k, v in state.items()}, strict=True)
        context = torch.randn(3, 10, context_dim)
        with torch.no_grad():
            expected = reference(torch.zeros(3, 1, 1), context=context)
            token = reference.to_token_embedding(torch.zeros(3, 1, 1)) + reference.pos_embedding
            for layer in ours:
                token = layer(token, context)
        torch.testing.assert_close(token, expected, atol=1e-5, rtol=1e-5)

    def test_discriminator_matches_official(self) -> None:
        """Scores of our discriminator = official Discriminator with copied weights."""
        from reference_loader import load_definitions

        space = load_definitions(SOURCE / "discriminator.py", {"Discriminator"}, {"torch": torch, "nn": nn})
        torch.manual_seed(0)
        reference = space["Discriminator"]().eval()
        ours = Discriminator().eval()
        state = {
            "joint_net.0.weight": reference.D_conv1.weight, "joint_net.0.bias": reference.D_conv1.bias,
            "joint_net.2.weight": reference.D_conv2.weight, "joint_net.2.bias": reference.D_conv2.bias,
            "betas_net.0.weight": reference.betas_fc1.weight, "betas_net.0.bias": reference.betas_fc1.bias,
            "betas_net.2.weight": reference.betas_fc2.weight, "betas_net.2.bias": reference.betas_fc2.bias,
            "betas_net.4.weight": reference.betas_out.weight, "betas_net.4.bias": reference.betas_out.bias,
            "all_net.0.weight": reference.D_alljoints_fc1.weight, "all_net.0.bias": reference.D_alljoints_fc1.bias,
            "all_net.2.weight": reference.D_alljoints_fc2.weight, "all_net.2.bias": reference.D_alljoints_fc2.bias,
            "all_net.4.weight": reference.D_alljoints_out.weight, "all_net.4.bias": reference.D_alljoints_out.bias,
        }
        for i, head in enumerate(reference.pose_out):
            state[f"joint_out.{i}.weight"], state[f"joint_out.{i}.bias"] = head.weight, head.bias
        ours.load_state_dict({k: v.detach() for k, v in state.items()}, strict=True)
        poses, betas = torch.randn(4, 23, 3, 3), torch.randn(4, 10)
        with torch.no_grad():
            torch.testing.assert_close(ours(poses, betas), reference(poses, betas), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
