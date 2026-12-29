"""P7 FMPose3D: graph partitions, network and aggregation against the official code."""

from __future__ import annotations

import math
import unittest
from functools import partial

import numpy as np
import torch
from common import schema_from_links, smpl_schema, vendor
from einops import rearrange
from torch import nn

from keypoints3d.models.fmpose3d import FMPose3D, partition_adjacency

SOURCE = vendor("FMPose3D") / "fmpose3d"


def official_graph(animal: bool) -> object:
    """Official ``Graph`` for 'hm36_gt' or 'animal3d'."""
    from reference_loader import load_definitions

    folder = SOURCE / ("animals/models" if animal else "models/fmpose3d")
    names = {"Graph", "get_hop_distance", "normalize_digraph"}
    space = load_definitions(folder / "graph_frames.py", names, {"np": np})
    return space["Graph"]("animal3d" if animal else "hm36_gt", "spatial", pad=1)


@unittest.skipUnless(SOURCE.exists(), "vendor/FMPose3D missing")
class FMPose3DTests(unittest.TestCase):
    """Equivalence checks on CPU."""

    def check_layout(self, animal: bool) -> None:
        """Our schema-built partitions equal the official hard-coded ones."""
        graph = official_graph(animal)
        schema, order = schema_from_links(graph.num_node, graph.neighbour_link_all, graph.sym_link_all)
        ours = partition_adjacency(schema)
        # Renumber the official (P, K, K) matrices to the schema's order.
        reference = graph.A[:, order][:, :, order]
        np.testing.assert_allclose(ours, reference, atol=1e-12)

    def test_human_partitions(self) -> None:
        """Human3.6M layout (center picked by minimum eccentricity = spine)."""
        self.check_layout(animal=False)

    def test_animal_partitions(self) -> None:
        """Animal3D layout: same code, no human-specific constants."""
        self.check_layout(animal=True)

    def test_network_matches_official(self) -> None:
        """Velocity of our network = official Model.forward with copied weights."""
        from reference_loader import load_definitions
        from timm.layers import DropPath

        graph = official_graph(animal=False)
        schema, order = schema_from_links(graph.num_node, graph.neighbour_link_all, graph.sym_link_all)
        space = load_definitions(
            SOURCE / "models/fmpose3d/model_GAMLP.py",
            {"TimeEmbedding", "Mlp", "GCN", "Attention", "Block", "FMPose3D", "encoder", "decoder"},
            {"torch": torch, "nn": nn, "math": math, "rearrange": rearrange, "partial": partial, "DropPath": DropPath},
        )
        torch.manual_seed(0)
        adjacency = torch.tensor(graph.A[:, order][:, :, order], dtype=torch.float32)
        k = schema.num_points
        time_ref = space["TimeEmbedding"](32, 64)
        enc_ref = space["encoder"](37, 256, 512)
        body_ref = space["FMPose3D"](5, 512, 1024, 256, adjacency, length=k)
        dec_ref = space["decoder"](512, 256, 3)
        ours = FMPose3D(schema, {"input_size": (256, 256)})
        state = {"time_embed.frequencies": time_ref.B}
        for i in (0, 2):
            state[f"time_embed.proj.{i}.weight"] = time_ref.proj[i].weight
            state[f"time_embed.proj.{i}.bias"] = time_ref.proj[i].bias
        for mine, ref, module in (("encoder", "", enc_ref), ("decoder", "", dec_ref)):
            for i, name in ((0, "fc1"), (2, "fc2")):
                state[f"{mine}.{i}.weight"] = getattr(module, name).weight
                state[f"{mine}.{i}.bias"] = getattr(module, name).bias
        state["norm.weight"], state["norm.bias"] = body_ref.norm_mu.weight, body_ref.norm_mu.bias
        names = {
            "norm_points": "norm1", "norm_attention": "norm_att1", "qkv": "attn.qkv",
            "proj": "attn.proj", "norm_mlp": "norm_mlp", "mlp.0": "mlp.fc1", "mlp.3": "mlp.fc2",
        }
        for b, block in enumerate(body_ref.blocks):
            reference = dict(block.named_parameters())
            for mine, ref in names.items():
                for p in ("weight", "bias"):
                    state[f"blocks.{b}.{mine}.{p}"] = reference[f"{ref}.{p}"]
            # Official Conv1d (P*C, C, 1) == our Linear (P*C, C).
            state[f"blocks.{b}.gcn.proj.weight"] = block.gcn1.conv1d.weight[..., 0]
            state[f"blocks.{b}.gcn.proj.bias"] = block.gcn1.conv1d.bias
            state[f"blocks.{b}.gcn.adjacency"] = block.gcn1.adj
        missing = ours.load_state_dict({n: v.detach() for n, v in state.items()}, strict=True)
        self.assertFalse(missing.missing_keys)
        for module in (time_ref, enc_ref, body_ref, dec_ref, ours):
            module.eval()
        points_2d = torch.rand(3, k, 2) * 2 - 1
        y_t = torch.randn(3, k, 3)
        t = torch.rand(3)
        with torch.no_grad():
            t_emb = time_ref(t[:, None, None, None])[:, 0, None].expand(3, k, 32)  # official (B,F,1,1) input
            expected = dec_ref(body_ref(enc_ref(torch.cat((points_2d, y_t, t_emb), -1))))
            got = ours.velocity(points_2d, y_t, t)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    def test_aggregation_matches_official_with_same_root(self) -> None:
        """RPEA weights equal the official rule when both use the same root."""
        from reference_loader import load_definitions

        import keypoints3d.models.fmpose3d as module
        from keypoints3d.camera import project

        schema = smpl_schema()
        model = FMPose3D(schema, {"input_size": (256, 256), "topk": 3})
        b, h, k = 2, 5, schema.num_points
        torch.manual_seed(1)
        # Hypotheses with joint 0 at the origin (the official convention).
        hypotheses = torch.randn(b, h, k, 3) * 0.2
        hypotheses = hypotheses - hypotheses[:, :, :1]
        k_crop = torch.tensor([[1500.0, 0, 127.5], [0, 1500.0, 127.5], [0, 0, 1]]).expand(b, 3, 3)
        root = torch.tensor([0.1, -0.05, 4.0])
        # Observed 2D near the projections, so that the top-k choice matters.
        pixels = project(hypotheses.mean(1) + root, k_crop) + torch.randn(b, k, 2) * 2
        # Ours with the solved root replaced by the official's given root.
        original = module.solve_translation
        module.solve_translation = lambda *a: root.expand(b, 3)
        try:
            got = model.aggregate(hypotheses, pixels, k_crop)
        finally:
            module.solve_translation = original
        # Official: screen units n = 2 p / width - 1 for camera and 2D alike.
        space = load_definitions(SOURCE / "aggregation_methods.py", {"aggregation_RPEA_joint_level"}, {"torch": torch})
        space["project_to_2d"] = lambda x, cam: (x[..., :2] / x[..., 2:]) * cam[:, None, :2] + cam[:, None, 2:4]
        f, c = 1500.0 * 2 / 256, 127.5 * 2 / 256 - 1
        cam = torch.tensor([f, f, c, c, 0, 0, 0, 0, 0]).expand(b, 9)
        gt = torch.zeros(b, 1, k, 3)
        gt[:, 0, 0] = root
        args = type("Args", (), {"pad": 0, "topk": 3, "exp_temp": model.temperature})()
        hyp_list = [hypotheses[:, i, None] for i in range(h)]
        expected = space["aggregation_RPEA_joint_level"](args, hyp_list, cam, (pixels * 2 / 256 - 1)[:, None], gt, 3)[:, 0]
        # The official forces joint 0 to the origin (its distance is set to 0).
        torch.testing.assert_close(got[:, 1:], expected[:, 1:], atol=1e-5, rtol=1e-5)

    def test_smpl_forward_backward(self) -> None:
        """Training loss and test-time sampling run on the SMPL schema."""
        schema = smpl_schema()
        model = FMPose3D(schema, {"input_size": (256, 256), "channel": 64, "layers": 2, "mlp_hidden": 64})
        batch = {
            "coordinates": torch.rand(4, 24, 2),
            "relative": torch.randn(4, 24, 3) * 0.2,
            "intrinsics": torch.tensor([[1500.0, 0, 127.5], [0, 1500.0, 127.5], [0, 0, 1]]).expand(4, 3, 3),
        }
        model.train()
        loss = model.compute_loss(model(batch), batch)["total"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        model.eval()
        with torch.no_grad():
            out = model(batch)["relative"]
        self.assertEqual(out.shape, (4, 24, 3))
        torch.testing.assert_close(out[:, [1, 2]].mean(1), torch.zeros(4, 3), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
