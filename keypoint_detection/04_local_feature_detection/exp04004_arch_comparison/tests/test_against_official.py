"""Own implementations against the official code (CPU).

Each test loads the official weights (or copies random weights) into both
the official module (vendor/) and ours, runs both on the same input and
compares outputs. Run from the repository root:
    .venv/bin/python keypoint_detection/04_local_feature_detection/exp04004_arch_comparison/tests/test_against_official.py
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
REPOSITORY = TASK.parents[1]
VENDOR = REPOSITORY / "vendor"
sys.path.insert(0, str(TASK / "lib_common"))

from local_features.benchmarks import HPatches  # noqa: E402

torch.set_grad_enabled(False)


def hpatches_image(index: int = 0) -> torch.Tensor:
    """(1, 3, H, W) first image of an HPatches pair (short side 480)."""
    return HPatches(REPOSITORY / "datasets" / "hpatches" / "hpatches-sequences-release")[index].image0[None]


def load_module(name: str, path: Path, extra_path: Path | None = None):
    """Import a vendor file as a module."""
    if extra_path is not None and str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def stub_modules(attributes: dict):
    """Temporarily register empty modules (name -> attributes) so that vendor files import
    without their unused heavy dependencies. Only these names are restored afterwards
    (``mock.patch.dict`` would also drop torch submodules imported meanwhile)."""
    previous = {name: sys.modules.get(name) for name in attributes}
    for name, values in attributes.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        sys.modules[name] = module
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@contextlib.contextmanager
def preserve_timm_registry():
    """Restore timm's model registry afterwards: vendor code that registers its own models under
    timm names (official RDD registers "convnext_base") would otherwise replace timm's in later tests."""
    from timm.models import _registry
    saved = {name: copy.copy(value) for name, value in vars(_registry).items() if isinstance(value, (dict, set))}
    try:
        yield
    finally:
        for name, value in saved.items():
            current = getattr(_registry, name)
            current.clear()
            current.update(value)


SILK_STUBS = {
    "hydra": {}, "hydra.utils": {},                              # config tooling only
    "silk.models.superpoint_utils": {"get_dense_positions": None},  # official extraction helpers only
    "silk.utils.jax": {"delayed_vjp": lambda function: function},   # block-wise loss reduction only
}


class ALIKEDTest(unittest.TestCase):
    """P2: network, DKD and SDDH with the official ALIKED-N16 weights."""

    def test_extract_matches_official(self) -> None:
        from local_features.models.aliked import ALIKEDModel

        sys.modules["custom_ops"] = None  # not compiled: the official code falls back to get_patches_lg
        official_module = load_module("aliked_official", VENDOR / "ALIKED" / "nets" / "aliked.py", VENDOR / "ALIKED")
        official = official_module.ALIKED("aliked-n16", device="cpu", top_k=1024, scores_th=0.0, n_limit=5000).eval()
        ours = ALIKEDModel("aliked-n16", backbone="official").eval()
        missing = ours.network.load_state_dict(official.state_dict(), strict=False)
        self.assertEqual(missing.missing_keys, [])
        image = hpatches_image()
        torch.cuda.synchronize = lambda: None  # the official forward times itself with CUDA calls
        ref = official(image)  # same float image (``run`` would quantise to uint8)
        h, w = image.shape[-2:]
        ref_pixels = (ref["keypoints"][0] + 1) / 2 * torch.tensor([w - 1, h - 1])
        out = ours.extract(image, 1024)
        torch.testing.assert_close(out["keypoints"], ref_pixels, atol=1e-3, rtol=0)
        torch.testing.assert_close(out["descriptors"], ref["descriptors"][0], atol=1e-4, rtol=0)
        torch.testing.assert_close(out["keypoint_scores"], ref["scores"][0], atol=1e-5, rtol=0)


class XFeatTest(unittest.TestCase):
    """P3: network + ``detectAndCompute`` with the official weights, and the training losses."""

    ROOT = VENDOR / "accelerated_features"

    def test_extract_matches_official(self) -> None:
        from local_features.models.xfeat import XFeatModel

        official_module = load_module("xfeat_official", self.ROOT / "modules" / "xfeat.py", self.ROOT)
        official = official_module.XFeat(str(self.ROOT / "weights" / "xfeat.pt"), top_k=1024, detection_threshold=0.0)
        ours = XFeatModel(backbone="official", teacher_backbone="official").eval()
        ours.network.load_state_dict(official.net.state_dict())
        image = hpatches_image()[:, :, :, :-5]  # width not a multiple of 32: checks the resize and rescale
        ref = official.detectAndCompute(image.clone(), top_k=1024, detection_threshold=0.0)[0]
        out = ours.extract(image, 1024)
        torch.testing.assert_close(out["keypoints"], ref["keypoints"], atol=1e-4, rtol=0)
        torch.testing.assert_close(out["descriptors"], ref["descriptors"], atol=1e-5, rtol=0)
        torch.testing.assert_close(out["keypoint_scores"], ref["scores"], atol=1e-6, rtol=0)

    def test_losses_match_official(self) -> None:
        from local_features.models import xfeat

        torch.manual_seed(0)
        teacher = (torch.rand(300, 2) * torch.tensor([640.0, 480.0])).numpy()
        # The loss file imports the MegaDepth warper, training utils and an ALIKE teacher;
        # the teacher is replaced by fixed keypoints, the rest is not used by the tested losses.
        with stub_modules({"modules": {}, "modules.dataset": {}, "modules.dataset.megadepth": {"megadepth_warper": None},
                           "modules.training": {"utils": None}, "third_party": {},
                           "third_party.alike_wrapper": {"extract_alike_kpts": lambda image: teacher}}):
            losses = load_module("xfeat_losses", self.ROOT / "modules" / "training" / "losses.py")
        n = 200
        desc0 = torch.randn(n, 64)  # unnormalised, as in training; partners similar so that some confidences > 0.1
        desc1 = desc0 + 0.5 * torch.randn(n, 64)
        ref_loss, ref_conf = losses.dual_softmax_loss(desc0, desc1)
        loss, conf = xfeat.dual_softmax_loss(desc0, desc1)
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(conf, ref_conf)

        fine_logits, points0 = torch.randn(n, 64), torch.rand(n, 2) * 50
        ref_fine, ref_acc = losses.coordinate_classification_loss(fine_logits, points0, None, conf)
        fine, acc = xfeat.fine_position_loss(fine_logits, points0, conf)
        torch.testing.assert_close(fine, ref_fine)
        torch.testing.assert_close(acc, ref_acc)

        logits = torch.randn(65, 60, 80)
        torch.manual_seed(1)
        ref_kp, ref_kp_acc = losses.alike_distill_loss(logits, torch.zeros(1, 480, 640))
        torch.manual_seed(1)
        kp, kp_acc = xfeat.distillation_loss(logits, xfeat.cell_labels(torch.from_numpy(teacher), 60, 80))
        torch.testing.assert_close(kp, ref_kp)
        torch.testing.assert_close(kp_acc, ref_kp_acc)

    def test_coarse_correspondences_identity(self) -> None:
        """Identity homography: every inner cell matches itself."""
        from local_features.models.xfeat import XFeatModel

        points0, points1 = XFeatModel(backbone="official", teacher_backbone="official").coarse_correspondences(torch.eye(3), (640, 480))
        torch.testing.assert_close(points0, points1)
        self.assertEqual(len(points0), (80 - 4) * (60 - 4))


class SuperPointTest(unittest.TestCase):
    """P1: network + extraction against the official PyTorch port (rpautrat) with its released weights.

    The training losses are TensorFlow 1 code in the official repository and cannot run here."""

    def test_extract_matches_official(self) -> None:
        from local_features.models.superpoint import SuperPointModel

        official_module = load_module("superpoint_official", VENDOR / "SuperPoint" / "superpoint_pytorch.py")
        official = official_module.SuperPoint(detection_threshold=0.0, max_num_keypoints=1024, nms_radius=4,
                                              remove_borders=4).eval()
        state = torch.load(VENDOR / "SuperPoint" / "weights" / "superpoint_v6_from_tf.pth", map_location="cpu",
                           weights_only=True)
        official.load_state_dict(state)
        ours = SuperPointModel(backbone="official").eval()
        ours.network.load_state_dict(state)
        image = hpatches_image()
        ref = official({"image": image})
        out = ours.extract(image, 1024)
        torch.testing.assert_close(out["keypoints"], ref["keypoints"][0])
        torch.testing.assert_close(out["keypoint_scores"], ref["keypoint_scores"][0])
        torch.testing.assert_close(out["descriptors"], ref["descriptors"][0], atol=1e-5, rtol=0)

    def test_homography_maps_patch(self) -> None:
        """Without distortions the sampled homography maps the centred patch onto itself."""
        from local_features.models.superpoint import sample_homography

        rng = np.random.RandomState(0)
        h = sample_homography((320, 240), rng, perspective=False, scaling=False, rotation=False, translation=False,
                              patch_ratio=0.5)
        np.testing.assert_allclose(h, np.eye(3), atol=1e-6)
        h = sample_homography((320, 240), rng, allow_artifacts=True, patch_ratio=0.85, max_angle=np.pi)
        self.assertEqual(h.shape, (3, 3))


class RDDTest(unittest.TestCase):
    """P5: descriptor (ResNet-50 + deformable encoder), detector and ``RDD.extract`` with copied random weights.

    The official ``extract`` reads keypoint scores with pixel coordinates as if they were
    normalised (most scores become 0); ours reads the score map at the keypoint, so only
    keypoints and descriptors are compared there."""

    def test_extract_matches_official(self) -> None:
        from local_features.models.rdd import RDDModel

        if str(VENDOR / "rdd") not in sys.path:
            sys.path.insert(0, str(VENDOR / "rdd"))
        with stub_modules({"yacs": {}, "yacs.config": {"CfgNode": types.SimpleNamespace}}), \
                preserve_timm_registry():  # yacs: config tooling only
            from src.models.descriptor import build_descriptor
            from src.models.detector import build_detector
            from src.RDD import RDD
        torch.manual_seed(0)
        config = dict(backbone="resnet50", use_22k=False, d_model=256, num_encoder_layers=4, nheads=8, dropout=0.1,
                      activation="gelu", dim_feedforward=1024, num_feature_levels=5, enc_n_points=8,
                      use_deformable_transformer=True, pretrain_backbone=False)
        official = RDD(build_detector({"type": "legacy", "block_dims": [8, 16, 32, 64]}), build_descriptor(config),
                       detection_threshold=0.0, top_k=1024)
        for module in official.modules():  # non-trivial BatchNorm statistics
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
        official.eval()
        ours = RDDModel(pretrained_backbone=False, backbone="official").eval()
        ours.descriptor.load_state_dict(official.descriptor.state_dict())
        ours.detector.load_state_dict(official.detector.state_dict())
        image = hpatches_image()[:, :, :250, :330]  # not multiples of 32: checks the resize and rescale
        resized = torch.nn.functional.interpolate(image, (224, 320), mode="bilinear", align_corners=False)
        ref_desc, ref_match = official.descriptor(resized)
        desc, match = ours.descriptor(resized)
        torch.testing.assert_close(desc, ref_desc, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(match, ref_match, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ours.detector(resized), official.detector(
            sys.modules["src.utils.misc"].nested_tensor_from_tensor_list(list(resized))), atol=1e-5, rtol=1e-4)
        ref = official.extract(image)[0]
        out = ours.extract(image, 1024)
        torch.testing.assert_close(out["keypoints"], ref["keypoints"], atol=1e-3, rtol=0)
        torch.testing.assert_close(out["descriptors"], ref["descriptors"], atol=1e-4, rtol=0)

    def test_chunked_attention_gradients(self) -> None:
        """Query chunks with recomputation give the same gradients as one chunk."""
        from local_features.models.rdd import RDDDescriptor

        torch.manual_seed(0)
        model = RDDDescriptor(pretrained=False).eval()
        image = torch.rand(1, 3, 128, 160)
        grads = []
        with torch.enable_grad():
            for chunk in (10 ** 9, 50):
                for layer in model.transformer.encoder.layers:
                    layer.self_attn.chunk = chunk
                model.zero_grad()
                descriptors, matchability = model(image)
                (descriptors.square().mean() + matchability.mean()).backward()
                grads.append(model.transformer.encoder.layers[0].self_attn.sampling_offsets.weight.grad.clone())
        torch.testing.assert_close(grads[1], grads[0], atol=1e-7, rtol=1e-5)

    def test_losses_match_official(self) -> None:
        """Focal dual-softmax, matchability focal BCE and the dual-softmax repeatability."""
        from local_features.models import rdd

        if str(VENDOR / "rdd") not in sys.path:
            sys.path.insert(0, str(VENDOR / "rdd"))
        descriptor_loss = load_module("rdd_descriptor_loss", VENDOR / "rdd" / "training" / "losses" / "descriptor_loss.py")
        with stub_modules({"src.dataset.utils": {"warp": None}}):  # depth warping (MegaDepth) only
            detector_loss = load_module("rdd_detector_loss", VENDOR / "rdd" / "training" / "losses" / "detector_loss.py")
        torch.manual_seed(0)
        m0 = torch.randn(300, 256)
        m1 = m0 + 0.8 * torch.randn(300, 256)
        torch.testing.assert_close(rdd.focal_dual_softmax_loss(m0, m1),
                                   descriptor_loss.dual_softmax_loss(m0, m1, temp=20, normalize=True))
        heatmap = torch.rand(1, 60, 80) * 0.98 + 0.01
        cells = torch.rand(400, 2) * torch.tensor([80.0, 60.0])
        torch.testing.assert_close(rdd.focal_heatmap_loss(heatmap, cells),
                                   descriptor_loss.heatmap_loss(heatmap, cells)[0])
        dense = torch.nn.functional.normalize(torch.randn(64, 30, 40), dim=0)
        pixels = torch.rand(50, 2) * torch.tensor([39.0, 29.0])
        queries = torch.nn.functional.normalize(
            torch.nn.functional.grid_sample(dense[None], (2 * pixels / torch.tensor([39.0, 29.0]) - 1).view(1, 1, -1, 2),
                                            align_corners=True)[0, :, 0].t() + 0.1 * torch.randn(50, 64), dim=-1)
        torch.testing.assert_close(rdd.dual_softmax_repeatability(queries, dense, pixels, chunk=500),
                                   detector_loss.compute_repeatability(queries, dense, pixels, pmf_temperature=0.1,
                                                                       chunk_size=500), atol=1e-6, rtol=1e-4)


class SiLKTest(unittest.TestCase):
    """P4: the training loss against the official JAX ``total_loss`` (InfoNCE + keypoint BCE)."""

    def test_pair_loss_matches_official(self) -> None:
        import jax.numpy as jnp

        from local_features.models.silk import SiLKModel

        with stub_modules(SILK_STUBS):
            official = load_module("silk_loss", VENDOR / "silk" / "silk" / "losses" / "info_nce" / "loss.py",
                                   VENDOR / "silk")
        torch.manual_seed(0)
        p, d = 600, 32
        model = SiLKModel(backbone="official")
        d0 = torch.nn.functional.normalize(torch.randn(p, d), dim=-1) * 2 ** 0.5
        d1 = torch.nn.functional.normalize(d0 + 0.3 * torch.randn(p, d), dim=-1) * 2 ** 0.5
        # 70 % of the pixels have a (mutual) true partner.
        permutation, has_partner = torch.randperm(p), torch.rand(p) < 0.7
        corr0 = torch.where(has_partner, permutation, torch.full((p,), -1))
        corr1 = torch.full((p,), -1)
        corr1[permutation[has_partner]] = torch.arange(p)[has_partner]
        logits0, logits1 = torch.randn(2, p)
        scale = 1 / model.temperature ** 0.5
        ref = official.total_loss(*(jnp.asarray(x.numpy()) for x in (d0 * scale, d1 * scale, corr0, corr1,
                                                                    logits0, logits1)), None, None)
        ours = model.pair_loss(d0, d1, corr0, corr1, logits0, logits1)
        for value, expected in zip(ours, ref):
            torch.testing.assert_close(torch.as_tensor(float(value)), torch.as_tensor(float(expected)),
                                       atol=1e-4, rtol=1e-5)

    def test_network_matches_official(self) -> None:
        """Official ``SiLKVGG`` (random weights, copied into ours) gives the same logits and descriptors."""
        from local_features.models.silk import SiLKModel

        if str(VENDOR / "silk") not in sys.path:
            sys.path.insert(0, str(VENDOR / "silk"))
        with stub_modules(SILK_STUBS):
            from silk.backbones.silk.silk import SiLKVGG
        torch.manual_seed(0)
        official = SiLKVGG(1, padding=0, descriptor_scale_factor=2 ** 0.5,
                           default_outputs=("logits", "normalized_descriptors"))
        for module in official.modules():  # non-trivial BatchNorm statistics
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
        official.eval()
        ours = SiLKModel(backbone="official").eval()
        source = [v for k, v in official.state_dict().items() if "num_batches" not in k and "scale_factor" not in k]
        target = [k for k in ours.network.state_dict() if "num_batches" not in k]
        self.assertEqual(len(source), len(target))
        ours.network.load_state_dict(dict(zip(target, source)), strict=False)
        image = hpatches_image()[:, :, :200, :240]
        from local_features.models.base import to_gray
        ref_logits, ref_descriptors = official(to_gray(image))
        logits, descriptors = ours.dense(image)
        torch.testing.assert_close(logits, ref_logits[:, 0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(descriptors, ref_descriptors, atol=1e-5, rtol=1e-4)


class RIPETest(unittest.TestCase):
    """P6: network / descriptors (random weights copied), cell sampler and losses vs fraunhoferhhi/RIPE."""

    @staticmethod
    def official_package():
        """Import the official ``ripe`` package from vendor/RIPE."""
        if str(VENDOR / "RIPE") not in sys.path:
            sys.path.insert(0, str(VENDOR / "RIPE"))
        import ripe  # noqa: F401
        return ripe

    def test_network_matches_official(self) -> None:
        from local_features.models.ripe import IMAGENET_MEAN, IMAGENET_STD, RIPEModel

        self.official_package()
        from ripe.models.backbones.vgg import VGG
        from ripe.models.ripe import RIPE
        from ripe.models.upsampler.hypercolumn_features import HyperColumnFeatures

        torch.manual_seed(0)
        # use_instance_norm as in the training config (conf/backbones/vgg.yaml); the class default is True
        official = RIPE(net=VGG(pretrained=False, use_instance_norm=False), upsampler=HyperColumnFeatures()).eval()
        ours = RIPEModel(pretrained_backbone=False, backbone="official").eval()
        for module in official.modules():  # random BatchNorm statistics so that they are compared too
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
        ours.load_state_dict(official.state_dict(), strict=True)
        image = hpatches_image()[..., :240, :320]
        normalised = (image - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        heatmap, _ = ours.net(image)  # normalises inside (VGG)
        torch.testing.assert_close(heatmap, official(normalised)["heatmap"], atol=1e-4, rtol=1e-4)

        ref_kpts, ref_descs, _ = official.detectAndCompute(normalised[0], threshold=-1e9, top_k=300)
        result = ours.extract(image, 300)
        ref_order = np.lexsort(ref_kpts.numpy().T)
        order = np.lexsort(result["keypoints"].numpy().T)
        torch.testing.assert_close(result["keypoints"][order], ref_kpts[ref_order])
        torch.testing.assert_close(result["descriptors"][order], ref_descs[ref_order], atol=1e-5, rtol=1e-4)

    def test_sampler_matches_official(self) -> None:
        from local_features.models.ripe import sample_cells

        self.official_package()
        from ripe.models.ripe import KeypointSampler

        heatmap = torch.randn(2, 1, 48, 64) * 3
        padding = torch.ones(2, 1, 48, 64, dtype=torch.bool)
        torch.manual_seed(1)
        ref_kpts, ref_logp, ref_mask, _, _ = KeypointSampler(8)(heatmap, padding)
        torch.manual_seed(1)
        drawn = sample_cells(heatmap)
        torch.testing.assert_close(drawn["keypoints"], ref_kpts.reshape(2, -1, 2))
        torch.testing.assert_close(drawn["log_probs"], ref_logp.reshape(2, -1))
        self.assertTrue(torch.equal(drawn["accepted"], ref_mask.reshape(2, -1)))

    def test_losses_match_official(self) -> None:
        """Policy (dense reward matrix of train.py), keypoint penalty and contrastive loss, two items."""
        from local_features.models.ripe import contrastive_loss, pair_terms

        self.official_package()
        from ripe.losses.contrastive_loss import ContrastiveLoss
        from ripe.utils.utils import get_rewards

        generator = torch.Generator().manual_seed(2)
        fp_penalty, kp_penalty = -1e-7 * 0.4, -7e-7 * 0.4  # alpha = 0.4
        items = []
        for same_place in (True, False):
            n0, n1 = 120, 100
            log_probs = [-torch.rand(n, generator=generator) * 5 for n in (n0, n1)]
            for lp in log_probs:
                lp.requires_grad_(True)
            inside = [torch.rand(n, generator=generator) > 0.2 for n in (n0, n1)]
            selected = [(torch.rand(n, generator=generator) > 0.5) & m for n, m in zip((n0, n1), inside)]
            ids0, ids1 = torch.nonzero(selected[0])[:, 0], torch.nonzero(selected[1])[:, 0]
            m = min(len(ids0), len(ids1)) // 2
            matches = torch.stack([ids0[torch.randperm(len(ids0), generator=generator)[:m]],
                                   ids1[torch.randperm(len(ids1), generator=generator)[:m]]], 1)
            inliers = torch.rand(m, generator=generator) > 0.4
            descs = [torch.nn.functional.normalize(torch.randn(n, 16, generator=generator), dim=1) for n in (n0, n1)]
            items.append((same_place, log_probs, inside, selected, matches, inliers, descs))

        policy_stack, keypoint_stack, descriptor_stack = [], [], []
        total_sum, total_count, keypoint_ours, descriptor_ours = 0.0, 0, [], []
        official_loss = ContrastiveLoss(pos_margin=0.2, neg_margin=0.2)
        for same_place, (lp0, lp1), (in0, in1), (s0, s1), matches, inliers, (d0, d1) in items:
            with torch.enable_grad():
                rewards = get_rewards(1.0, torch.zeros(len(lp0), 2), torch.zeros(len(lp1), 2), s0, s1, in0, in1,
                                      None, matches, inliers, same_place, fp_penalty, filter_mode="ignore")
                dense = lp0[in0].view(-1, 1) + lp1[in1].view(1, -1)
                policy_stack.append((rewards * dense).view(-1))
                keypoint_stack.append((lp0[s0] * torch.full_like(lp0[s0], kp_penalty)).mean()
                                      + (lp1[s1] * torch.full_like(lp1[s1], kp_penalty)).mean())
                total, count, keypoint = pair_terms(lp0, lp1, s0, s1, in0, in1, matches, inliers, same_place,
                                                    fp_penalty, kp_penalty)
                total_sum, total_count = total_sum + total, total_count + count
            keypoint_ours.append(keypoint)
            descriptor_stack.append(official_loss(d0, d1, matches, inliers, same_place))
            descriptor_ours.append(contrastive_loss(d0, d1, matches, inliers, same_place, 0.2, 0.2))
        with torch.enable_grad():
            reference = torch.hstack(policy_stack).mean() + torch.stack(keypoint_stack).mean()
            ours = total_sum / total_count + torch.stack(keypoint_ours).mean()
            leaves = [lp for item in items for lp in item[1]]
            ref_grads = torch.autograd.grad(reference, leaves)
            our_grads = torch.autograd.grad(ours, leaves)
        torch.testing.assert_close(ours, reference, atol=1e-7, rtol=1e-5)
        for a, b in zip(our_grads, ref_grads):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-5)
        torch.testing.assert_close(torch.stack(descriptor_ours), torch.stack(descriptor_stack), atol=1e-5, rtol=1e-4)


class TraqPointTest(unittest.TestCase):
    """P7: descriptor (DINOv3 ConvNeXt-B from the official DINOv3 code, weights converted to timm names),
    detector, ``TraqPoint.extract`` and the stage-2 sampling / reward / losses vs xiaomi-research/traqpoint.

    The official ``extract`` converts keypoints with (x + 1) / 2 * W (ours W - 1), so its keypoints are
    compared after that scale and its descriptors against ours sampled at its own positions."""

    ROOT = VENDOR / "traqpoint"

    def official_path(self) -> None:
        if str(self.ROOT) not in sys.path:
            sys.path.insert(0, str(self.ROOT))

    def official_descriptor(self):
        """Official TraqPoint_Descriptor; the DINOv3 ConvNeXt-B comes from the DINOv3 repository in the
        torch hub cache (random weights; the official class only loads the checkpoint file)."""
        dinov3_root = Path(torch.hub.get_dir()) / "facebookresearch_dinov3_main"
        if not dinov3_root.exists():
            self.skipTest("DINOv3 repository not in the torch hub cache")
        sys.path.insert(0, str(dinov3_root))
        from dinov3.models.convnext import ConvNeXt, convnext_sizes
        self.official_path()
        from traqpoint.models import backbone_dinov3_conv as official_backbone
        from traqpoint.models.deformable_transformer import build_deforamble_transformer
        from traqpoint.models.descriptor import TraqPoint_Descriptor
        from traqpoint.models.position_encoding import PositionEmbeddingSine

        backbone = official_backbone.DINOV3ViTB16Backbone.__new__(official_backbone.DINOV3ViTB16Backbone)
        torch.nn.Module.__init__(backbone)
        backbone.dino = ConvNeXt(**convnext_sizes["base"])
        backbone.dino.init_weights()  # as the official hub function without a checkpoint
        for name, parameter in backbone.dino.named_parameters():  # layer scale 1e-6 at init would hide the blocks
            if "gamma" in name:
                parameter.data.uniform_(0.1, 0.5)
        backbone.patch_size, backbone.intermediate_layers, backbone.num_layers = 16, [0, 1, 2, 3], 4
        backbone.num_channels, backbone.strides = [128, 256, 512, 1024], [4, 8, 16, 32]
        joiner = official_backbone.Joiner(backbone, PositionEmbeddingSine(num_pos_feats=128, temperature=10000,
                                                                         normalize=True))
        config = dict(d_model=256, nhead=8, num_encoder_layers=4, dim_feedforward=1024, dropout=0.1,
                      activation="relu", num_feature_levels=4, enc_n_points=8)
        return TraqPoint_Descriptor(joiner, build_deforamble_transformer(config), 4)

    @staticmethod
    def copy_descriptor(official, ours) -> None:
        """Official descriptor weights -> ours (DINOv3 names converted with timm's own filter)."""
        from timm.models.convnext import checkpoint_filter_fn

        dino = {k[len("backbone.0.dino."):]: v for k, v in official.state_dict().items() if k.startswith("backbone.0.dino.")}
        state = {k: v for k, v in official.state_dict().items() if not k.startswith("backbone.")}
        timm_model = ours.backbone[0].model
        state.update({"backbone.0.model." + k: v for k, v in checkpoint_filter_fn(dino, timm_model).items()})
        ours.load_state_dict(state, strict=True)

    def test_extract_matches_official(self) -> None:
        from local_features.models.traqpoint import TraqPointModel

        torch.manual_seed(0)
        descriptor = self.official_descriptor()
        from traqpoint.models.detector import build_detector
        from traqpoint.traqpoint import TraqPoint
        official = TraqPoint(build_detector({}), descriptor, detection_threshold=0.0, top_k=512, device="cpu")
        for module in official.modules():  # non-trivial BatchNorm statistics
            if isinstance(module, torch.nn.BatchNorm2d) and module.running_mean is not None:
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
        official.eval()
        ours = TraqPointModel(stage="detector", pretrained_backbone=False, backbone="official").eval()
        self.copy_descriptor(official.descriptor, ours.descriptor)
        ours.detector.load_state_dict(official.detector.state_dict(), strict=True)

        image = hpatches_image()[:, :, :250, :330]  # not multiples of 32: checks the resize and rescale
        resized = torch.nn.functional.interpolate(image, (224, 320), mode="bilinear", align_corners=False)
        nested = sys.modules["traqpoint.utils.misc"].nested_tensor_from_tensor_list(list(resized))
        ref_desc, ref_match = official.descriptor(nested)
        desc, match = ours.descriptor(resized)
        torch.testing.assert_close(desc, ref_desc, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(match, ref_match, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(torch.sigmoid(ours.detector(resized)), official.detector(nested)[2],
                                   atol=1e-5, rtol=1e-4)

        ref = official.extract(image)[0]
        out = ours.extract(image, 512)
        rescale = torch.tensor([330 / 320, 250 / 224])
        to_ours = torch.tensor([319 / 320, 223 / 224])  # official (x + 1) / 2 * W -> ours (x + 1) / 2 * (W - 1)
        torch.testing.assert_close(out["keypoints"], ref["keypoints"] * to_ours, atol=1e-3, rtol=0)
        torch.testing.assert_close(out["keypoint_scores"], ref["scores"], atol=1e-5, rtol=1e-4)
        own_at_official = TraqPointModel.sample_descriptors(desc, ref["keypoints"] / rescale, (224, 320))
        torch.testing.assert_close(own_at_official, ref["descriptors"], atol=1e-4, rtol=0)

    def test_stage2_matches_official(self) -> None:
        """Sampling (same random draws), track reward with projections replaced by homographies,
        spatial entropy and the FAST heatmap."""
        from local_features.geometry import warp_points
        from local_features.models import traqpoint

        self.official_path()
        rl = load_module("traqpoint_rl_loss", self.ROOT / "training" / "losses" / "detector_rl_loss.py")
        fast = load_module("traqpoint_fast", self.ROOT / "training" / "losses" / "fast_detect_lossv2.py")
        torch.manual_seed(3)
        b, v, h, w = 2, 5, 240, 240
        logits = torch.randn(b, v, 1, h, w) * 2
        log_policy = torch.nn.functional.log_softmax(logits[:, 0].flatten(1), 1).view(b, 1, h, w)
        torch.manual_seed(4)
        ref_points, ref_logp = rl.grid_based_sampling(logits[:, 0], log_policy, grid_cell_size=40,
                                                      sampling_strategy="hybrid", num_global_samples=112)
        torch.manual_seed(4)
        points, logp = traqpoint.sample_points(logits[:, 0], log_policy, 40, 112)
        torch.testing.assert_close(points, ref_points)
        torch.testing.assert_close(logp, ref_logp)

        # small homographies (rotation + shift) so that most points stay inside
        homographies, rng = [], np.random.default_rng(0)
        for _ in range(b * (v - 1)):
            angle, shift = rng.uniform(-0.1, 0.1), rng.uniform(-20, 20, 2)
            homographies.append([[np.cos(angle), -np.sin(angle), shift[0]], [np.sin(angle), np.cos(angle), shift[1]],
                                 [0, 0, 1]])
        homographies = torch.tensor(homographies, dtype=torch.float32).view(b, v - 1, 3, 3)
        # smooth random field shared by the views (+ noise), so that projected points often match
        field = torch.nn.functional.interpolate(torch.randn(b, 32, 4, 4), size=(h // 4, w // 4), mode="bicubic",
                                                align_corners=True)
        descriptors = field[:, None] + 0.3 * torch.randn(b, v, 32, h // 4, w // 4)
        # official projection by depth / pose replaced by the homography; depth 1 everywhere and
        # projected depth 1, so its depth-consistency check (relative error < 0.2) passes
        rl.unproject_points = lambda coords, depth, intrinsics: (coords, torch.ones(coords.shape[:2]))
        rl.project_points = lambda points3d, pose, intrinsics: (warp_points(points3d, pose),
                                                                 torch.ones(points3d.shape[:2]))
        ref_reward, _, _ = rl.calculate_advanced_rewardv2(
            points, None, torch.ones(b, v, h, w), torch.zeros(b, v, 3, 3), homographies, descriptors, logits, 60,
            0.2, 0.5, 1.0, 1, 1.0, 0.5, v)
        reward = traqpoint.track_reward(points, descriptors, logits, homographies,
                                        torch.ones(points.shape[:2], dtype=torch.bool), 60, 0.5)
        torch.testing.assert_close(reward, ref_reward, atol=1e-5, rtol=1e-4)
        self.assertGreater(float(reward.min()), 0.0)  # the comparison is not trivially zero

        torch.testing.assert_close(traqpoint.spatial_entropy(log_policy.exp()),
                                   rl.spatial_entropy_regularization(log_policy.exp(), grid_size=16))
        images = hpatches_image()[:, :, :240, :320].repeat(2, 1, 1, 1)
        torch.testing.assert_close(traqpoint.fast_heatmap(images), fast.get_expert_keypoints_and_heatmap(images))


if __name__ == "__main__":
    unittest.main()
