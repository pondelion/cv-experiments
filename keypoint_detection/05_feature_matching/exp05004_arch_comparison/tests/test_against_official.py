"""The exp05004 methods against their official code (CPU, 2 threads, a few pairs).

Run from the repository root:
    .venv/bin/python -m unittest discover keypoint_detection/05_feature_matching/exp05004_arch_comparison/tests

Each test loads the same weights into our module and into the official one
(released weights where they fit our input, otherwise our random weights copied
over) and compares the outputs on the same inputs. For the methods whose image
backbone we replaced (P3 / P4 / P5) the official model gets our backbone
features, so everything after the backbone is compared. The official code is
read from ``vendor/`` (glue-factory, FlexGlue, EDM, romav2) and the installed
``lightglue`` package.
"""

from __future__ import annotations

import logging
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
REPOSITORY = TASK.parents[1]
VENDOR = REPOSITORY / "vendor"
DATASETS = REPOSITORY / "datasets"
sys.path.insert(0, str(TASK / "lib_common"))
sys.path.insert(0, str(VENDOR / "glue-factory"))
torch.set_num_threads(2)
if not hasattr(np, "trapz"):  # glue-factory still calls the name removed in NumPy 2.x
    np.trapz = np.trapezoid

from feature_matching.data import SiftFeatures  # noqa: E402
from feature_matching.shared04 import HPatches, relative_homography  # noqa: E402
from feature_matching.supervision import assignment_nll, point_matches_from_homography  # noqa: E402

CPU = torch.device("cpu")
PX = 1e-3  # tolerance of predicted positions (pixels)


def hpatches_pair(index: int = 0):
    """An HPatches pair (viewpoint sequence, short side 480 as in the benchmark)."""
    return HPatches(DATASETS / "hpatches" / "hpatches-sequences-release")[index]


def sift_pair(pair, max_keypoints: int = 512) -> tuple[dict, dict]:
    sift = SiftFeatures(max_keypoints)
    return sift(pair.image0), sift(pair.image1)


def training_batch(num_keypoints: int | None = 512, size: int = 2) -> dict:
    """A collated batch of COCO homography pairs (exp05004 training data, photometric off)."""
    from feature_matching.data import CocoHomographyPairs
    data = CocoHomographyPairs(DATASETS / "sets/local_features/coco_homography_train_20k_v1.json", DATASETS,
                               view_size=(640, 480), photometric=False, limit=size, num_keypoints=num_keypoints)
    return torch.utils.data.default_collate([data[i] for i in range(size)])


# official buffers without a counterpart in ours: LightGlue's early-stop thresholds (we disable early stopping)
NOT_COPIED = ("confidence_thresholds",)


def copy_state(source: torch.nn.Module, target: torch.nn.Module, prefix: str = "",
               skip: tuple[str, ...] = ()) -> list[str]:
    """Load source's state dict (optionally a sub-tree of ``prefix``, without keys starting with ``skip``)
    into target; returns the target keys left out."""
    state = {k[len(prefix):]: v for k, v in source.state_dict().items()
             if k.startswith(prefix) and k not in NOT_COPIED and not k.startswith(skip or ("\0",))}
    missing, unexpected = target.load_state_dict(state, strict=False)
    if unexpected:
        raise AssertionError(f"unexpected keys {unexpected[:5]}")
    return missing


class SupervisionTest(unittest.TestCase):
    def test_point_matches_equal_gluefactory(self) -> None:
        """Our ground-truth matches = glue-factory ``gt_matches_from_homography`` (3 / 3 px)."""
        from gluefactory.geometry.gt_generation import gt_matches_from_homography
        batch = training_batch()
        kp0, kp1 = batch["keypoints"][:, 0], batch["keypoints"][:, 1]
        homography = relative_homography(batch["homographies"], 0, 1)
        ours = point_matches_from_homography(kp0, kp1, homography, 3, 3)
        ref = gt_matches_from_homography(kp0, kp1, homography, pos_th=3, neg_th=3)
        for key in ("assignment", "matches0", "matches1"):
            torch.testing.assert_close(ours[key], ref[key], msg=key)
        self.assertGreater(int((ours["matches0"] > -1).sum()), 100)

    def test_assignment_nll_equal_gluefactory(self) -> None:
        """Our balanced NLL = glue-factory ``NLLLoss`` (LightGlue) on the same log assignment."""
        from gluefactory.models.utils.losses import NLLLoss
        torch.manual_seed(0)
        batch = training_batch()
        kp0, kp1 = batch["keypoints"][:, 0], batch["keypoints"][:, 1]
        truth = point_matches_from_homography(kp0, kp1, relative_homography(batch["homographies"], 0, 1), 3, 3)
        log_assignment = torch.randn(2, kp0.shape[1] + 1, kp1.shape[1] + 1).log_softmax(-1)
        ours, _ = assignment_nll(log_assignment, truth)
        data = {"gt_matches0": truth["matches0"], "gt_matches1": truth["matches1"],
                "gt_assignment": truth["assignment"]}
        ref, _, _ = NLLLoss({"nll_balancing": 0.5})({"log_assignment": log_assignment}, data)
        torch.testing.assert_close(ours, ref)


class LightGlueTest(unittest.TestCase):
    """P2 against the ``lightglue`` package (released SIFT weights) and glue-factory's loss."""

    def test_inference_equals_released_sift_model(self) -> None:
        from lightglue import LightGlue
        from feature_matching.models.lightglue import LightGlueModel
        official = LightGlue(features="sift", depth_confidence=-1, width_confidence=-1, filter_threshold=0.1).eval()
        ours = LightGlueModel().eval()
        missing = copy_state(official, ours)
        self.assertEqual(missing, [])
        pair = hpatches_pair()
        f0, f1 = sift_pair(pair)
        with torch.no_grad():
            points0, points1 = ours.match(f0, f1, pair.image0, pair.image1)
            data = {f"image{i}": {"keypoints": f["keypoints"][None], "descriptors": f["descriptors"][None],
                                  "scales": f["scales"][None], "oris": f["oris"][None],
                                  "image_size": torch.tensor([[im.shape[-1], im.shape[-2]]])}
                    for i, (f, im) in enumerate(((f0, pair.image0), (f1, pair.image1)))}
            ref = official(data)
        matches = ref["matches"][0]
        torch.testing.assert_close(points0, f0["keypoints"][matches[:, 0]])
        torch.testing.assert_close(points1, f1["keypoints"][matches[:, 1]])
        self.assertGreater(len(points0), 50)

    def test_loss_equals_gluefactory(self) -> None:
        """Training loss (deep supervision + token confidence) = glue-factory ``matchers.lightglue``."""
        from gluefactory.models import get_model
        from feature_matching.models.lightglue import LightGlueModel
        torch.manual_seed(0)
        ours = LightGlueModel().train()
        official = get_model("matchers.lightglue")({"input_dim": 128, "add_scale_ori": True, "flash": False,
                                                    "filter_threshold": 0.1}).train()
        self.assertEqual([k for k in copy_state(ours, official) if k not in NOT_COPIED], [])
        batch = training_batch()
        loss, _ = ours.training_loss(batch, 0)
        size = torch.tensor([[640, 480]]).expand(2, -1)
        truth = point_matches_from_homography(batch["keypoints"][:, 0], batch["keypoints"][:, 1],
                                              relative_homography(batch["homographies"], 0, 1), 3, 3)
        data = {"view0": {"image_size": size}, "view1": {"image_size": size},
                "gt_matches0": truth["matches0"], "gt_matches1": truth["matches1"],
                "gt_assignment": truth["assignment"]}
        for i in range(2):
            for key, name in (("keypoints", "keypoints"), ("descriptors", "descriptors"), ("scales", "scales"),
                              ("oris", "oris")):
                data[f"{name}{i}"] = batch[key][:, i]
        losses, _ = official.loss(official(data), data)
        torch.testing.assert_close(loss, losses["total"].mean())


class SuperGlueTest(unittest.TestCase):
    """P1 against glue-factory's ``gluefactory_nonfree.superglue`` (SIFT size 128, our random weights)."""

    def setUp(self) -> None:
        from gluefactory.models import get_model
        from feature_matching.models.superglue import SuperGlueModel
        torch.manual_seed(0)
        self.ours = SuperGlueModel()
        self.official = get_model("gluefactory_nonfree.superglue")({"descriptor_dim": 128, "weights": None})
        self.assertEqual(copy_state(self.ours, self.official), [])

    def gluefactory_data(self, f0: dict, f1: dict, size0, size1) -> dict:
        data = {"view0": {"image_size": size0, "image": torch.zeros(len(size0), 1, 2, 2)},
                "view1": {"image_size": size1, "image": torch.zeros(len(size1), 1, 2, 2)}}
        for i, f in enumerate((f0, f1)):
            data.update({f"keypoints{i}": f["keypoints"], f"descriptors{i}": f["descriptors"],
                         f"keypoint_scores{i}": f["keypoint_scores"]})
        return data

    def test_inference(self) -> None:
        pair = hpatches_pair()
        f0, f1 = sift_pair(pair)
        self.ours.eval(), self.official.eval()
        with torch.no_grad():
            points0, points1 = self.ours.match(f0, f1, pair.image0, pair.image1)
            size0 = torch.tensor([[pair.image0.shape[-1], pair.image0.shape[-2]]])
            size1 = torch.tensor([[pair.image1.shape[-1], pair.image1.shape[-2]]])
            ref = self.official(self.gluefactory_data({k: v[None] for k, v in f0.items()},
                                                      {k: v[None] for k, v in f1.items()}, size0, size1))
        matches0 = ref["matches0"][0].long()
        valid = matches0 > -1
        torch.testing.assert_close(points0, f0["keypoints"][valid])
        torch.testing.assert_close(points1, f1["keypoints"][matches0[valid]])

    def test_loss(self) -> None:
        batch = training_batch()
        self.ours.train(), self.official.train()
        loss, _ = self.ours.training_loss(batch, 0)
        size = torch.tensor([[640, 480]]).expand(2, -1)
        f0 = {k: batch[k][:, 0] for k in ("keypoints", "descriptors", "keypoint_scores")}
        f1 = {k: batch[k][:, 1] for k in ("keypoints", "descriptors", "keypoint_scores")}
        data = self.gluefactory_data(f0, f1, size, size)
        truth = point_matches_from_homography(f0["keypoints"], f1["keypoints"],
                                              relative_homography(batch["homographies"], 0, 1), 3, 3)
        data.update({"gt_matches0": truth["matches0"], "gt_matches1": truth["matches1"],
                     "gt_assignment": truth["assignment"]})
        losses = self.official.loss(self.official(data), data)
        torch.testing.assert_close(loss, losses["total"].mean())


class FlexGlueTest(unittest.TestCase):
    """P3 against ``vendor/FlexGlue`` (inference code only; our random weights, same backbone features)."""

    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(VENDOR / "FlexGlue"))

    def test_descriptor_head(self) -> None:
        """Our stride-8 head on the timm ConvNeXt-T stages = official ``LinearConvHead`` with those channels."""
        from flexglue.descriptor import LinearConvHead
        from feature_matching.models.flexglue import DenseDescriptor
        torch.manual_seed(0)
        ours = DenseDescriptor("convnext_tiny.dinov3_lvd1689m", pretrained=False).eval()
        official = LinearConvHead(in_dims=ours.backbone.channels).eval()
        self.assertEqual(copy_state(ours.head, official), [])
        image = hpatches_pair().image0[None]
        with torch.no_grad():
            stages = ours.backbone(torch.nn.functional.interpolate(image, (512, 512), mode="bilinear"))
            torch.testing.assert_close(ours.head(stages), official(stages))

    def test_matcher(self) -> None:
        """Both-direction keypoint correspondences (cycle check, border check, confidence) = official ``match``.

        Thresholds are opened (filter 0, cycle error 1e9 px) so that the untrained weights still give
        all keypoints and every predicted point is compared.
        """
        from flexglue.flexglue import FlexGlue
        from feature_matching.models.flexglue import FlexGlueModel
        torch.manual_seed(0)
        open_gates = {"filter_threshold": 0.0, "max_distance_px": 1e9}
        ours = FlexGlueModel(pretrained_backbone=False, **open_gates).eval()
        official = FlexGlue(describe=False, weights=None, mp=None, **open_gates).eval()
        self.assertEqual(copy_state(ours, official, skip=("descriptor.",)), [])
        pair = hpatches_pair()
        f0, f1 = sift_pair(pair, 256)
        sizes = [torch.tensor([[im.shape[-1], im.shape[-2]]], dtype=torch.float32) for im in (pair.image0, pair.image1)]
        keypoints = [f0["keypoints"][None].float(), f1["keypoints"][None].float()]
        with torch.no_grad():
            dense = [ours.descriptor(im[None]) for im in (pair.image0, pair.image1)]
            points0, points1 = ours.match_dense_features(dense[0], dense[1], keypoints, sizes)
            ref = official.match(*[{"features": d, "keypoints": k, "image_size": s}
                                   for d, k, s in zip(dense, keypoints, sizes)])
        valid = ref["matches0"][0] > -1
        self.assertGreater(int(valid.sum()), 100)
        # float32 rounding of positions of hundreds of px (op order): 1e-3 px
        torch.testing.assert_close(points0, ref["keypoints0"][0][valid], atol=PX, rtol=0)
        torch.testing.assert_close(points1, ref["keypoints1"][0][valid], atol=PX, rtol=0)


def stub_modules(names: dict[str, dict]) -> None:
    """Empty stand-ins for packages the official code imports but the tested parts do not use."""
    for name, attributes in names.items():
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            module = types.ModuleType(name)
            module.__dict__.update(attributes)
            sys.modules[name] = module


class EDMTest(unittest.TestCase):
    """P4 against ``vendor/EDM`` (neck, coarse matching, fine matching with our weights; the official
    forward gets our backbone)."""

    @classmethod
    def setUpClass(cls) -> None:
        logger = logging.getLogger("edm")
        stub_modules({"loguru": {"logger": logger, "_Logger": type(logger)},  # training logs only
                      "yacs": {}, "yacs.config": {"CfgNode": dict},  # config files only
                      "lightning": {}, "lightning.pytorch": {},
                      "lightning.pytorch.utilities": {"rank_zero_only": lambda f: f}})
        sys.path.insert(0, str(VENDOR / "EDM"))

    def test_inference(self) -> None:
        """Matches of both refinement directions after sigma selection = official forward (eval).

        The coarse / sigma thresholds are opened (0) so that the untrained weights give matches.
        """
        from src.edm.edm import EDM
        from feature_matching.models.edm import EDMModel, to_grey
        torch.manual_seed(0)
        train_size, size = (480, 640), (512, 704)  # RoPE position scaling train / test != 1
        ours = EDMModel(train_size=train_size, threshold=0.0, sigma_threshold=0.0, pretrained_backbone=False).eval()
        cells = (size[0] // 8) * (size[1] // 8)
        config = {
            "local_resolution": 8, "mp": False, "half": False, "deploy": False,
            "backbone": {"block_dims": [32, 64, 128, 256, 256]},
            "neck": {"d_model": 256, "nhead": 8, "layer_names": ["self", "cross"] * 2, "agg_size0": 1,
                     "agg_size1": 1, "rope": True, "npe": [*train_size, *size]},
            "coarse": {"mconf_thr": ours.threshold, "border_rm": 0, "dsmax_temperature": ours.temperature,
                       "train_pad_num": 32, "topk": int(ours.topk_ratio * cells), "ds_opt": True},
            "fine": {"droprate": None, "coord_length": 16, "bi_directional_refine": True,
                     "sigma_thr": ours.sigma_threshold, "sigma_selection": True},
        }
        official = EDM(config).eval()
        missing = copy_state(ours, official, skip=("backbone.",))  # all after the backbone is copied
        self.assertEqual([k for k in missing if not k.startswith("backbone.")], [])
        official.backbone = ours.backbone  # same features: official input is the grey image too
        pair = hpatches_pair()
        images = [torch.nn.functional.interpolate(im[None], size, mode="bilinear")[0] for im in (pair.image0, pair.image1)]
        with torch.no_grad():
            points0, points1 = ours.match_resized(*images)
            data = {"image0": to_grey(images[0][None]), "image1": to_grey(images[1][None])}
            official(data)
        self.assertGreater(len(points0), 100)
        torch.testing.assert_close(points0, data["mkpts0_f"], atol=PX, rtol=0)
        torch.testing.assert_close(points1, data["mkpts1_f"], atol=PX, rtol=0)


class RoMaV2Test(unittest.TestCase):
    """P5 against ``vendor/romav2`` (official matcher and refiners with our weights; the official
    forward gets our encoder and refiner features). Small square sizes (lr 320, hr 448) keep it short."""

    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(VENDOR / "romav2" / "src"))
        pair = hpatches_pair()
        cls.images = (pair.image0, pair.image1)
        cls.models = {amp: cls.build(amp) for amp in (False, True)}

    @staticmethod
    def build(amp: bool):
        """(ours, official) with the same weights; amp False = float32 everywhere on both sides."""
        from romav2.matcher import Matcher
        from romav2.refiner import Refiners
        from romav2.romav2 import RoMaV2
        from feature_matching.models.romav2 import RoMaV2Model
        torch.manual_seed(0)
        ours = RoMaV2Model(pretrained_backbone=False, lr_size=320, hr_size=448, amp=amp).eval()
        matcher = Matcher(Matcher.Cfg(dim=768, feat_dim=768, pos_emb_dim=768, enable_amp=amp))
        refiners = Refiners(Refiners.Cfg())
        for refiner in refiners.values():  # official refiner blocks: bfloat16 unless disabled here
            for block in [refiner.block1, *refiner.hidden_blocks]:
                block.enable_amp = amp
        for official_part, mine in ((matcher, ours.matcher), (refiners, ours.refiners)):
            if copy_state(mine, official_part):
                raise AssertionError("weights not copied")
        # official RoMaV2 shell without its weight download, with our encoder / refiner features
        official = RoMaV2.__new__(RoMaV2)
        torch.nn.Module.__init__(official)
        official.matcher, official.refiners = matcher, refiners
        official.f = ours.encode
        official.refiner_features = lambda image: ours.fine_features(image, ema=False)
        official.anchor_width = official.anchor_height = 512
        official.apply_setting("mega1500")
        official.H_lr = official.W_lr = 320
        official.H_hr = official.W_hr = 448
        return ours, official.eval()

    @staticmethod
    def official_dpt_autocast(enabled: bool):
        """The official DPT head always enters a bfloat16 autocast; for the float32 comparison its
        ``torch.autocast`` is replaced by a no-op (only inside ``romav2.dpt``)."""
        import contextlib
        import romav2.dpt as dpt
        if enabled:
            return contextlib.nullcontext()
        proxy = types.ModuleType("torch_without_autocast")
        proxy.__dict__.update(torch.__dict__)
        proxy.autocast = lambda *args, **kwargs: contextlib.nullcontext()

        @contextlib.contextmanager
        def swap():
            dpt.torch = proxy
            try:
                yield
            finally:
                dpt.torch = torch
        return swap()

    def forward_pair(self, amp: bool):
        ours, official = self.models[amp]
        resize = lambda im, s: torch.nn.functional.interpolate(im[None], (s, s), mode="bicubic", antialias=True)  # noqa: E731
        lr = [resize(im, 320) for im in self.images]
        hr = [resize(im, 448) for im in self.images]
        with torch.no_grad():
            mine = ours.predict(lr[0], lr[1], hr[0], hr[1])
        with self.official_dpt_autocast(amp):
            ref = official(lr[0], lr[1], img_A_hr=hr[0], img_B_hr=hr[1])
        return mine, ref

    def test_forward_float32(self) -> None:
        """Warps and confidences (overlap + precision) of both directions after the two refiner passes,
        float32 on both sides: equal up to float32 rounding."""
        mine, ref = self.forward_pair(False)
        for key in ("warp_AB", "confidence_AB", "warp_BA", "confidence_BA"):
            torch.testing.assert_close(mine[key], ref[key], atol=1e-4, rtol=1e-4, msg=key)

    def test_forward_bfloat16(self) -> None:
        """Same with the official bfloat16 autocast regions on both sides: warps within 2e-3 (normalised
        units, ~0.3 px at 320 px), i.e. bfloat16 rounding of slightly different float32 inputs."""
        mine, ref = self.forward_pair(True)
        for key in ("warp_AB", "warp_BA"):
            torch.testing.assert_close(mine[key], ref[key], atol=2e-3, rtol=0, msg=key)

    def test_matches(self) -> None:
        """Sampled matches (confidence + KDE-balanced draws, same random stream) = official match + sample
        (float32, so that both draw from the same confidences)."""
        ours, official = self.models[False]
        with torch.no_grad():
            points0, points1 = ours.match(None, None, *self.images)
        with self.official_dpt_autocast(False):
            preds = official.match(self.images[0][None], self.images[1][None])
        torch.manual_seed(0)
        matches, _, _, _ = official.sample(preds, 5000)
        (h0, w0), (h1, w1) = self.images[0].shape[-2:], self.images[1].shape[-2:]
        ref0, ref1 = official.to_pixel_coordinates(matches, h0, w0, h1, w1)
        self.assertEqual(len(points0), 5000)
        # float32 noise of the predictions (<= 1e-4, see test_forward_float32) can flip a rare draw
        error = torch.maximum((points0 - ref0).abs().amax(-1), (points1 - ref1).abs().amax(-1))
        self.assertGreaterEqual(float((error <= PX).float().mean()), 0.999)
        self.assertLess(float(error.max()), 2.0)


class GMSTest(unittest.TestCase):
    """R3 against OpenCV ``xfeatures2d.matchGMS`` (opencv-contrib; skipped without it). Run once with a
    temporary contrib build first on PYTHONPATH (``pip install --target``), not installed in the venv."""

    def test_inliers_equal_opencv(self) -> None:
        import cv2
        if not hasattr(cv2, "xfeatures2d"):
            self.skipTest("opencv-contrib not available")
        from feature_matching.models.rule_based import descriptor_distances, gms_inliers
        from feature_matching.shared04 import MegaDepth1500
        pairs = [hpatches_pair(i) for i in (0, 100, 300)]
        pairs.append(MegaDepth1500(DATASETS / "megadepth1500" / "megadepth1500")[0])
        for k, pair in enumerate(pairs):
            f0, f1 = sift_pair(pair, 2048 if k == 3 else 1024)
            nearest = descriptor_distances(f0["descriptors"], f1["descriptors"]).argmin(-1).numpy()
            matches = np.stack([np.arange(len(nearest)), nearest], 1)
            size0 = (pair.image0.shape[-1], pair.image0.shape[-2])
            size1 = (pair.image1.shape[-1], pair.image1.shape[-2])
            ours = gms_inliers(f0["keypoints"].numpy(), f1["keypoints"].numpy(), matches, size0, size1, 6.0)
            keypoints = [[cv2.KeyPoint(float(x), float(y), 1.0) for x, y in f["keypoints"].numpy()] for f in (f0, f1)]
            dmatches = [cv2.DMatch(int(i), int(j), 0.0) for i, j in matches]
            kept = cv2.xfeatures2d.matchGMS(size0, size1, keypoints[0], keypoints[1], dmatches,
                                            withRotation=False, withScale=False, thresholdFactor=6.0)
            ref = np.zeros(len(matches), bool)
            ref[[m.queryIdx for m in kept]] = True
            np.testing.assert_array_equal(ours, ref, err_msg=f"pair {k}")
            print(f"GMS pair {k}: {ours.sum()} inliers of {len(matches)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    unittest.main()
