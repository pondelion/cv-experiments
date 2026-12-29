"""Interface of the 05xxx matching methods and their use as pair matchers.

A method is either

* sparse (``uses_features = True``): it gets the fixed SIFT features of the
  two images (and the images, for methods that also read image features)
  and returns matched points, or
* dense (``uses_features = False``): it gets only the two images.

Both return the matched points of the pair, so that every method is scored
by the same pair-matcher evaluation (exp05002). Sparse methods that pair
keypoints return keypoint positions; sparse-to-dense methods (FlexGlue) may
return any position in image 1.

Shapes: N = keypoints of one image, D = descriptor size, K = matches,
H x W = image size.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn

from ..data import SiftFeatures
from ..evaluate import PairMatches, timed


class MatchingModel(nn.Module):
    """Base of all 05xxx methods.

    Attributes:
        trainable: False for the rule-based methods (only tested).
        uses_features: True = sparse (gets the fixed features).
    """

    trainable = True
    uses_features = True

    def match(self, features0: dict | None, features1: dict | None, image0: torch.Tensor,
              image1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Matched points of one pair.

        Args:
            features0 / features1: Fixed features of each image (keypoints (N, 2), descriptors (N, D),
                scales, oris, keypoint_scores (N,)), None for dense methods.
            image0 / image1: (3, H, W) RGB in [0, 1].

        Returns:
            points0 (K, 2), points1 (K, 2) pixels.
        """
        raise NotImplementedError

    def training_loss(self, batch: dict, step: int) -> tuple[torch.Tensor, dict]:
        """Loss of a training batch (see ``CocoHomographyPairs``) and float logs."""
        raise NotImplementedError

    def optim_parameters(self) -> list:
        """Parameters the optimizer updates."""
        return [p for p in self.parameters() if p.requires_grad]


def resize_long_side(image: torch.Tensor, max_side: int | None, multiple: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Shrink a (3, H, W) image so that its longer side is <= max_side (sides multiples of ``multiple``).

    Dense methods use this at inference (their official evaluation size); points found in the
    resized image are mapped back by multiplying with the returned (2,) scale (x, y).

    Returns:
        Resized image and scale = original size / resized size.
    """
    h, w = image.shape[-2:]
    if max_side is None or max(h, w) <= max_side:
        return image, image.new_ones(2)
    factor = max_side / max(h, w)
    nh, nw = max(multiple, round(h * factor / multiple) * multiple), max(multiple, round(w * factor / multiple) * multiple)
    resized = torch.nn.functional.interpolate(image[None], (nh, nw), mode="bilinear", align_corners=False,
                                              antialias=True)[0]
    return resized, image.new_tensor([w / nw, h / nh])


def points_of_matches(features0: dict, features1: dict, matches0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keypoint pairs of an index list matches0 (N0,) (-1 = unmatched)."""
    valid = matches0 > -1
    return features0["keypoints"][valid], features1["keypoints"][matches0[valid]]


def batch_features(batch: dict, view: int) -> dict:
    """Features of one view of a training batch: (B, V, N, ...) -> (B, N, ...)."""
    return {key: batch[key][:, view] for key in ("keypoints", "descriptors", "scales", "oris", "keypoint_scores")
            if key in batch}


class ModelPairMatcher:
    """A method as a pair matcher; fixed SIFT features are cached per image as in exp05002.

    Args:
        model: The method (eval mode).
        max_keypoints: SIFT budget of the benchmark.
        device: Device of the method (SIFT runs on the CPU, as in exp05002 with OpenCV).
    """

    def __init__(self, model: MatchingModel, max_keypoints: int, device: torch.device) -> None:
        self.model, self.device = model, device
        self.sift = SiftFeatures(max_keypoints) if model.uses_features else None
        self.cache: dict[str, tuple[dict, float]] = {}

    def features(self, image: torch.Tensor) -> tuple[dict, float]:
        """SIFT features of a (3, H, W) image on the method's device and the extraction seconds."""
        key = hashlib.sha1(image.numpy().tobytes()).hexdigest()
        if key not in self.cache:
            out, seconds = timed(self.sift, image)
            self.cache[key] = ({k: v.to(self.device) for k, v in out.items()}, seconds)
        return self.cache[key]

    def __call__(self, image0: torch.Tensor, image1: torch.Tensor) -> PairMatches:
        f0 = f1 = None
        seconds = 0.0
        if self.sift is not None:
            (f0, s0), (f1, s1) = self.features(image0), self.features(image1)
            seconds = s0 + s1
        (points0, points1), s_match = timed(self.model.match, f0, f1, image0.to(self.device), image1.to(self.device))
        num_keypoints = (len(f0["keypoints"]) + len(f1["keypoints"])) / 2 if f0 is not None else 0.0
        return PairMatches(points0.cpu().double().numpy(), points1.cpu().double().numpy(), num_keypoints,
                           seconds + s_match)
