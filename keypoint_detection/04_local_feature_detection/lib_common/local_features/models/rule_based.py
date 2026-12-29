"""Rule-based (not learned) local features from OpenCV: R1 SIFT, R2 ORB, R3 AKAZE, R4 BRISK.

Binary descriptors (ORB, AKAZE, BRISK) are unpacked to +-1 vectors and
L2-normalised: for unit +-1 vectors the squared L2 distance is 4 / D times
the Hamming distance, so mutual nearest neighbours are the same as with
Hamming matching and every method goes through the same matcher.
SIFT descriptors become RootSIFT (L1-normalise, square root), the usual
choice with L2 matching.

OpenCV defaults are kept (detection thresholds included); only the number
of features is set to the keypoint budget (the strongest responses are kept).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from .base import LocalFeatureModel


def _create(name: str, max_keypoints: int):
    """OpenCV detector-descriptor by name (AKAZE / BRISK need opencv-contrib from OpenCV 5)."""
    if name == "sift":
        return cv2.SIFT_create(nfeatures=max_keypoints)
    if name == "orb":
        return cv2.ORB_create(nfeatures=max_keypoints)
    factory = {"akaze": "AKAZE_create", "brisk": "BRISK_create"}[name]
    for module in (cv2, getattr(cv2, "xfeatures2d", None)):
        if module is not None and hasattr(module, factory):
            return getattr(module, factory)()
    raise RuntimeError(f"{name}: not in this OpenCV build (needs opencv-contrib with OpenCV 5)")


class RuleBased(LocalFeatureModel):
    """OpenCV feature on the grey image.

    Args:
        name: sift / orb / akaze / brisk.
    """

    trainable = False
    grayscale = True

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def extract(self, image: torch.Tensor, max_keypoints: int) -> dict:
        """See ``LocalFeatureModel.extract``."""
        rgb = (image[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)  # (3, H, W) -> (H, W, 3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = _create(self.name, max_keypoints).detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) == 0:
            return {"keypoints": torch.zeros(0, 2), "descriptors": torch.zeros(0, 128), "keypoint_scores": torch.zeros(0)}
        order = np.argsort([-k.response for k in keypoints])[:max_keypoints]  # AKAZE / BRISK have no budget
        points = np.array([keypoints[i].pt for i in order], dtype=np.float32)
        scores = np.array([keypoints[i].response for i in order], dtype=np.float32)
        descriptors = descriptors[order]
        if descriptors.dtype == np.uint8 and self.name != "sift":
            bits = np.unpackbits(descriptors, axis=1).astype(np.float32) * 2 - 1  # (N, bytes) -> (N, bits) in {-1, 1}
            vectors = bits / np.sqrt(bits.shape[1])
        else:
            rooted = np.sqrt(descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1e-8))  # RootSIFT
            vectors = rooted / np.maximum(np.linalg.norm(rooted, axis=1, keepdims=True), 1e-8)
        return {"keypoints": torch.from_numpy(points), "descriptors": torch.from_numpy(vectors.astype(np.float32)),
                "keypoint_scores": torch.from_numpy(scores)}
