"""Parts reused from the 2D keypoint library (01xxx).

The 3D models use the same timm backbone wrapper, U-Net decoder and crop
geometry as the 2D experiments, and the 2D stage of the lifting methods is
the 2D experiments' map + offset model. Importing them (instead of copying)
keeps the two series on identical image features and crops.
"""

from __future__ import annotations

import sys
from pathlib import Path

_LIB_2D = Path(__file__).resolve().parents[3] / "01_2d_keypoint_detection" / "lib_common"
if str(_LIB_2D) not in sys.path:
    sys.path.insert(0, str(_LIB_2D))

from keypoints.data.geometry import CropTransform, instance_crop  # noqa: E402
from keypoints.losses.offset import OffsetLoss  # noqa: E402
from keypoints.models.backbones.timm import TimmBackbone  # noqa: E402
from keypoints.models.blocks.decoders import UNetDecoder, conv_block  # noqa: E402
from keypoints.models.offset import OffsetKeypointModel  # noqa: E402

__all__ = [
    "CropTransform",
    "OffsetKeypointModel",
    "OffsetLoss",
    "TimmBackbone",
    "UNetDecoder",
    "conv_block",
    "instance_crop",
]
