"""Parts reused from the local-feature library (04xxx).

05xxx scores matches with exactly the 04xxx data loaders, estimators and
metrics (checked against glue-factory in exp04002), so that the two series
give comparable numbers. Importing them (instead of copying) keeps one
implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

_LIB_04 = Path(__file__).resolve().parents[3] / "04_local_feature_detection" / "lib_common"
if str(_LIB_04) not in sys.path:
    sys.path.insert(0, str(_LIB_04))

from local_features.benchmarks import CocoHomographyVal, HPatches, MegaDepth1500  # noqa: E402
from local_features.data import CocoHomographyTrain, relative_homography  # noqa: E402
from local_features.engine import build_scheduler, draw_matches, now  # noqa: E402
from local_features.evaluate import score_homography_pair, score_pose_pair, summarize_hpatches  # noqa: E402
from local_features.metrics import error_auc, mutual_nearest_neighbours  # noqa: E402
from local_features.models.backbones import DINOV3, Pyramid, TimmStages  # noqa: E402

__all__ = [
    "DINOV3",
    "CocoHomographyTrain",
    "CocoHomographyVal",
    "HPatches",
    "MegaDepth1500",
    "Pyramid",
    "TimmStages",
    "build_scheduler",
    "draw_matches",
    "error_auc",
    "mutual_nearest_neighbours",
    "now",
    "relative_homography",
    "score_homography_pair",
    "score_pose_pair",
    "summarize_hpatches",
]
