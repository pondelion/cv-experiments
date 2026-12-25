"""Joint definition shared by every 03xxx experiment.

Both data sources give SMPL joints: 3DPW stores the 24 SMPL joint positions,
and the COCO pseudo annotations are SMPL parameters that the SMPL body model
turns into the same 24 joints. All coordinates are in meters, in the camera
frame (x right, y down, z forward), matching the image projection with K.
"""

from __future__ import annotations

# The 24 joints in SMPL's output order.
SMPL_JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
)

# Index of each left joint's right-side partner (and vice versa) for
# horizontal flip augmentation; centre joints map to themselves.
FLIP_INDEX: tuple[int, ...] = (
    0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10,
    12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22,
)

# Joints scored by the metrics: the main body joints. Hands, feet and the
# three spine joints are excluded because their positions are defined by the
# body model rather than by visible anatomy (feet / hands) or are hard to see.
EVAL_JOINTS: tuple[int, ...] = (
    1, 2, 4, 5, 7, 8,  # hips, knees, ankles
    12, 15,  # neck, head
    16, 17, 18, 19, 20, 21,  # shoulders, elbows, wrists
)

# The origin for root-relative errors: the midpoint of the two hips. It is
# computed from scored joints only, so a method that predicts just
# EVAL_JOINTS can still be evaluated.
ROOT_JOINTS: tuple[int, int] = (1, 2)
