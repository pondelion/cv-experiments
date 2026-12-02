"""ReID の特徴の学習の損失。"""
from mot.lib_common.reid.losses.frame_infonce import frame_infonce
from mot.lib_common.reid.losses.triplet import triplet_loss

__all__ = ["frame_infonce", "triplet_loss"]
