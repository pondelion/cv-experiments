"""ReID の特徴のモデル: FastReID の SBS(sbs.py)、固定した特徴の上の残差の MLP の head(mlp_head.py)。
学習なしの DINOv3 の特徴は features.py。
"""
from mot.lib_common.reid.models.mlp_head import ResidualMLPHead
from mot.lib_common.reid.models.sbs import SBS

__all__ = ["ResidualMLPHead", "SBS"]
