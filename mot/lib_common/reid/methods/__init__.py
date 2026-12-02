"""特徴の学習のしかた(mot/exp00201 の README の L)。方式の名前 → ReIDMethod を継承したクラス。

新しい方式は methods/{中身を表す名前}.py に ReIDMethod を継承して書き(train_batches・loss・embed)、ここに登録する。
"""
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod
from mot.lib_common.reid.methods.frozen_feature_triplet import FrozenFeatureTriplet
from mot.lib_common.reid.methods.samevideo_infonce import SameVideoInfoNCE

METHODS: dict[str, type[ReIDMethod]] = {
    "frozen_feature_triplet": FrozenFeatureTriplet,  # L0a
    "samevideo_infonce": SameVideoInfoNCE,  # L0b
}

__all__ = ["METHODS", "MethodDefaults", "ReIDMethod"]
