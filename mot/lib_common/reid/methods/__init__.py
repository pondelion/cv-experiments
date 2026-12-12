"""特徴の学習のしかた(mot/exp00201 の README の L)。方式の名前 → ReIDMethod を継承したクラス。

新しい方式は methods/{中身を表す名前}.py に ReIDMethod を継承して書き(train_batches・loss・embed)、ここに登録する。
"""
from mot.lib_common.reid.methods.base import MethodDefaults, ReIDMethod
from mot.lib_common.reid.methods.frozen_feature_triplet import FrozenFeatureTriplet
from mot.lib_common.reid.methods.clip_reid import CLIPReIDMethod
from mot.lib_common.reid.methods.cluster_contrast import ClusterContrast
from mot.lib_common.reid.methods.echo_bid import EchoBID
from mot.lib_common.reid.methods.fastreid_sbs import FastReIDSBS
from mot.lib_common.reid.methods.qdtrack import QDTrack
from mot.lib_common.reid.methods.walker import Walker
from mot.lib_common.reid.methods.path_consistency import PathConsistency
from mot.lib_common.reid.methods.vla_reid import VLAReID
from mot.lib_common.reid.methods.samevideo_infonce import SameVideoInfoNCE

METHODS: dict[str, type[ReIDMethod]] = {
    "frozen_feature_triplet": FrozenFeatureTriplet,  # L0a
    "samevideo_infonce": SameVideoInfoNCE,  # L0b
    "fastreid_sbs": FastReIDSBS,  # L1
    "qdtrack": QDTrack,  # L2
    "walker": Walker,  # L3
    "clip_reid": CLIPReIDMethod,  # L5
    "cluster_contrast": ClusterContrast,  # L6
    "path_consistency": PathConsistency,  # L8
    "echo_bid": EchoBID,  # L10
    "vla_reid": VLAReID,  # L11
}

__all__ = ["METHODS", "MethodDefaults", "ReIDMethod"]
