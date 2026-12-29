"""Method registry: config["method"] -> model.

IDs follow exp04003: R = rule based, O = own baselines, P = paper based.
"""

from __future__ import annotations

from .base import LocalFeatureModel


def build_model(config: dict) -> LocalFeatureModel:
    """Build the method named by config["method"] with config["model"] keyword arguments."""
    method, kwargs = config["method"], config.get("model", {})
    if method in ("r1_sift", "r2_orb", "r3_akaze", "r4_brisk"):
        from .rule_based import RuleBased
        return RuleBased(method.split("_", 1)[1])
    if method in ("o1_harris_descriptor", "o2_cell_detector", "o3_full_resolution", "o4_global_attention"):
        from .original import OriginalModel
        return OriginalModel(method[:2], **kwargs)
    if method.startswith("p1_superpoint"):
        from .superpoint import SuperPointModel
        return SuperPointModel(**kwargs)
    if method == "p2_aliked":
        from .aliked import ALIKEDModel
        return ALIKEDModel(**kwargs)
    if method == "p3_xfeat":
        from .xfeat import XFeatModel
        return XFeatModel(**kwargs)
    if method == "p4_silk":
        from .silk import SiLKModel
        return SiLKModel(**kwargs)
    if method == "p5_rdd":
        from .rdd import RDDModel
        return RDDModel(**kwargs)
    if method == "p6_ripe":
        from .ripe import RIPEModel
        return RIPEModel(**kwargs)
    if method.startswith("p7_traqpoint"):
        from .traqpoint import TraqPointModel
        return TraqPointModel(**kwargs)
    raise KeyError(method)
