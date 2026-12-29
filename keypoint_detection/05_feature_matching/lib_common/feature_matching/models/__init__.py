"""Methods of exp05004 by config name (see exp05003 for the selection)."""

from __future__ import annotations


def build_model(config: dict):
    """The method of a run config: config["method"] + keyword arguments config["model"]."""
    method, kwargs = config["method"], dict(config.get("model", {}))
    if method in ("mnn", "ratio", "gms", "adalam"):
        from .rule_based import RuleBasedMatcher
        return RuleBasedMatcher(method, **kwargs)
    if method in ("o1", "o2", "o3"):
        from .original import SparseMatcher
        return SparseMatcher(method, **kwargs)
    if method == "o4":
        from .original import DenseMatcher
        return DenseMatcher(**kwargs)
    if method == "superglue":
        from .superglue import SuperGlueModel
        return SuperGlueModel(**kwargs)
    if method == "lightglue":
        from .lightglue import LightGlueModel
        return LightGlueModel(**kwargs)
    if method == "flexglue":
        from .flexglue import FlexGlueModel
        return FlexGlueModel(**kwargs)
    if method == "edm":
        from .edm import EDMModel
        return EDMModel(**kwargs)
    if method == "romav2":
        from .romav2 import RoMaV2Model
        return RoMaV2Model(**kwargs)
    raise KeyError(method)
