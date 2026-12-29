"""Model registry: run configurations name a method by its key.

O* = own designs (baselines), P* = paper methods, S0 = shared 2D stage.
Every class takes ``(schema, config)`` and follows ``base.PointModel``.
"""

from __future__ import annotations

from ..schema import PointSchema
from .base import PointModel


def _registry() -> dict[str, type]:
    """Import lazily so that a run only loads what it uses (e.g. smplx)."""
    from .fmpose3d import FMPose3D
    from .hmr2 import HMR2
    from .lfm3d import LiftingFoundationModel
    from .lifting import MLPLifter, SimpleBaseline3D, TwoDStage
    from .metro import MetricVolume
    from .nlf import NeuralLocalizerField
    from .original import BoneKinematics, DirectRegression, HeatmapLocationMaps, PointQueryDecoder
    from .perspose import PersPose
    from .sam3d_body import PromptableBodyDecoder

    return {
        "s0_two_d_stage": TwoDStage,
        "o1_direct_regression": DirectRegression,
        "o2_heatmap_location_maps": HeatmapLocationMaps,
        "o3_mlp_lifter": MLPLifter,
        "o4_point_query_decoder": PointQueryDecoder,
        "o5_bone_kinematics": BoneKinematics,
        "p1_simple_baseline": SimpleBaseline3D,
        "p2_metro": MetricVolume,
        "p3_nlf": NeuralLocalizerField,
        "p4_hmr2": HMR2,
        "p5_sam3d_body": PromptableBodyDecoder,
        "p6_perspose": PersPose,
        "p7_fmpose3d": FMPose3D,
        "p8_lfm3d": LiftingFoundationModel,
    }


def method_names() -> list[str]:
    """All registered method keys."""
    return list(_registry())


def build_model(schema: PointSchema, config: dict) -> PointModel:
    """Instantiate ``config["method"]``.

    Args:
        schema: Point definition.
        config: Run configuration.

    Returns:
        The model.

    Raises:
        KeyError: Unknown method.
    """
    registry = _registry()
    if config["method"] not in registry:
        raise KeyError(f"Unknown method {config['method']!r}; known: {sorted(registry)}")
    return registry[config["method"]](schema, config)
