"""Make the downloaded SMPL neutral model loadable without chumpy.

The official ``SMPL_python_v.1.1.0.zip`` stores ``shapedirs`` as a chumpy
object (an old autodiff library that no longer installs with current NumPy).
Only its array value is needed, so we unpickle chumpy objects into a small
stand-in, keep their ``x`` array, and save a plain pickle where smplx looks
for it: ``datasets/body_models/smpl/SMPL_NEUTRAL.pkl``.

Usage (from the repository root):
    .venv/bin/python keypoint_detection/03_3d_keypoint_detection/exp03001_dataset_preparation/convert_smpl_model.py PATH/TO/SMPL_python_v.1.1.0.zip
"""

from __future__ import annotations

import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MEMBER = "SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl"


class _ChumpyValue:
    """Receives a pickled chumpy object's state (its array is in ``x``)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.state: dict = {}

    def __setstate__(self, state: dict) -> None:
        self.state = state


class _Unpickler(pickle.Unpickler):
    """Map every chumpy class to the stand-in above."""

    def find_class(self, module: str, name: str) -> type:
        if module.startswith("chumpy"):
            return _ChumpyValue
        return super().find_class(module, name)


def main() -> None:
    """Convert the neutral model from the official zip."""
    with zipfile.ZipFile(sys.argv[1]) as archive, archive.open(MEMBER) as handle:
        model = _Unpickler(handle, encoding="latin1").load()
    plain = {
        key: np.asarray(value.state["x"]) if isinstance(value, _ChumpyValue) else value
        for key, value in model.items()
    }
    target = ROOT / "datasets/body_models/smpl/SMPL_NEUTRAL.pkl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(plain, handle)
    print(target.relative_to(ROOT), {k: getattr(v, "shape", None) for k, v in plain.items() if hasattr(v, "shape")})


if __name__ == "__main__":
    main()
