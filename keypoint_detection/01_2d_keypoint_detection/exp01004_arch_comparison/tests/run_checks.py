"""Run tiny CPU tests without a GPU, real backbone, or real image input."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

# Set resource limits before importing numerical libraries or test modules.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"


def main() -> None:
    """Discover bounded component and mechanism tests and report failures."""
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tests = unittest.defaultTestLoader.discover(str(Path(__file__).parent))
    result = unittest.TextTestRunner(verbosity=1).run(tests)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
