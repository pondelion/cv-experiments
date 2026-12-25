"""Refresh validation curves and the README discussion from saved results.

Reads only saved histories and results json (no images, checkpoints or GPU),
redraws ``results/curves/`` and rewrites the generated README sections. The
hand-edited test tables between the result markers are kept as they are.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parent / "lib_common"))


def main() -> None:
    """Publish the curves and discussion once."""
    # Plotting stays on the CPU so it never competes with a training job.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from keypoints.reporting.publisher import publish

    print(json.dumps(publish(EXP)), flush=True)


if __name__ == "__main__":
    main()
