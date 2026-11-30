"""Image captioning architecture comparison using the shared task library."""

from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
# Make the repository runtime and task-local captioning package importable.
sys.path.insert(0, str(EXPERIMENT.parents[2]))
sys.path.insert(0, str(EXPERIMENT.parent / "lib_common"))

from captioning.cli import main


if __name__ == "__main__":
    main(EXPERIMENT)
