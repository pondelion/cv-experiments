"""Load selected public definitions for isolated, CPU-only parity checks."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any


def load_definitions(
    path: Path,
    names: set[str],
    namespace: dict[str, Any],
) -> dict[str, Any]:
    """Compile original definitions without importing unrelated frameworks.

    Args:
        path: Pinned source file.
        names: Top-level definition names required by the test.
        namespace: Explicit public dependencies or framework adapter stubs.

    Returns:
        Namespace containing original definitions without registry decorators.
    """
    tree = ast.parse(path.read_text())
    nodes = []
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in names
        ):
            node.decorator_list = []
            nodes.append(node)
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    # Execute only selected definitions from the pinned local reference.
    exec(  # noqa: S102
        compile(ast.fix_missing_locations(module), str(path), "exec"),
        namespace,
    )
    return namespace
