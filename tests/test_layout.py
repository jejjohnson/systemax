"""The layers: rules know no system, and systems do not know each other."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import systemax


SRC = Path(systemax.__path__[0]) / "_src"
MODULES = sorted(p for p in SRC.rglob("*.py") if p.name != "__init__.py")
#: What each layer may import from the package, besides itself.
BELOW = {"core": set(), "rules": set(), "systems": {"core", "rules"}}


def _imports(path: Path) -> set[str]:
    """The `systemax` modules that a file imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.level == 0, f"{path} has a relative import"
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return {name for name in found if name.split(".")[0] == "systemax"}


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(SRC)))
def test_imports_point_down(path: Path) -> None:
    here = path.relative_to(SRC).with_suffix("").parts
    for name in _imports(path) - {"systemax.exceptions"}:
        parts = name.split(".")
        assert parts[1] == "_src", f"{path} imports the public module {name}"
        layer = parts[2]
        if layer == here[0] and layer != "systems":
            continue
        assert layer in BELOW[here[0]], f"{path} imports {name}"


def test_no_earth_library_is_loaded() -> None:
    """A drug has no grid: the package loads neither gridax nor geophysix."""
    code = (
        "import sys, systemax.systems; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & "
        "{'gridax', 'geophysix', 'spectraldiffx', 'sesmax_core', 'argminax'}))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
