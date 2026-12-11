"""Guard CLI/package startup time: heavy dependencies must be imported lazily.

``import distopf`` (and therefore every ``distopf`` CLI call) used to import
cvxpy, pyomo, plotly and scipy.optimize, which took many seconds. These tests
run each import in a fresh interpreter, because the pytest process has usually
imported those packages already.
"""

import json
import subprocess
import sys

import pytest

import distopf as opf
from distopf import _LAZY_ATTRIBUTES, _LAZY_SUBMODULES

HEAVY_MODULES = ["cvxpy", "pyomo", "plotly", "scipy.optimize", "scipy.stats", "networkx"]


def _loaded_heavy_modules(statement: str) -> list[str]:
    """Run ``statement`` in a fresh interpreter; return the heavy modules loaded."""
    code = (
        f"import sys, json\n{statement}\n"
        f"print(json.dumps([m for m in {HEAVY_MODULES!r} if m in sys.modules]))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return json.loads(completed.stdout.splitlines()[-1])


@pytest.mark.unit
@pytest.mark.parametrize(
    "statement",
    [
        "import distopf",
        "import distopf.cli",
        "from distopf import create_case, CASES_DIR, PowerFlowResult",
        "import distopf.matrix_models.solvers",
    ],
)
def test_startup_imports_do_not_load_heavy_modules(statement):
    # distopf.matrix_models.solvers itself needs scipy.optimize (linprog) and
    # matrix_models.base needs networkx, but neither may pull in cvxpy, pyomo
    # or plotly.
    allowed = {"scipy.optimize", "networkx"} if "solvers" in statement else set()
    assert set(_loaded_heavy_modules(statement)) <= allowed


@pytest.mark.unit
def test_cli_help_does_not_load_heavy_modules():
    code = (
        "import sys, json\n"
        "from distopf.cli import distopf\n"
        "try:\n"
        "    distopf(['--help'], standalone_mode=False)\n"
        "except SystemExit:\n"
        "    pass\n"
        f"print(json.dumps([m for m in {HEAVY_MODULES!r} if m in sys.modules]))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert json.loads(completed.stdout.splitlines()[-1]) == []


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(_LAZY_ATTRIBUTES) + list(_LAZY_SUBMODULES))
def test_lazy_name_resolves_on_first_access(name):
    """Every lazy name is importable and equals the object in its home module."""
    value = getattr(opf, name)
    assert value is not None
    if name in _LAZY_ATTRIBUTES:
        import importlib

        home = importlib.import_module(_LAZY_ATTRIBUTES[name])
        assert value is getattr(home, name)


@pytest.mark.unit
def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'not_a_real_name'"):
        opf.not_a_real_name  # noqa: B018


@pytest.mark.unit
def test_all_names_resolve():
    missing = [name for name in opf.__all__ if not hasattr(opf, name)]
    assert missing == []
