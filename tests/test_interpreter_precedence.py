"""Which Python the rules of claimcheck run with, and who decides.

The variable CLAIMCHECK_PY comes first, then a `PY` that the project sets for its own rules, and last the Python that
claimcheck finds by itself. A project may need an older Python for its own rules, and claimcheck cannot run with that,
because it needs `tomllib`, which came with Python 3.11.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from claimcheck import workflow

SMK = Path(__file__).resolve().parents[1] / "claimcheck" / "workflow" / "claims.smk"


@pytest.fixture(scope="module")
def source() -> str:
    return SMK.read_text()


@pytest.fixture(scope="module")
def assignment(source: str) -> str:
    """The one line that sets `_PY`. The tests read it as text, because only Snakemake can run this file."""
    matches = [line.strip() for line in source.splitlines() if re.match(r"^_PY\s*=", line.strip())]
    assert len(matches) == 1, f"expected exactly one _PY assignment, got {matches}"
    return matches[0]


def test_claimcheck_py_is_consulted_at_all(assignment: str) -> None:
    assert "CLAIMCHECK_PY" in assignment


def test_claimcheck_py_beats_the_inherited_py_global(assignment: str) -> None:
    """A project cannot give up its `PY`, because that would change the command of every rule that uses it, and
    Snakemake would run them all again. So the variable has to win."""
    position_env = assignment.index("CLAIMCHECK_PY")
    position_global = assignment.index('globals().get("PY")')
    assert position_env < position_global, assignment


def test_the_py_global_is_still_honoured(assignment: str) -> None:
    """Projects that set `PY` rely on it."""
    assert 'globals().get("PY")' in assignment


def test_the_probe_remains_the_last_resort(assignment: str) -> None:
    """Without the two others, claimcheck looks for a Python that has the packages for its output formats."""
    assert "interpreter()" in assignment
    assert assignment.index("interpreter()") > assignment.index('globals().get("PY")')


def test_os_is_imported_under_the_underscore_convention(source: str) -> None:
    """The rules become part of the Snakefile of the project, and so does every name in them. The underscore keeps ours
    apart from the names of the project."""
    assert "import os as _os" in source
    assert not re.search(r"^import os$", source, flags=re.MULTILINE)


def test_the_running_python_is_taken_if_it_can_run_every_rule(monkeypatch):
    """No rule needs more than rdflib. A neighbour with more packages is no reason to leave the Python that the user
    started. The neighbours are there for one that lacks rdflib, and one of them may be too old for claimcheck."""
    monkeypatch.delenv("CLAIMCHECK_PY", raising=False)
    has = {
        sys.executable: {"tomllib", "rdflib"},
        "/old/python3.10": {"rdflib"},
        "/next/door/python": {"tomllib", "rdflib", "mlcroissant"},
    }
    monkeypatch.setattr(workflow, "can_import", lambda py, *modules: set(modules) <= has[py])
    monkeypatch.setattr(workflow, "_siblings", lambda: ["/old/python3.10", "/next/door/python"])
    assert workflow.interpreter() == sys.executable
    has[sys.executable] = {"tomllib"}
    assert workflow.interpreter() == "/next/door/python"


def test_the_python_that_the_user_names_is_not_judged(monkeypatch):
    monkeypatch.setenv("CLAIMCHECK_PY", "/my/python")
    monkeypatch.setattr(workflow, "can_import", lambda py, *modules: False)
    assert workflow.interpreter() == "/my/python"
