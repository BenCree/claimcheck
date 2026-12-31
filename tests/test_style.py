"""Lint, formatting and types, run by `pytest` so that one command checks everything.

A commit hook would not do: it can be skipped, and it does not run for a merge made on a web page.
No finding at all is allowed, so a new one cannot hide among old ones.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _run(tool: str, *args: str) -> subprocess.CompletedProcess:
    """Run a lint tool, if possible the one that is installed beside this Python.

    When pytest is started by its full path, the tools beside it are not on PATH, and looking there
    alone would say "not installed" for a tool that is there. If the tool really is missing the test
    fails, because a skipped check is easily taken for a passed one.
    CLAIMCHECK_ALLOW_MISSING_LINTERS=1 asks for the skip.
    """
    sibling = Path(sys.executable).parent / tool
    exe = str(sibling) if sibling.is_file() else (shutil.which(tool) or str(sibling))
    if not Path(exe).is_file():
        missing = f"{tool} is neither on PATH nor beside {sys.executable}, so nothing was checked"
        if os.environ.get("CLAIMCHECK_ALLOW_MISSING_LINTERS") == "1":
            pytest.skip(missing)
        pytest.fail(
            f'{missing}. pip install -e ".[dev]" brings it; to run the other tests '
            f"without it, set CLAIMCHECK_ALLOW_MISSING_LINTERS=1",
            pytrace=False,
        )
    return subprocess.run([exe, *args], capture_output=True, text=True, cwd=str(REPO))


def test_ruff_is_clean():
    r = _run("ruff", "check", ".", "--output-format", "concise")
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_code_is_formatted():
    """`ruff format .` does it. The layout is that of black, with lines of up to 119 characters."""
    r = _run("ruff", "format", "--check", ".")
    assert r.returncode == 0, r.stdout + r.stderr


def test_mypy_is_clean():
    """The settings are in `pyproject.toml`, so `mypy` typed by hand gives the same answer."""
    r = _run("mypy", "--no-color-output")
    assert r.returncode == 0, r.stdout[-2000:]


def test_the_style_gate_can_fail(tmp_path):
    """A linter that looks at nothing passes too, so here it gets a file with a mistake in it."""
    bad = tmp_path / "bad.py"
    bad.write_text("import os\n")  # an import that nobody uses, which is rule F401
    r = _run("ruff", "check", str(bad), "--select", "F", "--output-format", "concise")
    assert r.returncode != 0 and "F401" in r.stdout
