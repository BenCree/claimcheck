"""How the tests find Snakemake.

A Python that is started by its full path does not have the programs of its environment on PATH. Looking only on PATH
would then skip every test that runs a workflow, with the false reason that Snakemake is not installed.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys


def snakemake_cmd() -> list | None:
    """The start of a command that runs Snakemake here, or None when it is not installed."""
    exe = shutil.which("snakemake")
    if exe:
        return [exe]
    if importlib.util.find_spec("snakemake") is not None:
        return [sys.executable, "-m", "snakemake"]
    return None


def why_not() -> str:
    """The reason to give when a test is skipped. It names both places that were looked at."""
    return (
        "snakemake is neither on PATH nor importable by "
        f"{sys.executable} -- this is the only case in which these tests "
        f"may be skipped"
    )
