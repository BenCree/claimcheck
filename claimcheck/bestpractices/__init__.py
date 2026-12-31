"""Basic checks for molecular simulations, taken from the best-practice papers.

Every check reads files that your project already has, compares one kind of number with one limit, and says
where the limit comes from. Run them all on a project:

    python -m claimcheck.bestpractices --root my_project

There are four answers. `PASS` and `FAIL` mean that a number was found and compared. `UNTESTABLE` means that there
was no file that the check can judge, so nothing is known, and it never counts as a pass. `N/A` means that the
question does not apply to this project.

Each paper has its own module here, with a `PAPER` and a list of `CHECKS`. To add a check, write a function that
takes a `Context` and returns a `Result`, show it a file that passes and one that fails in its docstring, and add
it to the list.
"""

from __future__ import annotations

import fnmatch
import math
import os
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Final, Literal

from claimcheck._io import read_context
from claimcheck.exceptions import ProjectError, Unanswerable

__all__ = [
    "BEST_PRACTICE",
    "FAIL",
    "NA",
    "PASS",
    "UNTESTABLE",
    "Check",
    "Context",
    "Paper",
    "Result",
    "at_least",
    "at_most",
    "try_out",
]

PASS: Final = "PASS"
FAIL: Final = "FAIL"
UNTESTABLE: Final = "UNTESTABLE"
NA: Final = "N/A"

#: What a failed check is called among the warnings in `results/claims.json`.
BEST_PRACTICE = "best_practice"

Status = Literal["PASS", "FAIL", "UNTESTABLE", "N/A"]
Severity = Literal["must", "should", "consider"]


@dataclass(frozen=True)
class Paper:
    """The paper that a group of checks comes from."""

    slug: str
    title: str
    authors: str
    url: str
    scope: str
    doi: str = ""
    year: str = ""


@dataclass
class Result:
    """What one check found: the answer, a sentence about it, and the number or file it rests on."""

    status: Status
    detail: str
    evidence: str = ""

    def __post_init__(self) -> None:
        if self.status not in (PASS, FAIL, UNTESTABLE, NA):
            raise ValueError(f"bad status {self.status!r}")
        # "Does not apply" is the easiest way to make a checklist look good, so it has to say why.
        if self.status == NA and not self.detail:
            raise ValueError("N/A must carry a reason")


@dataclass
class Check:
    """One question about a project, and the function that answers it."""

    id: str
    question: str
    severity: Severity
    section: str
    fn: Callable[[Context], Result]
    #: The files that the check reads, in words, for people who want to provide them.
    measures: str = ""


@dataclass
class Context:
    """The project under test. A check only reads from it, it never writes."""

    root: Path = field(default_factory=Path.cwd)
    #: A check that would have to read a bigger file gives no answer.
    max_bytes: float = math.inf

    @cached_property
    def _files(self) -> list[tuple[str, str]]:
        """Every file of the project as (folder, name), in a fixed order. The project is walked once for all checks."""
        found = []
        for folder, subfolders, names in os.walk(self.root):
            # Hidden folders are caches of other tools (.git, .snakemake, .venv). This folder is the checks
            # themselves, which mention everything they look for.
            subfolders[:] = [
                name
                for name in sorted(subfolders)
                if not name.startswith(".")
                and name not in ("__pycache__", "node_modules", "site-packages")
                and Path(folder, name).resolve() != Path(__file__).resolve().parent
            ]
            found += [(folder, name) for name in sorted(names)]
        return found

    def find(self, *patterns: str) -> list[Path]:
        """The files whose name fits one of the patterns, in any folder. Upper and lower case count as the same.

        Examples
        --------
        >>> def has_overlap(project: Context) -> Result:
        ...     return Result(PASS if project.find("*overlap*.csv") else FAIL, "")
        >>> try_out(has_overlap, {"run/Overlap_1.csv": ""})
        'PASS'
        """
        paths = [
            Path(folder, name)
            for folder, name in self._files
            if any(fnmatch.fnmatchcase(name.lower(), pattern) for pattern in patterns)
        ]
        # A pipe, or a link that leads nowhere, is no file. In a folder that we may not enter, only this way of asking
        # gives an answer and no error.
        return [self.readable(path) for path in paths if os.path.isfile(path)]

    def readable(self, path: Path) -> Path:
        """The path itself, unless the file is bigger than `max_bytes`. Then the check that asks gives no answer:
        leaving out only that file could turn it into a wrong one."""
        if os.path.isfile(path) and path.stat().st_size > self.max_bytes:
            raise Unanswerable(f"{self.name(path)} is too big")
        return path

    def name(self, path: Path) -> str:
        """How to call a file in a message: its path inside the project.

        A name can hold bytes that are no text, for example after unpacking an old ZIP file. Nothing can print those,
        so they are spelled out. Two names must not become the same.
        """
        return path.relative_to(self.root).as_posix().encode(errors="backslashreplace").decode()

    @cached_property
    def declared(self) -> dict[str, Any]:
        """What `context.toml` says, or nothing if there is none that can be read."""
        try:
            return read_context(self.root)
        except ProjectError:
            return {}

    @property
    def results(self) -> Path:
        """The folder where a claimcheck project keeps its results."""
        return self.root / "results"

    def read(self, rel: str) -> str:
        """The text of one file, or nothing if it is not there, so that a check can answer `UNTESTABLE`."""
        path = self.root / rel
        return path.read_text(errors="replace") if path.exists() else ""

    def exists(self, rel: str) -> bool:
        """Whether the project has this file or folder."""
        return (self.root / rel).exists()

    def glob(self, pattern: str) -> list[Path]:
        """The paths that fit one pattern with folders in it, such as `data/*/state.csv`."""
        return sorted(self.root.glob(pattern))


#: One number that a check found, and the words that say where it stands.
Found = tuple[float, str]


def at_least(limit: float, found: Iterable[Found], what: str, missing: str) -> Result:
    """`PASS` if every number reaches the limit.

    Parameters
    ----------
    limit
        The lowest number that is still good.
    found
        The numbers, each with the place where it stands.
    what
        What the numbers are, for the message.
    missing
        What to say if there is no number at all: which file would make the question answerable.

    Examples
    --------
    >>> at_least(3, [(4, "edge 1"), (2, "edge 2")], "repeats", "no table").detail
    'repeats: 1 of 2 below 3, the worst is 2 (edge 2)'
    """
    return _compare(limit, list(found), what, missing, "below", lambda x: x >= limit, min)


def at_most(limit: float, found: Iterable[Found], what: str, missing: str) -> Result:
    """`PASS` if no number is above the limit. The parameters are those of `at_least`.

    Examples
    --------
    >>> at_most(1, [(0.2, "edge 1"), (0.9, "edge 2")], "standard error", "no table").detail
    'standard error: all 2 at most 1, the largest is 0.9 (edge 2)'
    """
    return _compare(limit, list(found), what, missing, "above", lambda x: x <= limit, max)


def _compare(
    limit: float,
    found: list[Found],
    what: str,
    missing: str,
    wrong_side: str,
    is_good: Callable[[float], bool],
    pick_worst: Callable,
) -> Result:
    """The common part of `at_least` and `at_most`."""
    if not found:
        return Result(UNTESTABLE, missing)
    # A value that is not a number (nan) is never good, and it must not hide behind the others.
    bad = [f for f in found if not is_good(f[0])]
    value, where = next((f for f in bad if f[0] != f[0]), None) or pick_worst(found, key=lambda f: f[0])
    if bad:
        return Result(
            FAIL, f"{what}: {len(bad)} of {len(found)} {wrong_side} {limit:g}, the worst is {value:.3g} ({where})"
        )
    words = "at least {:g}, the smallest" if pick_worst is min else "at most {:g}, the largest"
    return Result(PASS, f"{what}: all {len(found)} {words.format(limit)} is {value:.3g} ({where})")


def try_out(check: Callable[[Context], Result], files: dict[str, str]) -> str:
    """Run one check on a few small files, and say what it answers. The examples in the docstrings use it.

    Parameters
    ----------
    check
        The function of a check.
    files
        The text of each file, under its name.

    Examples
    --------
    >>> try_out(lambda project: Result(PASS if project.exists("a.csv") else FAIL, ""), {"a.csv": "x"})
    'PASS'
    """
    with tempfile.TemporaryDirectory() as folder:
        for name, text in files.items():
            path = Path(folder, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return check(Context(root=Path(folder))).status
