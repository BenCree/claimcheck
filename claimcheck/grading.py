"""May this number be quoted? What Snakemake's record says about how each file was made.

`claimcheck.relate` says whether a claim holds, and nothing about the file behind it. A number from a script that
nobody can find again is worth little. So this module gives each file one of five grades:

    NONE        Snakemake has no record of a run that made the file
    DECLARED    a rule should have made it, but the run was interrupted, or the file is gone
    EXECUTED    a rule made it, in a run that finished
    REPRODUCED  a new run in a copy of the project gave the same bytes, but an input has changed since the first run
    VERIFIED    a new run gave the same bytes, and the inputs are still those of the first run

A file may be quoted from EXECUTED on, as long as its record still fits. The record no longer fits if an input has
changed since the run, if the file is newer than the run, or if a new run gave other bytes.

Snakemake keeps the record in the folder `.snakemake/metadata`: for every output the rule, the command, the times, and
the sha256 (a fingerprint of the content) of each input up to 1 MB. This module reads it and never writes one of its
own, because two records could disagree. `tests/test_dependencies.py` fails if a function looks as if it did. The
output itself has no sha256 there, so an edit shows only in the time of the file. `--reproduce` settles such a doubt.

    python -m claimcheck.grading my_project               # grade the results and the declared tables
    python -m claimcheck.grading my_project --check       # the same, with exit status 1 if one may not be quoted
    python -m claimcheck.grading my_project --reproduce   # make the files again in a copy first, and compare
    python -m claimcheck.grading my_project --vanished    # which files did a rule make that are gone now?
    python -m claimcheck.grading my_project --crashed     # which logs tell of a crash?
    python -m claimcheck.grading my_project --origins     # does a rule make every table that is declared "computed"?
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claimcheck._io import command, read_context
from claimcheck.exceptions import ReproduceError
from claimcheck.workflow import declaration_digest, verdict_digest

__all__ = [
    "GRADES",
    "QUOTABLE_FROM",
    "Grade",
    "ReproduceError",
    "check_origins",
    "crashed",
    "digest",
    "grade",
    "grade_all",
    "quotable",
    "recorded_outputs",
    "report",
    "reproduce",
    "run_record",
    "targets",
    "unfinished",
    "vanished",
]

#: From the weakest to the strongest. A grade says how much is known about a file, not how good the file is.
GRADES: tuple[str, ...] = ("NONE", "DECLARED", "EXECUTED", "REPRODUCED", "VERIFIED")

#: The weakest grade that may be quoted.
QUOTABLE_FROM = "EXECUTED"

#: The folder of a project in which Snakemake keeps its records.
STORE = ".snakemake"

#: A file may be this many seconds newer than the end of its run, because file systems round times differently.
MTIME_SLACK = 1.0


@dataclass(frozen=True)
class Grade:
    """The grade of one file, and the reasons for it.

    Examples
    --------
    >>> Grade("results/claims.json", "EXECUTED").quotable
    True
    >>> Grade("results/claims.json", "EXECUTED", stale=True).quotable
    False
    """

    #: The path inside the project, or the absolute path of a file outside it.
    path: str
    grade: str
    rule: str | None = None
    #: The digest of the file as it is on the disk now.
    sha256: str | None = None
    #: The reasons in words.
    why: str = ""
    #: The record no longer fits the file. Then it may not be quoted, whatever the grade is.
    stale: bool = False
    #: The inputs that changed since the run.
    changed_inputs: tuple[str, ...] = ()
    #: The command, the environment and the times of the run, as Snakemake recorded them.
    extra: dict = field(default_factory=dict)

    @property
    def quotable(self) -> bool:
        """Whether the file may be quoted: at least EXECUTED, and with a record that still fits."""
        return GRADES.index(self.grade) >= GRADES.index(QUOTABLE_FROM) and not self.stale

    def render(self) -> str:
        """What the command prints about this file."""
        head = "QUOTABLE  " if self.quotable else "REFUSED   "
        out = [f"{head}{self.path}", f"            grade: {self.grade}{'  (stale)' if self.stale else ''}"]
        if self.rule:
            out.append(f"            rule:  {self.rule}")
        out.append(f"            {self.why}")
        return "\n".join(out)


def digest(path: Path | str) -> str | None:
    """The sha256 of a file, or None if there is no file.

    A folder gives None too. A rule may declare one as its output, so that is not an error.
    """
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- Reading Snakemake's record. Nothing here writes to it. ----


def _record_path(store_dir: Path, key: str) -> Path:
    """Where Snakemake files the record of the output `key`.

    The name of the record is the path of the output, written in base64. If that is too long for one name, it is cut
    into folders that start with `@` and a file. This repeats `_record_path` in `snakemake/persistence/file.py`,
    because claimcheck has to work where Snakemake is not installed.
    """
    # The longest name that this file system allows, or 255, which is the usual limit, if it does not say.
    try:
        max_len = os.pathconf(str(store_dir), "PC_NAME_MAX") if os.name == "posix" else 255
    except (OSError, ValueError, AttributeError):
        max_len = 255
    if not max_len:
        max_len = 255
    b64 = base64.urlsafe_b64encode(key.encode()).decode()
    # One character less for each piece leaves room for the `@`.
    n = max(max_len - 1, 1)
    parts = [b64[i : i + n] for i in range(0, len(b64), n)]
    parts = ["@" + s for s in parts[:-1]] + [parts[-1]]
    return store_dir.joinpath(*parts)


def _place(root: Path, path: Path) -> Path:
    """The full path of a file, with the links in it resolved unless they lead out of the project.

    `results/` can be a link to a larger disk. The rules still call a file in it `results/...`, so its place is there.
    """
    top = root.resolve()
    real = (top / path).resolve()
    here = Path(os.path.abspath(top / path))
    return here if here.is_relative_to(top) and not real.is_relative_to(top) else real


def _keys(root: Path, path: Path) -> list[str]:
    """The names under which Snakemake may have filed this output.

    It takes the path as the rule declares it, which can be relative to the project or absolute.
    """
    full, top = _place(root, path), root.resolve()
    return [full.relative_to(top).as_posix(), str(full)] if full.is_relative_to(top) else [str(full)]


def _read_record(record: Path) -> dict | None:
    """What is in one record. One that is cut off or damaged counts as none, as it does for Snakemake itself."""
    try:
        rec = json.loads(record.read_text())
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec else None


def run_record(root: Path | str, path: Path | str) -> dict | None:
    """What Snakemake wrote down about the run that made a file.

    Parameters
    ----------
    root
        The folder of the project.
    path
        The file, relative to `root` or absolute.

    Returns
    -------
    dict or None
        The record, with the keys `rule`, `input`, `input_checksums`, `shellcmd`, `starttime`, `endtime` and more. None
        if there is no record of this file.
    """
    root, p = Path(root), Path(path)
    p = p if p.is_absolute() else root / p
    store = root / STORE / "metadata"
    if not store.is_dir():
        return None
    for key in _keys(root, p):
        if rec := _read_record(_record_path(store, key)):
            return rec
    return None


def unfinished(root: Path | str, path: Path | str) -> bool:
    """Whether a run started to make this file and did not finish.

    Snakemake sets a marker for each output when a job starts, and removes it when the job is done. A marker that is
    still there means that the run died, or that it is going on right now. Older versions wrote `incomplete` into the
    record instead, so both are checked.
    """
    root, p = Path(root), Path(path)
    p = p if p.is_absolute() else root / p
    store = root / STORE / "incomplete"
    if store.is_dir():
        for key in _keys(root, p):
            if _record_path(store, key).is_file():
                return True
    rec = run_record(root, p)
    return bool(rec and rec.get("incomplete"))


def _moved_inputs(root: Path, rec: dict, seen: frozenset[str] = frozenset()) -> list[str]:
    """The inputs of a run that have changed or vanished since.

    Snakemake keeps a sha256 of every input up to 1 MB (its option `--max-checksum-file-size`). A larger input has
    none, so only its time can tell: it must not be newer than the run. An input that is a folder is not checked at
    all, as long as it is there.

    An input that is gone counts as changed, unless a rule had made it. Snakemake deletes files that are marked as
    `temp()` after use, so the question passes on to the files that such an input was made from. `seen` holds the names
    on the way there, so that records that point at each other come to an end.
    """
    sums = rec.get("input_checksums") or {}
    moved: set[str] = set()
    for name in {*sums, *(rec.get("input") or [])} - seen:
        q = root / name  # an absolute `name` replaces `root`
        # Most edits to the declaration, such as a new note, change nothing that the run read.
        if q.name == "context.toml" and _read_the_same_fields(root, rec):
            continue
        made = None if q.exists() else run_record(root, q)
        if made:
            moved.update(_moved_inputs(root, made, seen | {name}))
        elif sums.get(name):
            # Snakemake writes `sha256:` in front of the digest. Older versions did not.
            if digest(q) != str(sums[name]).split(":", 1)[-1]:
                moved.add(name)
        elif not q.exists() or _edited_after(q, rec) is not None:
            moved.add(name)
    return sorted(moved)


def _read_the_same_fields(root: Path, rec: dict) -> bool:
    """Whether the fields of `context.toml` that the run read are still the same.

    The rules in `claims.smk` record a digest of those fields as a parameter, and Snakemake does not run them again for
    an edit to another field. Their output must not count as stale here, or the user would be told to run a rule that
    Snakemake then refuses to run.
    """
    if not (root / "context.toml").is_file():
        return False
    return any(d in str(rec.get("params")) for d in (verdict_digest(root), declaration_digest(root)))


def _edited_after(path: Path, rec: dict) -> float | None:
    """By how many seconds the file is newer than the run in `rec`, or None if that is at most `MTIME_SLACK`.

    Snakemake records the time of the output as the end of the run, so the two agree until somebody touches the file.
    The answer is None too if the record has no end, or if there is no such file.
    """
    end = rec.get("endtime")
    if not isinstance(end, int | float) or not path.is_file():
        return None
    drift = path.stat().st_mtime - float(end)
    return drift if drift > MTIME_SLACK else None


# ---- The grade of a file ----

#: Files that the shared rules in `claimcheck/workflow/claims.smk` write beside their outputs. The rules do not declare
#: them, because a project may have its own rule for one of them, and Snakemake refuses two rules for one file. So
#: these files have no record of their own. This says whose record counts for each: the outputs of the rules that write
#: it, and the command that has to stand in the record.
_SHARED_SIDE_EFFECTS: dict[str, tuple[tuple[str, str], ...]] = {
    "results/dashboard.html": (
        ("results/graph.ttl", "claimcheck.dashboard"),
        ("results/belief.json", "claimcheck.dashboard"),
        ("results/claims.json", "claimcheck.dashboard"),
    ),
    "results/proposals.json": (
        ("results/belief.json", "claimcheck.propose"),
        ("results/claims.json", "claimcheck.propose"),
    ),
    "results/proposals.md": (
        ("results/belief.json", "claimcheck.propose"),
        ("results/claims.json", "claimcheck.propose"),
    ),
}


def _side_effect_record(root: Path, rel: str) -> dict | None:
    """The record of the shared rule that wrote `rel` last, or None if none did."""
    candidates = _SHARED_SIDE_EFFECTS.get(rel)
    if not candidates:
        return None
    store = root / STORE / "metadata"
    if not store.is_dir():
        return None
    best_rec: dict | None = None
    best_end = -1.0
    for primary_rel, marker in candidates:
        primary_path = root / primary_rel
        # Only a run that finished counts, and only if its command calls the module that writes the file.
        if not primary_path.is_file() or unfinished(root, primary_path):
            continue
        rec = run_record(root, primary_path)
        if not rec or marker not in str(rec.get("shellcmd") or ""):
            continue
        # The file came after the declared output, so the recorded end is too early for it. Snakemake writes the
        # record last, so the time of the record will do.
        meta_mtime = 0.0
        for key in _keys(root, primary_path):
            mf = _record_path(store, key)
            if mf.is_file():
                meta_mtime = max(meta_mtime, mf.stat().st_mtime)
        rec_end = float(rec["endtime"]) if isinstance(rec.get("endtime"), int | float) else 0.0
        eff_end = max(rec_end, meta_mtime)
        if eff_end > best_end:
            best_end = eff_end
            best_rec = dict(rec)
            if eff_end > 0.0:
                best_rec["endtime"] = eff_end
    return best_rec


def _manual_note(root: Path, rel: str) -> str:
    """A sentence about a file that no rule made, if `context.toml` declares it as manual."""
    for d in _context(root).get("datasets", []):
        if rel in [str(f) for f in d.get("files", [])] and d.get("origin") == "manual":
            return (
                f" It is declared in context.toml as the manual dataset "
                f"{d['id']!r}, whose evidence is the pinned sha256 that "
                f"`claimcheck.datasets` checks on every load."
            )
    return ""


def _name(root: Path, path: Path) -> str:
    """What a file is called here: its path inside the project, or the whole path if it is outside."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _record_that_counts(root: Path, path: Path) -> tuple[dict | None, bool]:
    """The record of the run that should have made a file, and whether that run is still marked as unfinished."""
    # A rule declares either the file itself or, with `directory()`, a folder around it.
    declared = next(
        (d for d in (path, *path.parents) if root in d.parents and (run_record(root, d) or unfinished(root, d))), path
    )
    rec, started = run_record(root, declared), unfinished(root, declared)
    # What a shared rule wrote beside its output has no record of its own.
    if rec is None and not started:
        rec = _side_effect_record(root, _name(root, path))
    return rec, started


def _why_inputs_moved(moved: list[str]) -> str:
    """The first sign that a record no longer fits: some inputs have changed. Empty if none has."""
    if not moved:
        return ""
    return (
        f"{len(moved)} recorded input(s) changed or vanished since the run "
        f"({', '.join(moved[:3])}{', …' if len(moved) > 3 else ''}), "
        f"so these bytes were not computed from the data now present. Re-run "
        f"the rule."
    )


def _declared_output(root: Path, path: Path) -> str | None:
    """The output of a rule that a file belongs to, by the name that the rule gives it: the file itself, or a folder
    around it. None if no rule declares one.
    """
    names = (name for p in (path, *path.parents) for name in _keys(root, p))
    return next((name for name in names if _read_record(_record_path(root / STORE / "metadata", name))), None)


def _why_newer(target: str | None, drift: float | None) -> str:
    """The second sign: the file is `drift` seconds newer than its run. Empty if it is not.

    `target` is what to ask Snakemake for to get the file made again.
    """
    if drift is None:
        return ""
    return (
        f"The file is {drift:,.1f} s newer than the endtime of its run, so somebody may have changed it. "
        f"Make it again with `snakemake -c1 --force {shlex.quote(str(target))}`, or use `--reproduce` to compare."
    )


def grade(root: Path | str, path: Path | str, *, reproduced: bool | None = None) -> Grade:
    """Grade one file by the record of the run that made it. Nothing is run here.

    Parameters
    ----------
    root
        The folder of the project.
    path
        The file, relative to `root` or absolute.
    reproduced
        What `reproduce` found: True if a new run gave the same bytes, False if it gave others, and None if there was
        no new run.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     _ = Path(folder, "typed_in.csv").write_text("a,b\\n1,2\\n")
    ...     grade(folder, "typed_in.csv").grade
    'NONE'
    """
    root = Path(root).resolve()
    p = _place(root, Path(path))
    rel, sha = _name(root, p), digest(p)
    rec, started = _record_that_counts(root, p)

    if rec is None and not started:
        return Grade(
            rel,
            "NONE",
            None,
            sha,
            f"{'on disk' if p.exists() else 'not on disk'}, and Snakemake has no record of a run that made it."
            + (
                _manual_note(root, rel)
                or f" If a rule makes it, run `snakemake -c1 --force {shlex.quote(rel)}`. If none does, write one."
            ),
        )
    # What every grade from here on carries.
    rec = rec or {}
    rule = rec.get("rule")
    moved = _moved_inputs(root, rec)
    extra = {
        k: rec.get(k)
        for k in ("shellcmd", "conda_env", "software_stack_hash", "starttime", "endtime")
        if rec.get(k) is not None
    }
    common: dict[str, Any] = {"rule": rule, "sha256": sha, "changed_inputs": tuple(moved), "extra": extra}

    # A run that did not finish, or a file that is gone: there is no result to speak of.
    if started:
        why = f"rule {rule or '?'} started and did not finish, so the file may be incomplete. Run it again."
        return Grade(rel, "DECLARED", stale=True, why=why, **common)
    if not p.is_file():
        why = f"rule {rule!r} made this file, and it is gone. Run the rule again."
        return Grade(rel, "DECLARED", stale=True, why=why, **common)

    # Two signs that the record no longer fits: an input has changed, or the file is newer than its run.
    drift = _edited_after(p, rec)
    # What the shared rules write beside their outputs has no record, so there the rule is what to ask for.
    moved_why, drift_why = _why_inputs_moved(moved), _why_newer(_declared_output(root, p) or rule, drift)

    # Without a new run, or with one that gave other bytes, EXECUTED is as far as it goes.
    if not reproduced:
        why = (
            f"produced by a completed run of rule {rule!r}; not re-run and compared."
            if reproduced is None
            else f"rule {rule!r} was re-run in a copy and did not write these bytes again, "
            f"so the recipe does not determine the file."
        )
        tail = " ".join(x for x in (moved_why, drift_why) if x)
        return Grade(rel, "EXECUTED", stale=bool(tail) or reproduced is False, why=f"{why} {tail}".strip(), **common)

    # The new run gave the same bytes, so it does not matter whether somebody touched the file. A changed input still
    # matters: the bytes belong to data that is no longer there.
    if moved:
        why = f"re-ran to the same bytes under rule {rule!r}, but {moved_why}"
        return Grade(rel, "REPRODUCED", stale=True, why=why, **common)
    why = f"re-ran to the same bytes under rule {rule!r} with every recorded input unchanged."
    return Grade(rel, "VERIFIED", stale=False, why=why, **common)


def _context(root: Path) -> dict:
    """What `context.toml` declares, or nothing if there is none.

    The functions here can grade any Snakemake project. Only the command insists on a `context.toml`. One that is there
    and cannot be read is an error. Otherwise fewer files would be graded and nobody would know.
    """
    return read_context(root) if (Path(root) / "context.toml").is_file() else {}


def targets(root: Path | str) -> list[Path]:
    """The files of a project that are worth grading: all results, and every table that a dataset names.

    Only files that are there are listed. The paths are absolute, so they can go straight into the other functions
    here.
    """
    root = Path(root).resolve()
    ctx = _context(root)
    out: list[Path] = []
    results = root / ctx.get("project", {}).get("results", "results")
    if results.is_dir():
        # Snakemake leaves this file in a folder that a rule declares as its output. It is not a result.
        out += [p for p in results.rglob("*") if p.is_file() and p.name != ".snakemake_timestamp"]
    for d in ctx.get("datasets", []):
        out += [root / f for f in d.get("files", []) if (root / f).is_file()]
    return sorted({_place(root, p) for p in out})


def recorded_outputs(root: Path | str) -> list[str]:
    """Every output that Snakemake has a record of, whether the file is still there or not.

    The names of the records are the paths of the outputs in base64, so there is nothing to look up: this undoes what
    `_record_path` did.
    """
    root = Path(root).resolve()
    store = root / STORE / "metadata"
    if not store.is_dir():
        return []
    keys: list[str] = []
    for f in store.rglob("*"):
        if not f.is_file():
            continue
        # A long path was cut into folders that start with `@`. Anything else in a folder is not a record.
        parts = list(f.relative_to(store).parts)
        if any(not p.startswith("@") for p in parts[:-1]):
            continue
        b64 = "".join(p.lstrip("@") for p in parts)
        try:
            keys.append(base64.urlsafe_b64decode(b64.encode()).decode())
        except (ValueError, UnicodeDecodeError):
            # Not a record either. A path that is guessed here would later be reported as a file that was lost.
            continue
    return sorted(set(keys))


# ---- Trouble in the logs ----

#: Words that a log has when a program crashed. A line with one of them fails the check.
CRASH_FATAL: tuple[str, ...] = (
    r"\btraceback\b",
    r"segmentation fault",
    r"\bcore dumped\b",
    r"died with signal",
    r"\bsigsegv\b",
    r"\bsigkill\b",
    r"\bsigbus\b",
    r"out of memory",
    r"\boom-?kill",
    r"no space left",
    r"cuda_error",
    r"\bkilled\b",
)

#: These can be harmless. Lines with them are shown, but they do not fail the check. The `\b` asks for whole words, or
#: `nan` would also be found in `nanmedian`.
CRASH_SUSPECT: tuple[str, ...] = (
    r"\berror\b",
    r"\bexception\b",
    r"\bfailed\b",
    r"\bfailure\b",
    r"\bnan\b",
    r"not converged",
    r"\btimed? ?out\b",
)

#: A line with one of these is skipped, because healthy logs contain them: a count of zero errors, a setting such as
#: `ewald_error_tolerance`, and the words `[falsified]` and `not evidence`, which claimcheck prints itself. A line that
#: also has one of the words for a crash is not skipped.
CRASH_EXEMPT: tuple[str, ...] = (
    r"\b0 errors?\b",
    r"\bno errors?\b",
    r"errors?\s*[:=]\s*0",
    r"failed\D{0,3}\s*[:=]\s*0",
    r"\b0 failed\b",
    r"\bnot evidence\b",
    r"\[falsified\]",
    r'"error":\s*null',
    r"error_tolerance",
    r"\bewald\b",
    r"standard_?error",
    r"\bstderr\b",
)

_FATAL = re.compile("|".join(CRASH_FATAL), re.I)
_SUSPECT = re.compile("|".join(CRASH_SUSPECT), re.I)
_EXEMPT = re.compile("|".join(CRASH_EXEMPT), re.I)

#: Numbers and paths. Without them, a warning that comes 800 times is one message with a count of 800.
_NOISE = re.compile(r"\d+|/\S+")


def _logs(root: Path) -> dict[str, str]:
    """Every log that Snakemake recorded, with the name of the rule that wrote it."""
    logs: dict[str, str] = {}
    store = root / STORE / "metadata"
    if not store.is_dir():
        return logs
    for rec_path in store.rglob("*"):
        if not rec_path.is_file():
            continue
        rec = _read_record(rec_path) or {}
        for rel in rec.get("log") or []:
            logs.setdefault(rel, rec.get("rule", ""))
    return logs


def logs_scanned(root: Path | str) -> list[str]:
    """The logs that Snakemake recorded and that are still there. `crashed` reads all of these."""
    root = Path(root)
    return sorted(rel for rel in _logs(root) if (root / rel).is_file())


def _bad_lines(text: str) -> list[dict]:
    """The lines of a log that sound bad, with a count for each. A crash comes first, then what is frequent."""
    distinct: dict[str, dict] = {}
    for n, line in enumerate(text.splitlines(), 1):
        fatal = bool(_FATAL.search(line))
        if not fatal and (_EXEMPT.search(line) or not _SUSPECT.search(line)):
            continue
        # Lines that differ only in numbers or paths are one message.
        key = _NOISE.sub("#", line.strip())[:160]
        d = distinct.setdefault(key, {"first_line": n, "count": 0, "fatal": fatal, "text": line.strip()[:200]})
        d["count"] += 1
        d["fatal"] = d["fatal"] or fatal
    return sorted(distinct.values(), key=lambda d: (not d["fatal"], -d["count"]))


def crashed(root: Path | str) -> list[dict]:
    """The logs that report trouble, even if their rule ended well.

    Snakemake is content when a command returns 0 and its outputs exist. A program that notes its failures in a table
    and goes on passes that test. Its log tells more, and Snakemake recorded where the log is.

    Parameters
    ----------
    root
        The folder of the project.

    Returns
    -------
    list of dict
        One for each log with trouble, the worst first. `fatal` and `suspect` count the lines that mean a crash and
        those that may be harmless. `distinct` counts the different messages, and `messages` holds up to four of them,
        with the crashes and the frequent ones first.
    """
    root = Path(root)
    out = []
    for rel, rule in _logs(root).items():
        log = root / rel
        msgs = _bad_lines(log.read_text(errors="replace")) if log.is_file() else []
        if msgs:
            out.append(
                {
                    "log": rel,
                    "rule": rule,
                    "fatal": sum(m["count"] for m in msgs if m["fatal"]),
                    "suspect": sum(m["count"] for m in msgs if not m["fatal"]),
                    "distinct": len(msgs),
                    "messages": msgs[:4],
                }
            )
    return sorted(out, key=lambda d: (-d["fatal"], -d["suspect"], d["log"]))


def vanished(root: Path | str) -> list[dict]:
    """The files that a rule made and that are gone.

    `targets` looks at the disk, so a file that is gone is not in its list, and git does not help if the results are
    ignored there. Only the record still knows what was made. A file that a rule of the project marks as
    `temp("...")` is left out, because Snakemake deletes it on purpose.

    Parameters
    ----------
    root
        The folder of the project.

    Returns
    -------
    list of dict
        For each file its `path`, the `rule` and the times of the run that made it, the first 60 characters of the
        `recipe`, and the command that would `regenerate` it.
    """
    root = Path(root).resolve()
    own, _shared = _rule_files(root)
    temporary = {name for f in own for name in re.findall(r"""\btemp\(\s*["']([^"']+)["']""", _text(f))}
    out = []
    for key in recorded_outputs(root):
        p = Path(key) if Path(key).is_absolute() else root / key
        if p.exists() or _produces(key, temporary):
            continue
        rec = run_record(root, p) or {}
        out.append(
            {
                "path": key,
                "rule": rec.get("rule"),
                "starttime": rec.get("starttime"),
                "endtime": rec.get("endtime"),
                # Snakemake calls it `code`, but it is the text of the recipe and not a digest.
                "recipe": (rec.get("code") or "").strip()[:60] or None,
                "regenerate": f"snakemake -c1 {shlex.quote(key)}" if rec.get("rule") else None,
            }
        )
    return out


def grade_all(
    root: Path | str,
    paths: Iterable[Path | str] | None = None,
    *,
    reproduced: dict[str, bool] | Iterable[str] = (),
) -> dict[str, Grade]:
    """The grade of several files, each under its path inside the project.

    Parameters
    ----------
    root
        The folder of the project.
    paths
        The files to grade, or None for all of `targets`.
    reproduced
        What `reproduce` returned, or a list with only the files that came back the same.
    """
    root = Path(root).resolve()
    todo = [Path(p) for p in paths] if paths is not None else targets(root)
    done = dict(reproduced) if isinstance(reproduced, dict) else dict.fromkeys(reproduced, True)
    out: dict[str, Grade] = {}
    for p in todo:
        q = _place(root, p)
        rel = _name(root, q)
        out[rel] = grade(root, q, reproduced=done.get(rel, done.get(str(p))))
    return out


def quotable(
    root: Path | str,
    paths: Iterable[Path | str] | None = None,
    *,
    reproduced: dict[str, bool] | Iterable[str] = (),
) -> dict[str, Grade]:
    """The files that may be quoted, with their grades. The parameters are those of `grade_all`."""
    return {k: v for k, v in grade_all(root, paths, reproduced=reproduced).items() if v.quotable}


#: The graph of a project's results. `claimcheck.corpus` joins those of many projects.
GRAPH_TTL = "results/graph.ttl"


def in_the_system(root: Path | str) -> dict:
    """Whether the project has its graph, so that its results can be found among those of other projects.

    A result can be quotable without it. Then it is known in this folder only.
    """
    root = Path(root)
    p = root / GRAPH_TTL
    return {
        "path": str(p.resolve()),
        "exists": p.is_file(),
        "why": (
            "the project has its graph"
            if p.is_file()
            else f"NOT IN THE SYSTEM: there is no {p.resolve()}. You need it only to join these verdicts with those "
            f"of other projects (`claimcheck.corpus`). The rule `graph` of claimcheck makes it: "
            f"`snakemake -c1 {GRAPH_TTL}`."
        ),
    }


def _counts(graded: dict[str, Grade]) -> dict[str, int]:
    """How many files have each grade."""
    out: dict[str, int] = {}
    for g in graded.values():
        out[g.grade] = out.get(g.grade, 0) + 1
    return out


def report(
    root: Path | str,
    paths: Iterable[Path | str] | None = None,
    *,
    reproduced: dict[str, bool] | Iterable[str] = (),
) -> dict:
    """All grades and their reasons, ready to be written as JSON. The parameters are those of `grade_all`.

    Returns
    -------
    dict
        The number of files and of quotable ones, the number `by_grade`, and one entry for each file in `grades`.
        `in_the_system` says whether the project has its graph, and nothing about whether its files may be quoted.
    """
    graded = grade_all(root, paths, reproduced=reproduced)
    graph = in_the_system(root)
    return {
        "root": str(Path(root).resolve()),
        "files": len(graded),
        "quotable": sum(1 for g in graded.values() if g.quotable),
        "graph_ttl": graph,
        "in_the_system": graph["exists"],
        "by_grade": dict(sorted(_counts(graded).items())),
        "grades": {
            k: {
                "grade": v.grade,
                "rule": v.rule,
                "sha256": v.sha256,
                "quotable": v.quotable,
                "stale": v.stale,
                "changed_inputs": list(v.changed_inputs),
                "why": v.why,
                **v.extra,
            }
            for k, v in sorted(graded.items())
        },
    }


# ---- Making the files again ----


def _snakemake_cmd() -> list[str] | None:
    """The start of a command that runs Snakemake, or None if it is not installed.

    If Python was started by its full path, the programs beside it may not be on the PATH. So a missing `snakemake`
    command says little, and the module is looked for as well.
    """
    exe = shutil.which("snakemake")
    if exe:
        return [exe]
    try:
        import importlib.util

        if importlib.util.find_spec("snakemake") is not None:
            return [sys.executable, "-m", "snakemake"]
    except (ImportError, ValueError):
        pass
    return None


def reproduce(
    root: Path | str, paths: Iterable[Path | str] | None = None, *, cores: int = 1, timeout: float = 1800
) -> dict[str, bool]:
    """Make files again in a copy of the project, and compare them with the ones that are there.

    The project itself is not touched, unless a rule writes to an absolute path or through a link that leads out of the
    copy. In the copy the files are deleted first, or Snakemake would compare times and find that there is nothing to
    do. Its record is left out too, so the new run knows nothing of the old one. Outputs that you do not ask for stay
    in the copy and serve as inputs, so to test a whole chain, name all of its files.

    Parameters
    ----------
    root
        The folder of the project.
    paths
        The files to make again, or None for all of `targets`. A file without a record of its own is skipped, also if
        it lies in a folder that a rule declares as its output.
    cores
        The number of cores for Snakemake.
    timeout
        The number of seconds after which the run is given up.

    Returns
    -------
    dict of str to bool
        For each file that was not skipped, whether its bytes came back the same. `grade_all` takes this as
        `reproduced`.

    Raises
    ------
    ReproduceError
        If Snakemake is not installed, or if it failed and no file came back the same.
    subprocess.TimeoutExpired
        If the run takes longer than `timeout`.
    """
    root = Path(root)
    sm = _snakemake_cmd()
    if sm is None:
        raise ReproduceError(
            "snakemake is neither on PATH nor importable by "
            f"{sys.executable}, so nothing can be re-run. The grades stop at "
            f"EXECUTED, which is a fact about this machine, not about the data."
        )
    todo = [Path(p) for p in paths] if paths is not None else targets(root)
    rels = []
    for p in todo:
        q = (p if p.is_absolute() else root / p).resolve()
        try:
            rel = q.relative_to(root.resolve()).as_posix()
        except ValueError:
            continue  # a file outside the project, or behind a link that leads there, is not ours to make
        # Snakemake gives up the whole run if one of the files has no rule, so ask only for files that a rule made.
        if run_record(root, q) is not None:
            rels.append(rel)
    if not rels:
        return {}

    # Run in a copy, without the files in question and without the memory of earlier runs.
    with tempfile.TemporaryDirectory(prefix="claimcheck-reproduce-") as tmp:
        work = Path(tmp) / root.resolve().name
        shutil.copytree(
            root, work, symlinks=True, ignore=shutil.ignore_patterns(STORE, "__pycache__", ".git", ".pytest_cache")
        )
        for rel in rels:
            (work / rel).unlink(missing_ok=True)
        r = subprocess.run(
            [*sm, "-c", str(cores), *rels], cwd=str(work), capture_output=True, text=True, timeout=timeout
        )
        out = {}
        for rel in rels:
            before, after = digest(root / rel), digest(work / rel)
            out[rel] = before is not None and before == after
        if not any(out.values()) and r.returncode != 0:
            raise ReproduceError(
                f"snakemake exited {r.returncode} in the copy and reproduced "
                f"nothing, so this says nothing about the data:\n"
                f"{(r.stderr or r.stdout)[-1200:]}"
            )
        return out


# ---- Does a rule make what is declared as computed? ----


def check_origins(root: Path | str) -> list[dict]:
    """Compare the `origin` of every declared file with the rules of the workflow.

    `context.toml` says of each dataset whether a rule computed it or a person put it there (`manual`), and either can
    be wrong. If no rule makes a computed file, its recipe is lost. If a rule writes a manual file, then its pinned
    sha256 is that of an output, and the next run changes the data under a claim.

    The usual advice is to show it by the folder, with raw data in `data/` and everything that was computed in
    `results/` (Wilson et al., Good enough practices in scientific computing, PLOS Comput Biol 13(6): e1005510, 2017).
    Here the declaration says it, so nobody has to move files.

    Parameters
    ----------
    root
        The folder of the project.

    Returns
    -------
    list of dict
        One for each declared file. `ok` says whether the declaration fits, and `why` what is wrong if it does not.
    """
    root = Path(root).resolve()
    own, shared = _rule_outputs(root)
    out = []
    for d in _context(root).get("datasets", []):
        origin = d.get("origin")
        for f in d.get("files", []):
            rel = str(f)
            # The project's own rules have to name the whole path. A shared rule often starts it with a variable, so
            # there the end of the path can be enough.
            has_rule = _produces(rel, own) or _produces(rel, shared, tail_match=True)
            if origin == "computed":
                ok = has_rule
                why = "" if ok else "declared computed but no rule declares it as an output: the recipe is gone"
            elif origin == "manual":
                ok = not has_rule
                why = (
                    ""
                    if ok
                    else "declared manual but a rule writes it: its pinned sha256 describes an output, not a source"
                )
            else:
                ok, why = False, f"origin {origin!r} is neither computed nor manual"
            out.append(
                {
                    "dataset": d.get("id"),
                    "file": rel,
                    "origin": origin,
                    "level": d.get("level"),
                    "has_rule": has_rule,
                    "ok": ok,
                    "why": why,
                }
            )
    return out


def _text(path: Path) -> str:
    """The text of a Snakemake file, or nothing if it cannot be read."""
    try:
        return path.read_text()
    except (OSError, UnicodeDecodeError):
        return ""


def _outputs_in(path: Path) -> set[str]:
    """The paths in quotes in the `output:` blocks of one Snakemake file.

    A block starts with `output:` and what follows on that line, and ends at the first line that is not indented
    further. So a path in the `shell:` command after it is not taken for an output. Paths without a `/` are left out.
    A wildcard such as `{name}` stays in the path, and `_produces` knows what to do with it.
    """
    out: set[str] = set()
    lines = _text(path).splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)output:(.*)$", line)
        if not m:
            continue
        block = [m.group(2)]
        for nxt in lines[i + 1 :]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= len(m.group(1)):
                break
            block.append(nxt)
        for part in block:
            out |= set(re.findall(r'"([^"]+)"', part))
            out |= set(re.findall(r"'([^']+)'", part))
    return {o for o in out if "/" in o}


def _produces(declared: str, outputs: set[str], tail_match: bool = False) -> bool:
    """Whether one of the `outputs` is the file `declared`.

    A wildcard such as `{name}` stands for a part of the path without a `/`. Snakemake would let it stand for more, but
    then `data/{name}.csv` would fit every table below `data/`, and this check could hardly fail.

    With `tail_match` the output may have more folders in front, such as a variable that holds the project.

    Examples
    --------
    >>> _produces("data/run_7.csv", {"data/run_{number}.csv"}), _produces("data/old/run_7.csv", {"data/{name}.csv"})
    (True, False)
    >>> _produces("data/run_7.csv", {"{project}/data/run_{number}.csv"}, tail_match=True)
    True
    """
    for o in outputs:
        # In an f-string the braces of a wildcard are doubled.
        o = re.sub(r"\{+[^{}]*\}+", "{}", o)
        if tail_match:
            o = "/".join(o.split("/")[-len(declared.split("/")) :])
        if re.fullmatch("[^/]+".join(re.escape(part) for part in o.split("{}")), declared):
            return True
    return False


def _rule_files(root: Path) -> tuple[list[Path], list[Path]]:
    """The files with the project's own rules, and those that a whole repository shares in its folder `workflow/`."""
    # The top of the repository is the nearest folder with a `.git` in it, from the project upwards. That is a folder,
    # or a file in a worktree. If there is none, the project itself is the top.
    top = root
    while top != top.parent and not (top / ".git").exists():
        top = top.parent
    if top == top.parent:
        top = root

    own = [root / "Snakefile", *root.rglob("*.smk")]
    shared = [f for pattern in ("Snakefile*", "*.smk") for f in (top / "workflow").rglob(pattern)]
    return own, shared


def _rule_outputs(root: Path) -> tuple[set[str], set[str]]:
    """The outputs of the project's own rules, and those of the shared rules.

    They are kept apart because often only the end of a path is known in a shared rule. For the project's own rules the
    end is not enough: a name like `data/table.csv` is common, and could belong to another project.
    """
    own, shared = _rule_files(root)
    return set().union(*map(_outputs_in, own)), set().union(*map(_outputs_in, shared))


def _parser() -> argparse.ArgumentParser:
    """The options of the command."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.grading",
        description="May this number be quoted? Grade files against Snakemake's record of the runs that made them.",
    )
    ap.add_argument("root", nargs="?", default=".", help="the project directory")
    ap.add_argument("paths", nargs="*", help="files to grade (default: results/ and every declared dataset)")
    ap.add_argument("--check", action="store_true", help="exit 1 if any graded file is not quotable")
    ap.add_argument(
        "--reproduce",
        action="store_true",
        help="re-run the workflow in a copy first, so REPRODUCED and "
        "VERIFIED can be reached, and exit 1 if a file does not "
        "come back the same",
    )
    ap.add_argument(
        "--vanished",
        action="store_true",
        help="list files that Snakemake made and that are gone, and exit 1 if there are any, or no record of a run",
    )
    ap.add_argument(
        "--crashed",
        action="store_true",
        help="search the logs of the rules for errors, also of rules that ended without one, and exit 1 if one "
        "tells of a crash",
    )
    ap.add_argument(
        "--origins",
        action="store_true",
        help="check each dataset's declared origin against whether "
        "a rule actually produces it, and exit 1 on a "
        "disagreement",
    )
    ap.add_argument("--json", metavar="OUT", help="write the full report here")
    return ap


def _print_origins(root: Path) -> int:
    """Print what `check_origins` found. The exit status is 1 if a declaration does not fit the rules."""
    rows = check_origins(root)
    if not rows:
        print("no datasets declared in context.toml")
        return 0
    bad = [r for r in rows if not r["ok"]]
    for r in rows:
        lvl_tag = f" [{r['level']}]" if r.get("level") else ""
        print(
            f"  {'ok  ' if r['ok'] else 'FAIL'}  {r['origin']:8}{lvl_tag} "
            f"{r['file']}" + (f"\n          {r['why']}" if r["why"] else "")
        )
    print(f"{len(rows) - len(bad)} of {len(rows)} declared files agree with the workflow")
    return 1 if bad else 0


def _print_vanished(root: Path) -> int:
    """Print the files that a rule made and that are gone. The exit status is 1 if there are any."""
    gone = vanished(root)
    recorded = recorded_outputs(root)
    if not recorded:
        # Without a record nothing can be missing from it, so this must not look like a good answer.
        print(
            f"no Snakemake record under {root}/{STORE}/metadata — nothing "
            f"to compare against, which is not the same as nothing missing"
        )
        return 1
    for g in gone:
        print(f"VANISHED  {g['path']}")
        print(
            f"            made by rule {g['rule']!r}"
            + (f"; regenerate with `{g['regenerate']}`" if g["regenerate"] else "")
        )
    print(f"\n{len(gone)} of {len(recorded)} recorded output(s) are no longer on disk")
    return 1 if gone else 0


def _print_crashed(root: Path) -> int:
    """Print the trouble in the logs. The exit status is 1 if one of them tells of a crash."""
    bad = crashed(root)
    fatal = [d for d in bad if d["fatal"]]
    for d in fatal:
        print(f"  FATAL  {d['rule'] or '?'} — {d['log']}")
        for m in d["messages"]:
            if m["fatal"]:
                print(f"      x{m['count']:<4} line {m['first_line']}: {m['text']}")
    for d in (d for d in bad if not d["fatal"]):
        top = d["messages"][0]
        print(f"  look   {d['rule'] or '?'} — {d['log']}  ({d['distinct']} distinct, {d['suspect']} line(s))")
        print(f"      x{top['count']:<4} line {top['first_line']}: {top['text']}")
    n_logs = len(logs_scanned(root))
    print(f"\n{len(fatal)} log(s) report a CRASH; {len(bad) - len(fatal)} more worth a look, of {n_logs} scanned")
    return 1 if fatal else 0


@command
def main(argv: list[str] | None = None) -> int:
    """Grade the files of a project, or answer one of the other questions, and print what came out."""
    a = _parser().parse_intermixed_args(argv)

    root = Path(a.root)
    # Without a context.toml there may be nothing to grade, and "0 of 0" would look like a clean result. Some people
    # type the name of a project instead of its folder, so look for one of that name.
    if not (root / "context.toml").is_file():
        cand = sorted(Path.cwd().glob(f"**/{a.root}/context.toml"))
        hint = f"\n  did you mean: {cand[0].parent}" if cand else "\n  give the folder of a project"
        print(f"no context.toml in {root.resolve()}{hint}", file=sys.stderr)
        return 2

    if a.origins:
        return _print_origins(root)
    if a.vanished:
        return _print_vanished(root)

    paths = a.paths or None
    done: dict[str, bool] = {}
    if a.reproduce:
        try:
            done = reproduce(root, paths)
        except (ReproduceError, subprocess.TimeoutExpired) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    if a.crashed:
        return _print_crashed(root)

    graded = grade_all(root, paths, reproduced=done)
    for g in graded.values():
        print(g.render())
    for rel, same in sorted(done.items()):
        if not same:
            print(f"  NOT REPRODUCED  {rel}")
    n_quotable = sum(1 for g in graded.values() if g.quotable)
    print(
        f"\n{n_quotable} of {len(graded)} quotable "
        f"({', '.join(f'{k}: {v}' for k, v in sorted(_counts(graded).items()))})"
    )
    # Whether a result can be found among those of other projects is a second question. The answer is printed too, but
    # it does not change the exit status.
    graph = in_the_system(root)
    if graph["exists"]:
        print(f"  in the system: {graph['path']} is present")
    else:
        print(f"  {graph['why']}")
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report(root, paths, reproduced=done), indent=2) + "\n")
        print(f"  -> {out}")
    return 1 if (a.check and n_quotable < len(graded)) or not all(done.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
