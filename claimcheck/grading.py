"""May this number be quoted? — the grade ladder, read out of Snakemake's record.

    python -m claimcheck.grading <project-dir>              # grade everything
    python -m claimcheck.grading <project-dir> --check      # exit 1 if any is not
    python -m claimcheck.grading <project-dir> --reproduce  # re-run in a COPY first

`claimcheck.relate` adjudicates a claim; it says nothing about the file the
claim was computed from. "r = 0.5, 95% CI [0.2, 0.7]" is worth nothing if the
CSV underneath was written by a script nobody can find. This answers the other
half of the question — **what is known about how this file came to exist?** —
and it is deliberately a different question from whether the claim holds.

## The ladder

    NONE        on disk, and no rule claims it
    DECLARED    a rule claims it, and no completed run left a file here
    EXECUTED    a completed run of a rule produced it
    REPRODUCED  re-run in a copy of the project, byte-identical
    VERIFIED    reproduced, and every recorded input digest still matches

**`EXECUTED` is not `REPRODUCED`.** A workflow engine reporting "nothing to be
done" has compared timestamps; it has not opened the file. Only `reproduce()`
below, which re-runs the recipe and compares digests, awards the top two rungs.

## The ladder says what ran. `stale` says whether the record still fits.

They are separate axes on purpose, and `Grade.quotable` needs both: at least
`EXECUTED`, **and** a record that still describes the file on disk. A record
stops fitting for two reasons, each stated in the verdict:

* a recorded input digest no longer matches the file of that name — the bytes
  here were not computed from the data now present. Snakemake's own summary
  calls this "updated input files" rather than "ok";
* the file is newer than the run that recorded it, so something wrote or
  touched it afterwards.

Collapsing either into `DECLARED` was the first design and it was wrong: it
reads as "the rule never ran", which is a different and much worse thing than
"it ran and then somebody touched the output". Measured on the three real
projects in `al_mace/datasets/claimcheck/`, where every one of the twelve files
under `results/` carries an mtime 1.1–1.3 s later than its own recorded
`endtime` while the `data/` files match to the microsecond — one post-run
operation over each `results/` directory, invisible to everything else.

A refusal on mtime is the weakest of the three, and `--reproduce` is what
settles it: bytes that come back identical from a re-run are the recipe's
output whatever touched the file afterwards, so a successful reproduction
clears the mtime doubt. It does not clear a moved input, because nothing but
the missing data could.

## Where the evidence comes from, and what is NOT built here

Snakemake already writes the run record. `.snakemake/metadata/<urlsafe-base64 of
the output path>` is JSON holding `rule`, `input`, `input_checksums` (sha256 per
input, as read at run time), `code`, `shellcmd`, `conda_env`,
`software_stack_hash`, `starttime` and `endtime`; `.snakemake/incomplete/<same
key>` marks a job that started and never finished. This module READS that store
and writes nothing into it.

That is the whole design. `tests/test_dependencies.py` mechanically refuses any
function here that hashes an input and writes a sidecar, because maintaining a
second copy of this record was the single largest piece of duplication in the
package this one replaces.

**Snakemake records no digest for its own outputs** — the output path is the
record's filename rather than a field. So "were these bytes edited after the run
that produced them?" is answered from the file's mtime against the recorded
`endtime` (which Snakemake sets *from* that mtime at completion). That is weaker
evidence than a digest and the verdict says so: it catches an edit, and it does
not catch an edit that preserved the mtime.

## What was kept from the two predecessors, and what was refused

Two retired packages did this job before this one. Both are archived and neither
is named here as a path, because a pointer into a zip file is not a reference —
what is worth having is the argument, so the argument is reproduced.

**Kept:** the ladder, the `Grade` record, and the shape of `grade()` — facts in,
grade out, so the grader cannot go and find evidence that agrees with itself.

**Refused: both of their evidence stores.** One wrote a `<output>.receipt.json`
sidecar beside every artifact and a `provenance/reproduction.json` remembering
old reproduction verdicts; the other kept a repository-wide `ledger.json`. All
three are parallel records of what Snakemake already holds, and the middle one
had to grow a defect fix for describing bytes that had changed since its verdict
was written. Here a reproduction verdict is computed inside the call that
reports it and never persisted, so it cannot go stale.

**Kept, and it is why `--check` is a flag rather than the default:** a check that
refuses everything stops being consulted. The default mode reports; only
`--check` exits 1. Their refusals also said what to do next ("Write the rule,
then run it") rather than only what was wrong, and that phrasing is kept.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from typing import Any
from dataclasses import dataclass, field
from pathlib import Path

#: Weakest to strongest. A grade is a statement about *what is known*, not about
#: quality: `DECLARED` does not mean bad, it means nobody has checked.
GRADES: tuple[str, ...] = ("NONE", "DECLARED", "EXECUTED", "REPRODUCED", "VERIFIED")

#: The weakest grade that may be quoted. `DECLARED` is below the line: a rule
#: describing an output is a recipe, not a result.
QUOTABLE_FROM = "EXECUTED"

#: Snakemake's store, relative to the directory the workflow ran in.
STORE = ".snakemake"

#: mtime and the recorded `endtime` are both float seconds from different
#: sources, so they are compared with a second of slack. Anything larger would
#: hide a quick edit; anything smaller reports filesystem rounding as tampering.
MTIME_SLACK = 1.0


@dataclass(frozen=True)
class Grade:
    """One file's grade, and everything needed to argue with it."""

    path: str
    grade: str
    rule: str | None = None
    sha256: str | None = None
    why: str = ""
    #: The run record no longer describes the file on disk — see the module
    #: docstring for the two ways that happens. Never quotable while true.
    stale: bool = False
    #: Which recorded inputs moved, so the message names them rather than only
    #: reporting that something did. Empty when the staleness is the mtime kind.
    changed_inputs: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)

    @property
    def quotable(self) -> bool:
        """At least EXECUTED, and a record that still fits the file."""
        return GRADES.index(self.grade) >= GRADES.index(QUOTABLE_FROM) and not self.stale

    def render(self) -> str:
        head = "QUOTABLE  " if self.quotable else "REFUSED   "
        out = [f"{head}{self.path}",
               f"            grade: {self.grade}{'  (stale)' if self.stale else ''}"]
        if self.rule:
            out.append(f"            rule:  {self.rule}")
        out.append(f"            {self.why}")
        return "\n".join(out)


def digest(path: Path | str) -> str | None:
    """sha256 of a file, or None if it is not one. Never raises on a directory.

    None rather than an exception because callers hash whatever a rule declared,
    and a rule may legitimately declare a directory. An earlier version of this
    raised `IsADirectoryError` from inside a checker, turning a valid workflow
    into a crashing one.
    """
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Reading Snakemake's store. Nothing below writes to it.
# ---------------------------------------------------------------------------

def _record_path(store_dir: Path, key: str) -> Path:
    """Where Snakemake filed the record for output `key`.

    Reimplemented rather than imported because importing Snakemake to read four
    JSON files would make a stdlib-only package depend on a workflow engine.
    The encoding is `snakemake/persistence/file.py::_record_path`: urlsafe
    base64, split into chunks one shorter than the filesystem's maximum name
    length, every chunk but the last prefixed with `@` and used as a directory.
    Short paths — every real one — come out as a single component.
    """
    try:
        max_len = os.pathconf(str(store_dir), "PC_NAME_MAX") if os.name == "posix" else 255
    except (OSError, ValueError, AttributeError):
        max_len = 255
    if not max_len:
        max_len = 255
    b64 = base64.urlsafe_b64encode(key.encode()).decode()
    n = max(max_len - 1, 1)
    parts = [b64[i:i + n] for i in range(0, len(b64), n)]
    parts = ["@" + s for s in parts[:-1]] + [parts[-1]]
    return store_dir.joinpath(*parts)


def _keys(root: Path, path: Path) -> list[str]:
    """The names Snakemake could have filed this output under.

    A rule declaring `results/claims.json` keys on that relative string; a rule
    declaring an absolute path keys on the absolute string. Both are tried
    because both occur — `datasets/claimcheck/darby_rowan32` has one of each.
    """
    out = [str(path.resolve())]
    try:
        out.insert(0, path.resolve().relative_to(root.resolve()).as_posix())
    except ValueError:
        pass
    return out


def run_record(root: Path | str, path: Path | str) -> dict | None:
    """Snakemake's own metadata record for one output, or None if there is none.

    The record is the evidence for every grade above NONE, and it is Snakemake's
    file in Snakemake's format. Reading it is the whole mechanism.
    """
    root, p = Path(root), Path(path)
    p = p if p.is_absolute() else root / p
    store = root / STORE / "metadata"
    if not store.is_dir():
        return None
    for key in _keys(root, p):
        f = _record_path(store, key)
        if f.is_file():
            try:
                rec = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                # Snakemake tolerates a half-written record here and so does
                # this: a corrupt record is no record, which grades NONE.
                continue
            if isinstance(rec, dict) and rec:
                return rec
    return None


def unfinished(root: Path | str, path: Path | str) -> bool:
    """True if a job wrote this output's start marker and never cleared it.

    Snakemake marks every output incomplete when the job starts and unmarks it
    when the job finishes, so a marker still present means the run died in the
    middle. Older stores (record format < 6) carried the same fact as
    `incomplete: true` inside the record itself; both are checked.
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


def _moved_inputs(root: Path, rec: dict) -> list[str]:
    """Recorded input digests that no longer describe the file on disk.

    `input_checksums` is Snakemake's, written at run time, and the values are
    `sha256:<hex>` (bare hex in older stores, which is why the prefix is
    stripped rather than required). An entry whose file has since vanished
    counts as moved: the run cannot be re-read from data that is not there.
    """
    moved = []
    for name, recorded in (rec.get("input_checksums") or {}).items():
        if not recorded:
            continue
        want = str(recorded).split(":", 1)[-1]
        q = Path(name)
        now = digest(q if q.is_absolute() else root / q)
        if now != want:
            moved.append(name)
    return sorted(moved)


def _edited_after(root: Path, path: Path, rec: dict) -> float | None:
    """Seconds by which the file is newer than the run that recorded it.

    Snakemake sets `endtime` from the output's own mtime at completion, so an
    unedited file matches it exactly. This is the only signal available for a
    post-run edit, because Snakemake stores no digest for its outputs.
    """
    end = rec.get("endtime")
    if not isinstance(end, int | float) or not path.is_file():
        return None
    drift = path.stat().st_mtime - float(end)
    return drift if drift > MTIME_SLACK else None


# ---------------------------------------------------------------------------
# The grade itself
# ---------------------------------------------------------------------------

#: Companion artefacts written inside `claimcheck/workflow/claims.smk` rules as
#: fail-soft side effects so projects defining their own `dashboard` or `propose`
#: rule do not hit Snakemake `AmbiguousRuleException`. When a project defines its
#: own rule for one of these paths, `run_record` finds that direct record first;
#: otherwise `_side_effect_record` attributes the file to the completed shared
#: rule whose recorded `shellcmd` actually invoked the emitter.
_SHARED_SIDE_EFFECTS: dict[str, tuple[tuple[str, str], ...]] = {
    "results/dashboard.html": (
        ("results/graph.ttl", "claimcheck.dashboard"),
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
    """Return the completed primary rule record that emitted `rel` as a shared side effect."""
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
        if not primary_path.is_file() or unfinished(root, primary_path):
            continue
        rec = run_record(root, primary_path)
        if not rec or marker not in str(rec.get("shellcmd") or ""):
            continue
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
    """What a `context.toml` says about a file no rule produced, if anything."""
    for d in _context(root).get("datasets", []):
        if rel in [str(f) for f in d.get("files", [])] and d.get("origin") == "manual":
            return (f" It is declared in context.toml as the manual dataset "
                    f"{d['id']!r}, whose evidence is the pinned sha256 that "
                    f"`claimcheck.datasets` checks on every load — which is a "
                    f"different and weaker thing from a run that can be repeated.")
    return ""


def grade(root: Path | str, path: Path | str, *, reproduced: bool = False) -> Grade:
    """Grade one file from Snakemake's record of the run that made it.

    `reproduced` is passed in rather than discovered, following the one idea
    worth keeping from the retired predecessors: a grader that also gathers its
    own evidence is a grader that can quietly agree with itself. `reproduce()` below
    is what establishes it.
    """
    root = Path(root).resolve()
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    try:
        rel = p.relative_to(root).as_posix()
    except ValueError:
        rel = str(p)
    sha = digest(p)
    rec = run_record(root, p)
    started = unfinished(root, p)
    if rec is None and not started:
        rec = _side_effect_record(root, rel)

    if rec is None and not started:
        return Grade(rel, "NONE", None, sha,
                     "on disk, and no rule in this workflow's Snakemake store "
                     "claims it. Write the rule that produces it, run it, then "
                     "re-ask." + _manual_note(root, rel))
    rec = rec or {}
    rule = rec.get("rule")
    moved = _moved_inputs(root, rec)
    extra = {k: rec.get(k) for k in ("shellcmd", "conda_env",
                                     "software_stack_hash", "starttime",
                                     "endtime") if rec.get(k) is not None}
    # Annotated so mypy can splat it. Every value is a different field type and
    # mypy cannot narrow a `**dict` against a typed dataclass; a TypedDict here
    # would be four lines to say what the dataclass already says.
    common: dict[str, Any] = {"rule": rule, "sha256": sha,
                              "changed_inputs": tuple(moved), "extra": extra}

    # --- DECLARED: a rule claims the path, and no completed run left a file.
    if started:
        return Grade(rel, "DECLARED", stale=True, why=(
            f"rule {rule or '?'} started and never finished — Snakemake still "
            f"holds the incomplete marker for this output, so whatever is on "
            f"disk is what an interrupted run left. Re-run it."), **common)
    if not p.is_file():
        return Grade(rel, "DECLARED", stale=True, why=(
            f"rule {rule!r} recorded a completed run producing this path, and "
            f"the file is not on disk now. The record has outlived what it "
            f"describes; re-run the rule."), **common)

    # --- The two ways a completed run stops describing the file.
    moved_why = (
        f"{len(moved)} recorded input digest(s) no longer match the file of "
        f"that name ({', '.join(moved[:3])}{', …' if len(moved) > 3 else ''}), "
        f"so these bytes were not computed from the data now present. Re-run "
        f"the rule." if moved else "")
    drift = _edited_after(root, p, rec)
    drift_why = (
        f"the file is {drift:,.1f} s newer than the endtime rule {rule!r} "
        f"recorded, so it was written or touched after the run that is supposed "
        f"to describe it. This is mtime and not a digest — Snakemake stores no "
        f"digest for its own outputs — so it catches an edit and would miss one "
        f"that preserved the mtime. `--reproduce` settles it either way."
        if drift is not None else "")

    if not reproduced:
        why = f"produced by a completed run of rule {rule!r}; not re-run and compared."
        tail = " ".join(x for x in (moved_why, drift_why) if x)
        return Grade(rel, "EXECUTED", stale=bool(tail),
                     why=f"{why} {tail}".strip(), **common)

    # --- Re-run and identical, which is the evidence an mtime cannot give.
    if moved:
        return Grade(rel, "REPRODUCED", stale=True, why=(
            f"re-ran to the same bytes under rule {rule!r}, but an input digest "
            f"has moved since: the output is reproducible and its inputs are "
            f"not what they were. " + moved_why), **common)
    return Grade(rel, "VERIFIED", stale=False, why=(
        f"re-ran to the same bytes under rule {rule!r} with every recorded "
        f"input digest unchanged." + (
            " The mtime was later than the recorded endtime, which the "
            "reproduction supersedes: whatever touched the file, the bytes are "
            "the ones the recipe produces." if drift is not None else "")),
        **common)


def _context(root: Path) -> dict:
    """`context.toml`, or `{}` where there is none.

    Missing is fine — grading works on any Snakemake project. Malformed is not
    swallowed: a `context.toml` that does not parse is a problem to be told
    about, not a reason to grade fewer files without saying so.
    """
    f = Path(root) / "context.toml"
    return tomllib.loads(f.read_text()) if f.is_file() else {}


def targets(root: Path | str) -> list[Path]:
    """Every file worth grading in a claimcheck project.

    Everything under the results directory, plus every file a `[[datasets]]`
    block names — the data is where the numbers come from, and a computed
    dataset with no rule behind it is exactly the thing worth noticing.
    """
    root = Path(root).resolve()
    ctx = _context(root)
    out: list[Path] = []
    results = root / ctx.get("project", {}).get("results", "results")
    if results.is_dir():
        out += [p for p in results.rglob("*") if p.is_file()]
    for d in ctx.get("datasets", []):
        out += [root / f for f in d.get("files", []) if (root / f).is_file()]
    # RESOLVED, so a caller can pass these straight back in. Returning
    # `root / rel` made `grade_all` join them to the root a second time and
    # every file in `example/` graded NONE under the path `example/example/...`
    # — a checker reporting "no rule claims it" about a path that does not
    # exist, which is the confident wrong answer this package exists to refuse.
    return sorted({p.resolve() for p in out})


def recorded_outputs(root: Path | str) -> list[str]:
    """Every output Snakemake has a record for, read back out of its own store.

    THE INDEX IS NOT BUILT HERE, IT IS DECODED. `.snakemake/metadata/` files an
    entry per output under the urlsafe-base64 of that output's path, so the
    store's own filenames ARE the list of everything the workflow has produced.
    This reverses `_record_path` and returns the keys.

    WHY THIS IS NOT A SECOND MANIFEST. The rule for this package is that if
    Snakemake already does it, we do not build it again, and a committed table
    of paths and digests is exactly the thing that rule refuses — al_mace's
    a retired predecessor kept 35,608 sha256s in git for this purpose and was
    refused a home here on those grounds. Reading Snakemake's record is not the
    same act as writing one: nothing below hashes anything, writes anything, or
    survives the call.
    """
    root = Path(root).resolve()
    store = root / STORE / "metadata"
    if not store.is_dir():
        return []
    keys: list[str] = []
    for f in store.rglob("*"):
        if not f.is_file():
            continue
        # Rebuild the base64 from the path components, which `_record_path`
        # split at the filesystem's name limit and prefixed with `@`. Short
        # paths -- every real one -- are a single component and this is a
        # no-op, but the long-path case is the one that would silently drop
        # records if it were assumed away.
        parts = list(f.relative_to(store).parts)
        if any(not p.startswith("@") for p in parts[:-1]):
            continue                      # not one of Snakemake's own records
        b64 = "".join(p.lstrip("@") for p in parts)
        try:
            keys.append(base64.urlsafe_b64decode(b64.encode()).decode())
        except (ValueError, UnicodeDecodeError):
            # A file in the store that is not a record. Skipped rather than
            # guessed at: inventing a path here would report a deletion that
            # never happened, and a false alarm is how a check stops being read.
            continue
    return sorted(set(keys))


#: Two tiers, because one list was worse than none. The first version of this
#: matched any alarming substring and reported 61 logs and 1,282 lines on a
#: healthy project — `nan` inside `nanmedian`, `error` inside `error_type`,
#: `'failed': 0` from a report saying nothing failed, and the word FAILURE
#: inside a belief note explaining a result. A scanner that fires on all of that
#: is one nobody reads, which is the exact defect this package records four
#: times over.
#:
#: CERTAIN — the process died. Nothing legitimate prints these.
CRASH_FATAL: tuple[str, ...] = (
    r"\btraceback\b", r"segmentation fault", r"\bcore dumped\b",
    r"died with signal", r"\bsigsegv\b", r"\bsigkill\b", r"\bsigbus\b",
    r"out of memory", r"\boom-?kill", r"no space left",
    r"cuda_error", r"\bkilled\b",
)

#: WORTH A LOOK — may be routine. Reported, never fatal.
CRASH_SUSPECT: tuple[str, ...] = (
    r"\berror\b", r"\bexception\b", r"\bfailed\b", r"\bfailure\b",
    r"\bnan\b", r"not converged", r"\btimed? ?out\b",
)

#: Matched first. Each is here because it fired on a clean log.
CRASH_EXEMPT: tuple[str, ...] = (
    r"\b0 errors?\b", r"\bno errors?\b", r"errors?\s*[:=]\s*0",
    r"failed\D{0,3}\s*[:=]\s*0", r"\b0 failed\b", r"\bnot evidence\b",
    r"\[falsified\]", r'"error":\s*null', r"error_tolerance", r"\bewald\b",
    r"standard_?error", r"\bstderr\b",
)

_FATAL = re.compile("|".join(CRASH_FATAL), re.I)
_SUSPECT = re.compile("|".join(CRASH_SUSPECT), re.I)
_EXEMPT = re.compile("|".join(CRASH_EXEMPT), re.I)

#: Digits and paths removed, so 866 repetitions of one warning collapse to one
#: line with a count instead of 866 lines nobody reads to the end of.
_NOISE = re.compile(r"\d+|/\S+")


def logs_scanned(root: Path | str) -> list[str]:
    """Every log path Snakemake recorded that exists on disk. The denominator."""
    root = Path(root)
    store = root / STORE / "metadata"
    if not store.is_dir():
        return []
    seen = set()
    for rec_path in store.rglob("*"):
        if not rec_path.is_file():
            continue
        try:
            rec = json.loads(rec_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        for rel in rec.get("log") or []:
            if (root / rel).is_file():
                seen.add(rel)
    return sorted(seen)


def crashed(root: Path | str) -> list[dict]:
    """Rules whose own log reports trouble, however the job exited.

    **Exit status is not the question.** Snakemake records a rule as current
    when the shell command returns 0 and the outputs exist. A tool that catches
    its own failures per item, writes them into a column and returns 0 satisfies
    both — measured: a semi-empirical arm lost 39 of 480 frames to SIGSEGV while
    every rule exited 0 and every output was written.

    Reads the log path Snakemake ITSELF recorded, so this cannot drift from a
    naming convention. Returns one entry per log with `fatal` and `suspect`
    counts and DISTINCT messages, not every line.
    """
    root = Path(root)
    store = root / STORE / "metadata"
    if not store.is_dir():
        return []
    logs: dict[str, str] = {}
    for rec_path in store.rglob("*"):
        if not rec_path.is_file():
            continue
        try:
            rec = json.loads(rec_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        for rel in rec.get("log") or []:
            logs.setdefault(rel, rec.get("rule", ""))

    out = []
    for rel, rule in logs.items():
        log = root / rel
        if not log.is_file():
            continue
        distinct: dict[str, dict] = {}
        for n, line in enumerate(log.read_text(errors="replace").splitlines(), 1):
            if _EXEMPT.search(line):
                continue
            fatal = bool(_FATAL.search(line))
            if not fatal and not _SUSPECT.search(line):
                continue
            key = _NOISE.sub("#", line.strip())[:160]
            d = distinct.setdefault(
                key, {"first_line": n, "count": 0, "fatal": fatal,
                      "text": line.strip()[:200]})
            d["count"] += 1
            d["fatal"] = d["fatal"] or fatal
        if not distinct:
            continue
        msgs = sorted(distinct.values(), key=lambda d: (not d["fatal"], -d["count"]))
        out.append({
            "log": rel, "rule": rule,
            "fatal": sum(m["count"] for m in msgs if m["fatal"]),
            "suspect": sum(m["count"] for m in msgs if not m["fatal"]),
            "distinct": len(msgs),
            "messages": msgs[:4],
        })
    return sorted(out, key=lambda d: (-d["fatal"], -d["suspect"], d["log"]))


def vanished(root: Path | str) -> list[dict]:
    """Outputs Snakemake recorded producing that are no longer on disk.

    THE COMPLEMENT OF `targets()`, AND ONLY THIS ONE CAN SEE A DELETION.
    `targets()` walks the filesystem, so it enumerates what is there; a file
    that has been removed is simply not in its list and nothing notices. The
    question "what did this workflow make that is now gone?" can only be
    answered against a record of what was made, and Snakemake keeps one.

    This matters where it is used: `results/` and `data/` are gitignored in the
    projects this serves, so git cannot protect them, and a deletion there is
    invisible to every other check in the package. The grade ladder would call
    such a file NONE -- "no rule claims it" -- which is the wrong sentence
    entirely, because a rule did claim it and the bytes are gone.

    Each entry carries the rule and the run that made it, so the answer to "can
    I get it back?" is in the same row as the loss.
    """
    root = Path(root).resolve()
    out = []
    for key in recorded_outputs(root):
        p = Path(key) if Path(key).is_absolute() else root / key
        if p.exists():
            continue
        rec = run_record(root, p) or {}
        out.append({
            "path": key,
            "rule": rec.get("rule"),
            "starttime": rec.get("starttime"),
            "endtime": rec.get("endtime"),
            # `code` in Snakemake's record is the RECIPE TEXT, not a digest.
            # Calling it a hash cost nothing here and would cost a reader
            # everything: the first value it produced was "{ENV} {PY} -".
            "recipe": (rec.get("code") or "").strip()[:60] or None,
            "regenerate": f"snakemake {key}" if rec.get("rule") else None,
        })
    return out


def grade_all(root: Path | str, paths=None, *, reproduced=()) -> dict[str, Grade]:
    """`{relative path: Grade}` for `paths`, or for everything worth grading."""
    root = Path(root).resolve()
    todo = [Path(p) for p in paths] if paths is not None else targets(root)
    done = set(reproduced)
    out: dict[str, Grade] = {}
    for p in todo:
        q = (p if p.is_absolute() else root / p).resolve()
        try:
            rel = q.relative_to(root).as_posix()
        except ValueError:
            rel = str(q)
        out[rel] = grade(root, q, reproduced=rel in done or str(p) in done)
    return out


def quotable(root: Path | str, paths=None, *, reproduced=()) -> dict[str, Grade]:
    """Only the ones that may be quoted."""
    return {k: v for k, v in grade_all(root, paths, reproduced=reproduced).items()
            if v.quotable}


#: Where the `graph` rule writes the experiment's results into the corpus. Half
#: of what "in the system" means, and the half this module used to say nothing
#: about: on 2026-11-17 eight directories under one programme's `experiments/`
#: held a `context.toml` and no such file, while every file in them graded
#: `EXECUTED` and was quotable, and their numbers were being quoted.
GRAPH_TTL = "results/graph.ttl"


def in_the_system(root: Path | str) -> dict:
    """Whether this directory's results are in the corpus, and not only quotable.

    The house definition (Ben, 2026-11-13) has two halves: the grades below, and
    the ontology graph the `graph` rule emits. A directory can be fully
    `EXECUTED` and still be nowhere, because a verdict sitting in one directory
    is not in the corpus that the next experiment is planned from. Grading knew
    the file was missing and said nothing, which left it to a reader to notice.
    """
    root = Path(root)
    p = root / GRAPH_TTL
    return {"path": str(p.resolve()), "exists": p.is_file(),
            "why": ("in the corpus" if p.is_file() else
                    f"NOT IN THE SYSTEM: {p.resolve()} does not exist, so these verdicts are in "
                    f"this directory and nowhere else. Run the `graph` rule.")}


def report(root: Path | str, paths=None, *, reproduced=()) -> dict:
    """The whole verdict as JSON, for a rule to write or a reader to diff."""
    graded = grade_all(root, paths, reproduced=reproduced)
    counts: dict[str, int] = {}
    for g in graded.values():
        counts[g.grade] = counts.get(g.grade, 0) + 1
    graph = in_the_system(root)
    return {
        "root": str(Path(root).resolve()),
        "files": len(graded),
        "quotable": sum(1 for g in graded.values() if g.quotable),
        # BOTH HALVES OF "IN THE SYSTEM", so a consumer of this report cannot read
        # the grades and conclude the work is in the corpus when it is not.
        "graph_ttl": graph,
        "in_the_system": bool(graph["exists"] and graded
                              and all(g.quotable for g in graded.values())),
        "by_grade": dict(sorted(counts.items())),
        "grades": {k: {"grade": v.grade, "rule": v.rule, "sha256": v.sha256,
                       "quotable": v.quotable, "stale": v.stale,
                       "changed_inputs": list(v.changed_inputs), "why": v.why,
                       **v.extra}
                   for k, v in sorted(graded.items())},
    }


# ---------------------------------------------------------------------------
# The top two rungs, which cost a re-run
# ---------------------------------------------------------------------------

def _snakemake_cmd() -> list[str] | None:
    """The argv prefix that runs Snakemake here, or None if it truly is absent.

    `shutil.which` alone is not the question: a package invoked through an
    absolute interpreter path does not have that environment's `bin/` on PATH,
    and answering "not installed" in that case is a false statement rather than
    a missing feature.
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


class ReproduceError(RuntimeError):
    """The re-run could not be attempted, which is not the same as failing."""


def reproduce(root: Path | str, paths=None, *, cores: int = 1,
              timeout: float = 1800) -> dict[str, bool]:
    """Re-run the workflow **in a copy** and report which outputs came back same.

    `{relative path: bytes were identical}`. Feed it to `grade_all(reproduced=)`
    — the verdict is used in the call that computed it and never written down,
    so unlike the store this replaces it cannot describe bytes that have since
    changed.

    IN A COPY, and that is not fastidiousness. The predecessor's equivalent had
    a `--cheap` mode that promised a sandbox, ran a real `snakemake --force` in
    the real tree, and destroyed three result files. The copy excludes
    `.snakemake`, so the re-run starts with no memory of the first one.

    The targets are DELETED in the copy before the run, because "nothing to be
    done" is the answer an engine gives after comparing timestamps and it is
    exactly what this must not accept as a reproduction. Outputs not asked for
    are left in place and act as inputs; to reproduce a chain, ask for the chain.
    """
    root = Path(root)
    sm = _snakemake_cmd()
    if sm is None:
        raise ReproduceError(
            "snakemake is neither on PATH nor importable by "
            f"{sys.executable}, so nothing can be re-run. The grades stop at "
            f"EXECUTED, which is a fact about this machine, not about the data.")
    todo = [Path(p) for p in paths] if paths is not None else targets(root)
    rels = []
    for p in todo:
        q = (p if p.is_absolute() else root / p).resolve()
        try:
            rel = q.relative_to(root.resolve()).as_posix()
        except ValueError:
            continue                    # outside the project; not ours to re-run
        # ONLY WHAT A RULE HAS ACTUALLY PRODUCED. Asking Snakemake to rebuild a
        # file no rule declares is a `MissingRuleException` that aborts the
        # whole run, so one ungraded CSV sitting in `data/` would take the
        # reproduction of every real output down with it — which is how a
        # checker comes to report nothing and look fine. Files with no record
        # grade NONE and there is nothing to reproduce.
        if run_record(root, q) is not None:
            rels.append(rel)
    if not rels:
        return {}

    with tempfile.TemporaryDirectory(prefix="claimcheck-reproduce-") as tmp:
        work = Path(tmp) / root.resolve().name
        shutil.copytree(root, work, symlinks=True, ignore=shutil.ignore_patterns(
            STORE, "__pycache__", ".git", ".pytest_cache"))
        for rel in rels:
            (work / rel).unlink(missing_ok=True)
        r = subprocess.run([*sm, "-c", str(cores), *rels], cwd=str(work),
                           capture_output=True, text=True, timeout=timeout)
        out = {}
        for rel in rels:
            before, after = digest(root / rel), digest(work / rel)
            out[rel] = before is not None and before == after
        if not any(out.values()) and r.returncode != 0:
            raise ReproduceError(
                f"snakemake exited {r.returncode} in the copy and reproduced "
                f"nothing, so this says nothing about the data:\n"
                f"{(r.stderr or r.stdout)[-1200:]}")
        return out


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# One authoritative copy: does the declared origin match who actually makes it?
# ---------------------------------------------------------------------------

def check_origins(root: Path | str) -> list[dict]:
    """Every declared dataset, and whether its `origin` matches reality.

    `context.toml` already says of each dataset whether it is `computed` (a rule
    in this workflow made it) or `manual` (a person put it there). Nothing until
    now checked that against the workflow, so the two could disagree silently,
    and the directory could not settle it either: in one project five of the
    seven files in `data/` were rule outputs and two were hand-written, with
    nothing in the path to tell them apart.

    That separation is the point of the layout in Wilson et al., *Good enough
    practices in scientific computing* (PLOS Comput Biol 13(6): e1005510, 2017),
    which NVIDIA's RAPIDS project template adopts: raw data read-only in `data/`,
    everything generated in `results/`, so location alone answers "who made
    this". Moving files in an established project is disruptive and the
    declaration can carry the same information, so this checks the declaration
    instead of enforcing the path.

    Two disagreements, and they fail in opposite directions:

    * declared `computed`, no rule produces it. A number whose recipe is gone,
      which is the failure the no-bare-numbers rule exists for.
    * declared `manual`, a rule writes it. A raw input that is not raw, so its
      pinned sha256 describes an output and re-running the workflow silently
      changes what the claim was checked against.

    Returns one row per declared file. `ok` is True when they agree.
    """
    root = Path(root).resolve()
    own, shared = _rule_outputs(root)
    out = []
    for d in _context(root).get("datasets", []):
        origin = d.get("origin")
        for f in d.get("files", []):
            rel = str(f)
            # Exact against this project's own rules; tail-matched only
            # against the shared workflow tree, where the head of the path is a
            # variable and cannot be read.
            has_rule = (_produces(rel, own)
                        or _produces(rel, shared, tail_match=True))
            if origin == "computed":
                ok, why = has_rule, ("" if has_rule else
                    "declared computed but no rule declares it as an output: "
                    "the recipe is gone")
            elif origin == "manual":
                ok, why = not has_rule, ("" if not has_rule else
                    "declared manual but a rule writes it: its pinned sha256 "
                    "describes an output, not a source")
            else:
                ok, why = False, f"origin {origin!r} is neither computed nor manual"
            out.append({"dataset": d.get("id"), "file": rel, "origin": origin,
                        "level": d.get("level"),
                        "has_rule": has_rule, "ok": ok, "why": why})
    return out


def _outputs_in(path: Path) -> set[str]:
    """Quoted paths inside `output:` blocks of one Snakemake file.

    The block ends at the first line indented no further than `output:` itself.
    A first version used `((?: +.*\n)+)` and ran straight past the block into
    `shell:`, so a command string was collected as an output path and matched
    against filenames. Anchoring on the indentation is what makes it a parser
    rather than a guess.

    WILDCARD OUTPUTS ARE KEPT. A second version discarded every path containing
    `{`, so a project declaring `data/zeroshot_mace_tt2000_per_molecule.csv`
    against a rule writing `data/zeroshot_{tag}_per_molecule.csv` was told its
    recipe was gone. The recipe is not gone, it is parameterised, and a check
    that reports a failure where there is none stops being read. They come back
    with their braces intact and `_produces` turns them into a pattern.
    """
    import re

    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return set()
    out: set[str] = set()
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)output:\s*$", line)
        if not m:
            continue
        indent = len(m.group(1))
        for nxt in lines[i + 1:]:
            if not nxt.strip():
                continue
            if len(nxt) - len(nxt.lstrip()) <= indent:
                break
            out |= set(re.findall(r'"([^"]+)"', nxt))
            out |= set(re.findall(r"'([^']+)'", nxt))
    return {o for o in out if "/" in o}


def _produces(declared: str, outputs: set[str], tail_match: bool = False) -> bool:
    """Does any rule output name `declared`, allowing for wildcards?

    A wildcard becomes `[^/]+`: one path segment, never a `/`. Snakemake permits
    a wildcard to span separators, but a pattern that did would let
    `data/{anything}.csv` claim every csv under `data/` and turn this check into
    one that cannot fail.
    """
    import re

    for o in outputs:
        if o == declared or (tail_match and o.endswith("/" + declared)):
            return True
        if "{" not in o:
            continue
        pattern = "".join(
            "[^/]+" if part.startswith("{") else re.escape(part)
            for part in re.split(r"(\{[^{}]*\})", o)
        )
        if re.fullmatch(pattern, declared):
            return True
        if tail_match and re.fullmatch(".*/" + pattern, declared):
            return True
    return False


def _rule_outputs(root: Path) -> tuple[set[str], set[str]]:
    """`(own, shared)`: output paths this project declares, and those declared
    by the repository's shared workflow tree.

    They are kept apart because the matching rules differ. A project's own file
    must name the path exactly. A shared rule composes its output from path
    variables, so only its tail is recoverable by reading, and a tail match is
    allowed there and nowhere else. Allowing tail matches everywhere let one
    project's Snakefile satisfy another project's declaration whenever both used
    a name as ordinary as `data/manifest.csv`, which two projects here do.
    """
    top = root
    while top != top.parent and not (top / ".git").is_dir():
        top = top.parent
    if top == top.parent:
        top = root

    own: set[str] = set()
    for f in [root / "Snakefile", *root.rglob("*.smk")]:
        if f.is_file():
            own |= _outputs_in(f)

    shared: set[str] = set()
    wf = top / "workflow"
    if wf.is_dir():
        for pat in ("Snakefile*", "*.smk"):
            for f in wf.rglob(pat):
                if f.is_file():
                    shared |= _outputs_in(f)
    return own, shared


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="May this number be quoted? Grade files against Snakemake's "
                    "own record of the runs that made them.")
    ap.add_argument("root", nargs="?", default=".", help="the project directory")
    ap.add_argument("paths", nargs="*",
                    help="files to grade (default: results/ and every declared "
                         "dataset)")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if any graded file is not quotable")
    ap.add_argument("--reproduce", action="store_true",
                    help="re-run the workflow in a COPY first, so REPRODUCED and "
                         "VERIFIED can be reached")
    ap.add_argument("--vanished", action="store_true",
                    help="list outputs Snakemake recorded producing that are no "
                         "longer on disk, and exit 1 if any are. This is the only "
                         "check here that can see a DELETION: everything else "
                         "walks the filesystem, so a removed file is simply "
                         "absent from the list and nothing notices.")
    ap.add_argument("--crashed", action="store_true",
                    help="scan each rule's own log, as recorded by Snakemake, "
                         "for words that mean a run went wrong, and exit 1 if "
                         "any are found. A rule that catches its own failures "
                         "per item and returns 0 is recorded as current and "
                         "says nothing; this is what reads the log instead.")
    ap.add_argument("--origins", action="store_true",
                    help="check each dataset's declared origin against whether "
                         "a rule actually produces it, and exit 1 on a "
                         "disagreement")
    ap.add_argument("--json", metavar="OUT", help="write the full report here")
    a = ap.parse_args(argv)

    root = Path(a.root)
    # A directory with no context.toml grades 0 of 0 and exits 0, which is
    # indistinguishable from a project that is fully graded and is how a bare
    # project NAME, the form the al_mace rules file documents, silently reported
    # "0 of 0 quotable" for a project whose real answer was "8 of 8". Refuse
    # instead, and say what was probably meant.
    if not (root / "context.toml").is_file():
        import sys as _s
        cand = sorted(Path.cwd().glob(f"**/{a.root}/context.toml"))
        hint = (f"\n  did you mean: {cand[0].parent}" if cand else
                "\n  the positional argument is a DIRECTORY, not a project name")
        print(f"no context.toml in {root.resolve()}{hint}", file=_s.stderr)
        return 2

    if a.origins:
        rows = check_origins(root)
        if not rows:
            print("no datasets declared in context.toml")
            return 0
        bad = [r for r in rows if not r["ok"]]
        for r in rows:
            lvl_tag = f" [{r['level']}]" if r.get("level") else ""
            print(f"  {'ok  ' if r['ok'] else 'FAIL'}  {r['origin']:8}{lvl_tag} "
                  f"{r['file']}" + (f"\n          {r['why']}" if r["why"] else ""))
        print(f"{len(rows) - len(bad)} of {len(rows)} declared files agree with "
              f"the workflow")
        return 1 if bad else 0

    if a.vanished:
        gone = vanished(root)
        recorded = recorded_outputs(root)
        if not recorded:
            # UNTESTABLE, NOT CLEAN. No store means the workflow has never run
            # here, and "0 vanished" would be a pass earned by having nothing to
            # lose. Reported as the absence of evidence it is.
            print(f"no Snakemake record under {root}/{STORE}/metadata — nothing "
                  f"to compare against, which is not the same as nothing missing")
            return 1
        for g in gone:
            print(f"VANISHED  {g['path']}")
            print(f"            made by rule {g['rule']!r}"
                  + (f"; regenerate with `{g['regenerate']}`" if g["regenerate"] else ""))
        print(f"\n{len(gone)} of {len(recorded)} recorded output(s) are no longer "
              f"on disk")
        return 1 if gone else 0

    paths = a.paths or None
    done: dict[str, bool] = {}
    if a.reproduce:
        try:
            done = reproduce(root, paths)
        except (ReproduceError, subprocess.TimeoutExpired) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        for rel, reproduced in sorted(done.items()):
            if not reproduced:
                print(f"  NOT REPRODUCED  {rel} — the re-run produced different "
                      f"bytes, so the recipe does not determine the file")

    if a.crashed:
        bad = crashed(root)
        fatal = [d for d in bad if d["fatal"]]
        for d in fatal:
            print(f"  FATAL  {d['rule'] or '?'} — {d['log']}")
            for m in d["messages"]:
                if m["fatal"]:
                    print(f"      x{m['count']:<4} line {m['first_line']}: {m['text']}")
        for d in (d for d in bad if not d["fatal"]):
            top = d["messages"][0]
            print(f"  look   {d['rule'] or '?'} — {d['log']}  "
                  f"({d['distinct']} distinct, {d['suspect']} line(s))")
            print(f"      x{top['count']:<4} line {top['first_line']}: {top['text']}")
        n_logs = len(crashed.__doc__ and logs_scanned(root) or [])
        print(f"\n{len(fatal)} log(s) report a CRASH; "
              f"{len(bad) - len(fatal)} more worth a look, of {n_logs} scanned")
        return 1 if fatal else 0

    graded = grade_all(root, paths, reproduced=[k for k, v in done.items() if v])
    for grade in graded.values():
        print(grade.render())
    n_quotable = sum(1 for grade in graded.values() if grade.quotable)
    print(f"\n{n_quotable} of {len(graded)} quotable "
          f"({', '.join(f'{k}: {v}' for k, v in sorted(_counts(graded).items()))})")
    # THE SECOND HALF OF "IN THE SYSTEM", printed whether it is there or not, and
    # printed as the last thing a reader sees. The exit status is deliberately
    # unchanged: `--check` asks whether every number is quotable, which is a
    # different question from whether the results reached the corpus.
    graph = in_the_system(root)
    if graph["exists"]:
        print(f"  in the system: {graph['path']} is present")
    else:
        print(f"  {graph['why']}")
        print("  Quotable and in the system are two questions. These files pass the first and fail "
              "the second: nothing else can cite them, and no proposal can be drawn off them.")
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            report(root, paths, reproduced=[k for k, v in done.items() if v]),
            indent=2) + "\n")
        print(f"  -> {out}")
    return 1 if (a.check and n_quotable < len(graded)) else 0


def _counts(graded: dict[str, Grade]) -> dict[str, int]:
    out: dict[str, int] = {}
    for g in graded.values():
        out[g.grade] = out.get(g.grade, 0) + 1
    return out


if __name__ == "__main__":
    raise SystemExit(main())
