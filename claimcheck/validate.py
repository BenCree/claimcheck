"""Find mistakes in `context.toml` before anything is computed.

If a claim names a column that is not there, `relate` cannot judge it and answers "unverifiable". It says the same
about a claim whose data were too few, so among the verdicts the mistake is easy to miss. That is why the Snakemake
rule `check_claims` runs this module first and stops at an error.

It looks at the parts `[project]`, `[[datasets]]`, `[[variables]]`, `[[relationships]]`, `[belief]` and `[research]` of
`context.toml`, and at the header and the first row of each table. There are three kinds of findings:

- An error has to be repaired, in `context.toml` or in the table, because no verdict on that claim would mean anything.
  The table does not have the column, for example, or there is no such method.
- A warning is about something that was probably forgotten or misspelt, such as the unit of a column.
- "Pending" means that the table is not on disk yet, or the verdicts of another project that a belief relies on. The
  step that writes them has not run, which is work to do and not a mistake.

Only errors count for `--check`, so a project that is half built passes.

    python -m claimcheck.validate my_project            # say what is wrong
    python -m claimcheck.validate my_project --check    # and end with exit status 1 if there is an error
    python -m claimcheck.validate my_project --json     # the same findings as JSON
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import sys
import tomllib
from collections import Counter
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Any, TextIO, TypeGuard

from claimcheck._io import atomic_write_text, command, read_json
from claimcheck.belief import BeliefGraph
from claimcheck.datasets import COMPUTED, LEVELS, MANUAL, canonical_level
from claimcheck.exceptions import BeliefError, DatasetError
from claimcheck.relate import (
    ALL_PAIRED_DIFFERENCE_METHODS,
    ALPHA_METHODS,
    ESTIMATORS,
    INTERVALS,
    PAIRED_DIFFERENCE_METHODS,
    POOLED_METHODS,
    RELATIONSHIP_KEYS,
    REPLICATE_MEANS,
    SIGN_EVENTS,
    STRATIFIED_METHODS,
    TIE_TOL_METHODS,
    _family_rule,
    _is_num,
    declared_unit,
    join_collision,
    join_collision_message,
)

__all__ = [
    "ABSENT",
    "AMBIGUOUS_REF",
    "COLUMN_KEYS",
    "ERROR",
    "NEAR_MISS",
    "NO_DATASET",
    "PENDING",
    "UNIT_KEYS",
    "WARNING",
    "WRONG_DATASET",
    "Problem",
    "against_baseline",
    "baseline_from",
    "misspelt_keys",
    "report",
    "sweep",
    "validate",
]

#: The keys of a claim that name a column together with its dataset, as in `x = "calc.dG"`. The dataset can be left out
#: only if the project has a single one. With two, nobody could tell which of them is meant.
COLUMN_KEYS = ("x", "y", "baseline")

#: The keys of a claim that name a column alone. It is looked up in the tables that the claim reads. The first two are
#: resampling units: the column that says which rows belong together, for example all wells of one plate. That has
#: nothing to do with the `unit` of a variable, such as kcal/mol. None of these belongs in `COLUMN_KEYS`: `relate`
#: never reads a dataset in them, so a name without one is right here.
UNIT_KEYS = ("resampling_unit", "y_resampling_unit", "group", "protocol", "offset")

#: The three kinds of findings, as described at the top of this file.
ERROR, WARNING, PENDING = "error", "warning", "pending"

#: Why a name was not found. Each of these needs another repair:
#:
#: - `near_miss`: the table has a column with nearly the same name, such as `case_id` for `case`. Correct the name.
#: - `wrong_dataset`: another table has the column. Say which table is meant.
#: - `absent_everywhere`: no table has the column, and the one where it should be has none with nearly the same name.
#:   Correct the name, or take the claim out until a step writes the column.
#: - `ambiguous_ref`: the dataset is left out, and the project does not have exactly one. Write `dataset.column`.
#: - `no_dataset`: there is no dataset with this name.
NEAR_MISS, WRONG_DATASET, ABSENT = "near_miss", "wrong_dataset", "absent_everywhere"
AMBIGUOUS_REF, NO_DATASET = "ambiguous_ref", "no_dataset"

#: What was found in the files of one dataset: its columns, and which files are on disk, missing, or unreadable.
_Found = tuple[set[str], list[str], list[str], list[str]]


def _categorise(name: str, expected: set[str], elsewhere: dict[str, set[str]]) -> tuple[str, str]:
    """Why a column was not found, as one of the categories above, and the words that end the message about it.

    `expected` holds the columns of the tables where it should be, `elsewhere` the columns of every other table.
    """
    others = sorted(d for d, cols in elsewhere.items() if name in cols)
    if others:
        return WRONG_DATASET, f", but it is a column of {', '.join(others)}"
    # How alike two names are goes from 0 to 1. The limit of 0.6 is the usual one of `difflib`. It is lower than for
    # the keys below, because this name is wrong for sure, and `case` should still find `case_id`.
    lower = {c.lower(): c for c in expected}
    near = [lower[c] for c in difflib.get_close_matches(name.lower(), sorted(lower), cutoff=0.6)]
    if near:
        return NEAR_MISS, f". Did you mean {' or '.join(repr(c) for c in near)}?"
    # Ten names fit on a line or two. A wide table has more columns than anybody wants to read here.
    there = sorted(expected)
    more = f" and {len(there) - 10} more" if len(there) > 10 else ""
    return ABSENT, f". The columns there are: {', '.join(there[:10]) or 'none'}{more}"


def misspelt_keys(table: dict[str, Any], known: Iterable[str] = RELATIONSHIP_KEYS) -> list[tuple[str, str]]:
    """Find keys that are nearly one that claimcheck knows.

    You may keep keys of your own in a claim, so an unknown key is no mistake. But a misspelt one has no effect, and
    nothing else says so. A key is reported when it is close to a known key that is missing beside it. A key that ends
    in "note" is a note and never reported.

    Parameters
    ----------
    table : dict
        One claim or one dataset, as it stands in `context.toml`.
    known : iterable of str
        The keys to compare with. Without it, these are all keys that mean something in a claim.

    Returns
    -------
    list of tuple
        Each key as written, with the key that was probably meant.

    Examples
    --------
    >>> misspelt_keys({"claimed": 5.0, "max_ci_widht": 0.2})
    [('max_ci_widht', 'max_ci_width')]
    >>> misspelt_keys({"claimed": 5.0, "my_own_key": "anything"})
    []
    """
    lower = {k.lower(): k for k in known}
    out = []
    for key in table:
        # How alike two words are goes from 0 to 1. The limit of 0.85 is our own choice: it finds `max_width` for
        # `max_ci_width`, and two letters that changed places if the word has at least seven. It misses `mehtod`.
        near = difflib.get_close_matches(key.lower(), lower, n=1, cutoff=0.85)
        if near and lower[near[0]] not in table and not key.lower().endswith("note"):
            out.append((key, lower[near[0]]))
    return out


def _misspelt(where: str, found: list[tuple[str, str]]) -> list[Problem]:
    """One warning for each pair that `misspelt_keys` found in the claim or dataset called `where`."""
    return [
        Problem(
            claim=where,
            key=key,
            code=WARNING,
            category="misspelt_key",
            name=meant,
            detail=f"{key!r} is not a key `relate` reads, so it has no effect. Did you mean {meant!r}?",
        )
        for key, meant in found
    ]


def _nonempty_str(val: Any) -> TypeGuard[str]:
    """Whether the value is a text that is not blank."""
    return isinstance(val, str) and bool(val.strip())


class Problem(dict):
    """One finding. It is a plain dict, so it can be written as JSON.

    Each has a `claim` (the id of the claim, or what else it is about), the `key` that is wrong, a `code` (error,
    warning or pending) and a `detail`, the sentence for the reader. Most also have a `category`, one word for the kind
    of mistake. Some have the `name` that it is about, such as a column, and the `dataset` of that column.
    """


def _error(claim: str, key: str, detail: str, category: str = "schema", name: str | None = None) -> Problem:
    """One error. The usual category is "schema": a key is missing, or it has a value that it cannot have."""
    named = {} if name is None else {"name": name}
    return Problem(claim=claim, key=key, code=ERROR, category=category, **named, detail=detail)


def _blocks(doc: dict[str, Any], section: str, problems: list[Problem]) -> list[Any]:
    """All `[[section]]` blocks of the file. With single brackets it is one table and not a list, which is an error."""
    found = doc.get(section)
    if found is None or isinstance(found, list):
        return found or []
    problems.append(_error("", section, f"`{section}` must be an array of [[{section}]] tables"))
    return []


def _level_problems(claim: str, key: str, level: Any, no_text: str) -> list[Problem]:
    """An error if `level` is not one of the words that say how real the data are.

    `no_text` is the message for a value that is not even a text. For any other word, `claimcheck.datasets` has one.
    """
    if not isinstance(level, str):
        return [_error(claim, key, no_text)]
    try:
        canonical_level(level)
    except DatasetError as exc:
        return [_error(claim, key, str(exc))]
    return []


def _headers(root: Path, spec: dict) -> tuple[set[str], list[str], list[str], list[str], list[str]]:
    """The columns of one dataset, and which of its files are on disk, missing, unreadable, or without data."""
    cols: set[str] = set()
    present: list[str] = []
    missing: list[str] = []
    unreadable: list[str] = []
    header_only: list[str] = []
    raw_files = spec.get("files")
    if not isinstance(raw_files, list):
        return cols, present, missing, unreadable, header_only
    for rel in raw_files:
        if not _nonempty_str(rel):
            continue
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        # An empty file is there, but it has no columns.
        if not p.stat().st_size:
            present.append(rel)
            continue
        try:
            # The header and one row are enough, however long the table is. Excel can put an invisible mark at the
            # start of a file. `utf-8-sig` takes it off, or it would become a part of the first column's name.
            with p.open(newline="", encoding="utf-8-sig") as fh:
                reader = csv.reader(fh)
                head = next(reader, [])
                first_row = next((r for r in reader if r), None)
            cols |= {c.strip() for c in head if c.strip()}
            present.append(rel)
            if head and first_row is None:
                header_only.append(rel)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            unreadable.append(f"{rel} (unreadable: {type(exc).__name__}: {exc})")
    return cols, present, missing, unreadable, header_only


def _validate_project(doc: dict[str, Any], problems: list[Problem]) -> None:
    """Check the `[project]` table. It needs a name, and not two different licenses."""
    proj = doc.get("project")
    if not isinstance(proj, dict):
        problems.append(_error("", "project", "context.toml must declare a [project] table"))
        return
    if not _nonempty_str(proj.get("name")):
        problems.append(_error("", "project.name", "[project].name must be a non-empty string"))
    # Both spellings are read. If they say different things, only the author knows which one is right.
    if "license" in proj and "licence" in proj and str(proj["license"]).strip() != str(proj["licence"]).strip():
        detail = (
            f"[project] declares conflicting license={proj['license']!r} and "
            f"licence={proj['licence']!r}; keep only `license`"
        )
        problems.append(_error("", "project.license", detail))


def _dataset_problems(label: str, block: dict) -> list[Problem]:
    """What is wrong with the keys of one dataset, apart from its id."""
    # `resampling_unit` can be left out, and then every row counts as independent. So a misspelt one can change a
    # verdict without being an error anywhere.
    problems = _misspelt(label, misspelt_keys(block, ["resampling_unit"]))

    # Did this project compute the table, or did somebody bring it in?
    origin = block.get("origin")
    if origin not in (COMPUTED, MANUAL):
        detail = f"dataset {label!r} has invalid origin {origin!r}; must be {COMPUTED!r} or {MANUAL!r}"
        problems.append(_error(label, "datasets.origin", detail))

    # The files it consists of. Whether they are on disk is not looked at here.
    files = block.get("files")
    if not isinstance(files, list) or not files or not all(_nonempty_str(f) for f in files):
        detail = f"dataset {label!r} must declare `files` as a non-empty list of path strings"
        problems.append(_error(label, "datasets.files", detail))

    # How real the data are, from `toy` to `real`. This can be left out.
    level = block.get("level")
    if level is not None:
        no_text = f"dataset {label!r} level {level!r} must be one of {', '.join(LEVELS)}"
        problems += _level_problems(label, "datasets.level", level, no_text)

    # If somebody brought the table in, no script shows where it comes from. So the block has to say it, with the date,
    # and with a digest that tells when the file is no longer the same.
    if origin == MANUAL:
        retrieved = block.get("retrieved")
        given = {
            "source": _nonempty_str(block.get("source")),
            "retrieved": _nonempty_str(retrieved) or isinstance(retrieved, (date, datetime)),
            "sha256": _nonempty_str(block.get("sha256")),
        }
        missing = [key for key, is_there in given.items() if not is_there]
        if missing:
            detail = f"manual dataset {label!r} must declare {', '.join(missing)}"
            problems.append(_error(label, "datasets.manual", detail))
        # The one digest cannot fit two files.
        if isinstance(files, list) and len(set(map(str, files))) > 1:
            detail = f"manual dataset {label!r} names {len(files)} files and has one sha256; give each its own dataset"
            problems.append(_error(label, "datasets.files", detail))
    return problems


def _validate_datasets(
    root: Path, doc: dict[str, Any], problems: list[Problem]
) -> tuple[dict[str, dict], dict[str, _Found]]:
    """Check every `[[datasets]]` block. Returns the blocks by their id, and for each id what its files hold."""
    specs: dict[str, dict] = {}
    info: dict[str, _Found] = {}
    for idx, block in enumerate(_blocks(doc, "datasets", problems)):
        if not isinstance(block, dict):
            problems.append(_error(f"datasets[{idx}]", "datasets", f"datasets[{idx}] must be a table"))
            continue
        # Claims name a dataset by its id, so every block needs one, and no two can share it.
        did = block.get("id")
        label = did if _nonempty_str(did) else f"datasets[{idx}]"
        if not _nonempty_str(did):
            problems.append(_error(label, "datasets.id", f"{label} must declare a non-empty string `id`"))
        elif did in specs:
            problems.append(_error(did, "datasets.id", f"duplicate dataset id {did!r}", "duplicate_id", did))
        else:
            specs[did] = block
        problems += _dataset_problems(label, block)

        # Now look at the files themselves. A header without rows leaves nothing to compute from.
        if _nonempty_str(did):
            cols, present, missing, unreadable, header_only = _headers(root, block)
            info[did] = (cols, present, missing, unreadable)
            for file in missing:
                detail = f"{file} is not there (yet). Check the name, or run the step that writes it"
                problems.append(
                    Problem(
                        claim=did,
                        key="datasets.files",
                        code=PENDING,
                        category="missing_file",
                        name=file,
                        detail=detail,
                    )
                )
            for file in header_only:
                detail = f"dataset {did!r} ({file}) has a header and no rows"
                problems.append(_error(did, "datasets.files", detail, "empty_dataset", file))
    return specs, info


def _validate_variables(
    doc: dict[str, Any], specs: dict[str, dict], problems: list[Problem]
) -> dict[tuple[str, str], dict]:
    """Check every `[[variables]]` block, which gives a column its unit. Returns the blocks by dataset and column."""
    declared: dict[tuple[str, str], dict] = {}
    for idx, block in enumerate(_blocks(doc, "variables", problems)):
        if not isinstance(block, dict):
            problems.append(_error(f"variables[{idx}]", "variables", f"variables[{idx}] must be a table"))
            continue
        did, name, unit = block.get("dataset"), block.get("name"), block.get("unit")
        label = f"{did}.{name}" if _nonempty_str(did) and _nonempty_str(name) else f"variables[{idx}]"
        # Which column is it? That takes a dataset that exists, and a name. Whether the table has a column of this name
        # is not checked here. If it is misspelt, a claim about the real column gets a warning that it has no unit.
        if not _nonempty_str(did):
            problems.append(_error(label, "variables.dataset", f"{label} must declare a non-empty string `dataset`"))
        elif did not in specs:
            detail = (
                f"variable {name!r} names dataset {did!r}, which is not declared. "
                f"Declared: {', '.join(sorted(specs)) or 'none'}"
            )
            problems.append(_error(label, "variables.dataset", detail, NO_DATASET, did))
        if not _nonempty_str(name):
            problems.append(_error(label, "variables.name", f"{label} must declare a non-empty string `name`"))
        # A column may lack a unit. That matters only to a claim about it, and `_missing_units` says so there. A unit
        # that is there but blank is a slip.
        if unit is not None and not _nonempty_str(unit):
            problems.append(_error(label, "variables.unit", f"{label} must declare a non-empty string `unit`"))
        if _nonempty_str(did) and _nonempty_str(name):
            declared[(did, name)] = block
    return declared


def _resolve_ref(text: Any, only: str | None) -> tuple[str, str] | None:
    """The dataset and the column that a text such as "calc.dG" names, or None if it does not say which.

    `only` is the dataset of a project that has a single one. A column without a dataset belongs to it.
    """
    if not _nonempty_str(text):
        return None
    s = str(text)
    if "." in s:
        did, _, col = s.partition(".")
        return (did, col) if did and col else None
    if only is not None:
        return (only, s)
    return None


def _range_mistake(claimed_range: Any) -> str | None:
    """What is wrong with a claimed range, or None. It has a lower and an upper end, and an open one is -inf or inf."""
    if not isinstance(claimed_range, list) or len(claimed_range) != 2:
        return f"`claimed_range` must be a 2-element list [lo, hi], got {claimed_range!r}"
    lo, hi = claimed_range
    # In quotes, inf is a word and not a number. This gets a message of its own, which says what to change.
    words = ("inf", "+inf", "-inf", "infinity", "-infinity")
    if any(isinstance(end, str) and end.strip().lower() in words for end in (lo, hi)):
        return (
            f"`claimed_range` = {claimed_range!r} uses quoted string infinity; "
            "write bare TOML float `inf` or `-inf` without quotes"
        )
    if not (_is_num(lo) and _is_num(hi)):
        return f"`claimed_range` bounds must be numbers, got {claimed_range!r}"
    if math.isnan(float(lo)) or math.isnan(float(hi)):
        return f"`claimed_range` bounds cannot be NaN, got {claimed_range!r}"
    if float(lo) > float(hi):
        return f"`claimed_range` = {claimed_range!r} has lo > hi ({lo} > {hi})"
    return None


def _validate_claimed_fields(cid: str, rel: dict, method: str | None, problems: list[Problem]) -> None:
    """Check what is claimed: the number or the range, how wide the interval may be, and the level of the data."""
    claimed, claimed_range = rel.get("claimed"), rel.get("claimed_range")
    # `pool_check` answers yes or no, so the only number to claim is 1, for yes.
    if method == "pool_check":
        if claimed_range is not None:
            detail = "pool_check is deterministic and takes claimed = 1, not claimed_range"
            problems.append(_error(cid, "claimed_range", detail))
        if claimed is not None and (isinstance(claimed, bool) or claimed not in (1, 1.0)):
            problems.append(_error(cid, "claimed", f"pool_check requires claimed = 1 (or omitted), got {claimed!r}"))
    # Every other method takes one number or one range.
    else:
        if claimed is None and claimed_range is None:
            detail = f"claim {cid!r} must declare either `claimed` or `claimed_range = [lo, hi]`"
            problems.append(_error(cid, "claimed", detail))
        if claimed is not None and claimed_range is not None:
            detail = f"claim {cid!r} declares both `claimed` and `claimed_range`; keep only one"
            problems.append(_error(cid, "claimed_range", detail))
        if claimed is not None and (not _is_num(claimed) or not math.isfinite(float(claimed))):
            detail = f"`claimed` must be a finite int or float (got {type(claimed).__name__}: {claimed!r})"
            problems.append(_error(cid, "claimed", detail))
        mistake = None if claimed_range is None else _range_mistake(claimed_range)
        if mistake:
            problems.append(_error(cid, "claimed_range", mistake))

    # The widest confidence interval with which a claimed number may still agree. A claimed range does not use it.
    limit = rel.get("max_ci_width")
    if limit is not None and (not _is_num(limit) or not math.isfinite(float(limit)) or float(limit) < 0):
        problems.append(_error(cid, "max_ci_width", f"`max_ci_width` must be finite and not negative, got {limit!r}"))

    # The same levels as for a dataset.
    level = rel.get("level")
    if level is not None:
        no_text = f"invalid level {level!r}; valid levels: {', '.join(LEVELS)}"
        problems += _level_problems(cid, "level", level, no_text)


def _validate_method_specific(
    cid: str,
    rel: dict,
    method: str,
    xref: tuple[str, str] | None,
    yref: tuple[str, str] | None,
    bref: tuple[str, str] | None,
    problems: list[Problem],
) -> None:
    """Check the keys that not every claim has: the needed ones are there, and each has a value that fits.

    Each block below stands for itself, so a new method with a key of its own gets a new block. `xref`, `yref` and
    `bref` are the dataset and the column of `x`, `y` and `baseline`, or None where that is not clear. What each key
    means stands under "Methods" in docs/REFERENCE.md.
    """
    # Some methods read one column, written twice as x = y, and some need two different ones. Where it is not clear
    # which columns are meant, compare the two texts.
    same_xy = (
        (xref == yref)
        if (xref is not None and yref is not None)
        else (_nonempty_str(rel.get("x")) and rel.get("x") == rel.get("y"))
    )

    # BEDROC asks whether the active compounds are at the top of a ranked list, and `alpha` says how much the top
    # counts. Each alpha gives another number, so the claim has to say which one it means.
    if method in ALPHA_METHODS:
        alpha = rel.get("alpha")
        if not _is_num(alpha) or not math.isfinite(float(alpha)) or float(alpha) <= 0:
            problems.append(
                Problem(
                    claim=cid,
                    key="alpha",
                    code=ERROR,
                    category="schema",
                    detail=f"{method} requires `alpha` > 0 (finite positive number), got {alpha!r}",
                )
            )

    # A paired difference compares `y` with `baseline` on the same rows, so both have to be in one table. No other
    # method reads `baseline`. There it would do nothing, so it is refused.
    if method in ALL_PAIRED_DIFFERENCE_METHODS:
        if not _nonempty_str(rel.get("baseline")):
            problems.append(
                Problem(
                    claim=cid,
                    key="baseline",
                    code=ERROR,
                    category="schema",
                    detail=f'{method} requires `baseline = "<dataset>.<column>"`',
                )
            )
        elif bref is not None and yref is not None and bref[0] != yref[0]:
            problems.append(
                Problem(
                    claim=cid,
                    key="baseline",
                    code=ERROR,
                    category="schema",
                    detail=(f"{method} requires `baseline` ({bref[0]!r}) in the same dataset as `y` ({yref[0]!r})"),
                )
            )
        # Here `x` says which compounds are active, and `y` is the score that should find them.
        if method in PAIRED_DIFFERENCE_METHODS and same_xy:
            problems.append(
                Problem(
                    claim=cid,
                    key="y",
                    code=ERROR,
                    category="schema",
                    detail=f"{method} requires `x != y` (`x` is label and `y` is score)",
                )
            )
    elif rel.get("baseline") is not None:
        problems.append(
            Problem(
                claim=cid,
                key="baseline",
                code=ERROR,
                category="schema",
                detail=(
                    f"`baseline` applies to {', '.join(sorted(ALL_PAIRED_DIFFERENCE_METHODS))} only, not {method!r}"
                ),
            )
        )

    # The pooled methods take one spread from many small groups of repeats, for example three runs of each ligand. The
    # runs of one ligand belong together, so the group is also what gets resampled. A claim that names another
    # `resampling_unit` contradicts itself.
    if method in POOLED_METHODS:
        grp = rel.get("group")
        if not _nonempty_str(grp):
            problems.append(
                Problem(
                    claim=cid,
                    key="group",
                    code=ERROR,
                    category="schema",
                    detail=f"{method} requires a non-empty string `group` column",
                )
            )
        ru = rel.get("resampling_unit")
        if ru is not None and (not _nonempty_str(ru) or (_nonempty_str(grp) and ru != grp)):
            problems.append(
                Problem(
                    claim=cid,
                    key="resampling_unit",
                    code=ERROR,
                    category="schema",
                    detail=f"{method} requires `resampling_unit` ({ru!r}) == `group` ({grp!r})",
                )
            )
        if not same_xy:
            problems.append(
                Problem(
                    claim=cid,
                    key="y",
                    code=ERROR,
                    category="schema",
                    detail=f"{method} is a one-column method: write x = y",
                )
            )
        # How the confidence interval is made. `pool_check` answers yes or no, so it has none.
        iv = rel.get("interval")
        if iv is not None:
            if method == "pool_check":
                problems.append(
                    Problem(
                        claim=cid,
                        key="interval",
                        code=ERROR,
                        category="schema",
                        detail="pool_check is deterministic and does not take `interval`",
                    )
                )
            elif iv not in INTERVALS:
                problems.append(
                    Problem(
                        claim=cid,
                        key="interval",
                        code=ERROR,
                        category="schema",
                        detail=f"invalid interval {iv!r}; valid: {', '.join(INTERVALS)}",
                    )
                )
        # A standard error depends on the number of repeats. When the groups differ in size, this key says which mean
        # of the sizes to take.
        rm = rel.get("replicate_mean")
        if rm is not None:
            if method != "pooled_se" or rm not in REPLICATE_MEANS:
                problems.append(
                    Problem(
                        claim=cid,
                        key="replicate_mean",
                        code=ERROR,
                        category="schema",
                        detail=(
                            f"replicate_mean = {rm!r} applies to pooled_se with values {', '.join(REPLICATE_MEANS)}"
                        ),
                    )
                )

    # `binomial_count` is the share of units that passed. `p_null` is the chance to pass that it is tested against. At
    # 0 or 1 the outcome would be certain, so it has to lie in between.
    if method == "binomial_count":
        if not same_xy:
            problems.append(
                Problem(
                    claim=cid,
                    key="y",
                    code=ERROR,
                    category="schema",
                    detail="binomial_count is a one-column method: write x = y",
                )
            )
        if rel.get("p_null") is not None:
            pn = rel.get("p_null")
            if not _is_num(pn) or not math.isfinite(float(pn)) or not (0.0 < float(pn) < 1.0):
                problems.append(
                    Problem(
                        claim=cid,
                        key="p_null",
                        code=ERROR,
                        category="schema",
                        detail=f"binomial_count `p_null` must lie strictly in (0, 1), got {pn!r}",
                    )
                )
    elif rel.get("p_null") is not None:
        problems.append(
            Problem(
                claim=cid,
                key="p_null",
                code=ERROR,
                category="schema",
                detail=f"`p_null` applies to `binomial_count` only, not {method!r}",
            )
        )

    if method == "topn_recovery" and same_xy:
        # Which compounds are active and which are on the shortlist are two different columns.
        problems.append(
            Problem(
                claim=cid,
                key="y",
                code=ERROR,
                category="schema",
                detail="topn_recovery requires `x != y` (`x` active label, `y` shortlist indicator)",
            )
        )

    # `stratified_dF` corrects a free energy that was computed in one conformation for the time spent in a second one.
    # `x` says for each frame which of the two it is in, and `y` holds the difference between their free energies.
    # These come from different simulations, so from different tables. `kT` sets the energy scale and has the unit of
    # `y`.
    if method in STRATIFIED_METHODS:
        kt = rel.get("kT")
        if not _is_num(kt) or not math.isfinite(float(kt)) or float(kt) <= 0:
            problems.append(
                Problem(
                    claim=cid,
                    key="kT",
                    code=ERROR,
                    category="schema",
                    detail=f"stratified_dF requires `kT` > 0 (finite positive number), got {kt!r}",
                )
            )
        if xref is not None and yref is not None and xref[0] == yref[0]:
            problems.append(
                Problem(
                    claim=cid,
                    key="y",
                    code=ERROR,
                    category="schema",
                    detail=f"stratified_dF requires `x` and `y` in different datasets, got {xref[0]!r}",
                )
            )

    # What counts as a success in a sign test: a value that is true, or a number above zero.
    if method == "sign_test" and rel.get("event") is not None:
        if rel.get("event") not in SIGN_EVENTS:
            problems.append(
                Problem(
                    claim=cid,
                    key="event",
                    code=ERROR,
                    category="schema",
                    detail=f"sign_test `event` must be one of {', '.join(SIGN_EVENTS)}",
                )
            )

    # Values as close as `tie_tol` count as equal when they are put in order. Only the rank correlations read it.
    if rel.get("tie_tol") is not None:
        tt = rel.get("tie_tol")
        ok_tt = _is_num(tt) and math.isfinite(float(tt)) and float(tt) > 0
        if method not in TIE_TOL_METHODS or not ok_tt:
            *others, last = map(repr, TIE_TOL_METHODS)
            problems.append(
                Problem(
                    claim=cid,
                    key="tie_tol",
                    code=ERROR,
                    category="schema",
                    detail=f"tie_tol must be a positive number on method {', '.join(others)} or {last}",
                )
            )

    # How often the values are shuffled for the p value, and which claims are corrected together with this one.
    n_perm, family = rel.get("n_perm"), rel.get("family")
    if n_perm is not None and not _is_pos_int(n_perm):
        problems.append(_error(cid, "n_perm", f"n_perm must be a whole number, 1 or more, got {n_perm!r}"))
    if family is not None and (not isinstance(family, str) or not family):
        problems.append(_error(cid, "family", f"family must be a name, got {family!r}"))


def _untested(rels: list[Any], only: str | None) -> list[dict[str, Any]]:
    """The claims as `claimcheck.belief` wants to see them, each without a result, because nothing is computed yet."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rel in rels:
        if not isinstance(rel, dict):
            continue
        x, y = (_resolve_ref(rel.get(key), only) for key in ("x", "y"))
        x_name = f"{x[0]}.{x[1]}" if x else str(rel.get("x") or "")
        y_name = f"{y[0]}.{y[1]}" if y else str(rel.get("y") or "")
        cid = str(rel["id"]) if _nonempty_str(rel.get("id")) else ""
        # Two claims with one id are an error already, and the graph would stop at the second.
        if cid and cid in seen:
            continue
        seen.add(cid)
        if x_name and y_name:
            rows.append({"id": cid, "x": x_name, "y": y_name, "status": "untested", "why": ""})
    return rows


def _validate_belief(
    root: Path,
    doc: dict[str, Any],
    rels: list[Any],
    only: str | None,
    problems: list[Problem],
) -> None:
    """Check the `[belief]` table by building its graph, as `claimcheck.belief` does, but without any verdict."""
    belief = doc.get("belief")
    if belief is None:
        return
    if not isinstance(belief, dict):
        problems.append(_error("belief", "belief", "[belief] must be a table", "belief_schema"))
        return
    # A belief can name the claim that tests it, and the graph refuses a name that no claim has. So it gets all claims.
    claims = _untested(rels, only)
    try:
        recomputed = BeliefGraph._index({"relationships": claims})
        BeliefGraph.from_dict(belief, recomputed=recomputed, siblings=root.resolve().parent)
    except BeliefError as exc:
        # A belief can be settled in another project (`defined_in`). If that one has no verdicts yet, it has to run
        # first, and nothing is wrong here.
        if "claims.json, which does not exist" in str(exc):
            problems.append(Problem(claim="belief", key="belief", code=PENDING, detail=str(exc)))
        else:
            problems.append(_error("belief", "belief", str(exc), "belief_schema"))
    # A value of the wrong kind, such as a number where a list belongs.
    except (TypeError, ValueError, KeyError) as exc:
        problems.append(_error("belief", "belief", str(exc), "belief_schema"))


def _is_pos_int(val: Any) -> TypeGuard[int]:
    """Whether the value is a whole number above zero. True is not one, although Python counts it as 1."""
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _research_error(key: str, detail: str) -> Problem:
    """An error in the `[research]` table."""
    return _error("research", key, detail, "research_schema")


def _brief_problems(roles: Any) -> list[Problem]:
    """What is wrong with `[research.roles]`, which describes what each kind of agent does.

    Only the list of what a subagent has to be told before it starts is checked.
    """
    if not isinstance(roles, dict):
        return [_research_error("research.roles", "[research.roles] must be a table")]
    subagent = roles.get("subagent")
    if subagent is not None and not isinstance(subagent, dict):
        return [_research_error("research.roles.subagent", "[research.roles.subagent] must be a table")]
    if subagent is None or "required_brief_fields" not in subagent:
        return []
    key, fields = "research.roles.subagent.required_brief_fields", subagent["required_brief_fields"]
    if not isinstance(fields, list) or not all(_nonempty_str(field) for field in fields):
        return [_research_error(key, "required_brief_fields must be a list of non-empty strings")]
    # The four parts are those of the article that `_validate_research` names.
    missing = sorted({"objective", "output_format", "tools_and_sources", "task_boundaries"} - set(fields))
    if missing:
        detail = "required_brief_fields missing required delegation field(s): " + ", ".join(missing)
        return [_research_error(key, detail)]
    return []


def _effort_problems(effort: Any) -> list[Problem]:
    """What is wrong with `[research.effort_scaling]`, which says how much work a question may cost."""
    if not isinstance(effort, dict):
        return [_research_error("research.effort_scaling", "[research.effort_scaling] must be a table")]
    # A question is simple, a comparison, or complex. Two keys in one pair of brackets are the lowest and the highest
    # number, so the first cannot be larger than the second.
    calls = ("min_tool_calls_per_subagent", "max_tool_calls_per_subagent")
    agents = ("min_subagents", "max_subagents")
    tiers: dict[str, tuple[tuple[str, ...], ...]] = {
        "simple": (("min_tool_calls", "max_tool_calls"), ("max_agents",)),
        "comparison": (agents, calls),
        "complex": (agents, calls, ("wave_size",)),
    }
    problems: list[Problem] = []
    for tier, groups in tiers.items():
        if tier not in effort:
            continue
        name, limits = f"research.effort_scaling.{tier}", effort[tier]
        if not isinstance(limits, dict):
            problems.append(_research_error(name, f"[{name}] must be a table"))
            continue
        for group in groups:
            given = [key for key in group if key in limits]
            wrong = [key for key in given if not _is_pos_int(limits[key])]
            for key in wrong:
                detail = f"[{name}].{key} must be a positive integer, got {limits[key]!r}"
                problems.append(_research_error(f"{name}.{key}", detail))
            if len(given) == 2 and not wrong and limits[group[0]] > limits[group[1]]:
                detail = f"[{name}] has {group[0]}={limits[group[0]]} > {group[1]}={limits[group[1]]}"
                problems.append(_research_error(name, detail))
    return problems


def _validate_research(root: Path, doc: dict[str, Any], problems: list[Problem]) -> None:
    """Check the `[research]` table. A project has one when several AI agents share its work.

    `claimcheck.scaffold` writes the table. The idea is from "How we built our multi-agent research system",
    https://www.anthropic.com/research/multi-agent-research-system: one agent plans and hands out the work.
    """
    if "research" not in doc:
        return
    table = doc["research"]
    if not isinstance(table, dict):
        problems.append(_research_error("research", "[research] must be a table"))
        return
    if "pattern" in table and table["pattern"] != "orchestrator-worker":
        detail = f"[research].pattern must be 'orchestrator-worker', got {table['pattern']!r}"
        problems.append(_research_error("research.pattern", detail))

    # The files that the agents share. They have to be inside the project, or a copy of it would lack them.
    inside = root.resolve()
    for key in ("memory", "subagent_log", "artifacts_dir", "citation_gate"):
        if key not in table:
            continue
        if not _nonempty_str(table[key]):
            detail = f"[research].{key} must be a non-empty relative path string"
            problems.append(_research_error(f"research.{key}", detail))
            continue
        path = Path(table[key])
        if path.is_absolute() or ".." in path.parts or not (inside / path).resolve().is_relative_to(inside):
            detail = f"[research].{key} ({table[key]!r}) must stay inside the project root"
            problems.append(_research_error(f"research.{key}", detail))

    # How many agents may work at the same time, and how many tools each should use at once.
    for key in ("max_parallel_subagents", "min_parallel_tools"):
        if key in table and not _is_pos_int(table[key]):
            detail = f"[research].{key} must be a positive integer, got {table[key]!r}"
            problems.append(_research_error(f"research.{key}", detail))

    if "roles" in table:
        problems += _brief_problems(table["roles"])
    if "effort_scaling" in table:
        problems += _effort_problems(table["effort_scaling"])


def _method_of(cid: str, rel: dict) -> tuple[str | None, list[Problem]]:
    """The method of a claim, or None if there is no such method, and what is wrong with it or with `kind`."""
    method, kind = rel.get("method"), rel.get("kind")
    if not _nonempty_str(method):
        return None, []
    if method not in ESTIMATORS:
        detail = f"unknown method {method!r}. Valid methods: {', '.join(sorted(ESTIMATORS))}"
        return None, [_error(cid, "method", detail, "unknown_method", method)]
    needed = ESTIMATORS[method][1]
    if _nonempty_str(kind) and kind != needed:
        detail = f"method {method!r} requires kind = {needed!r}, got {kind!r}"
        return method, [_error(cid, "kind", detail, "kind_mismatch", kind)]
    return method, []


def _join_problems(
    cid: str,
    join: Any,
    xref: tuple[str, str],
    yref: tuple[str, str],
    bref: tuple[str, str] | None,
    specs: dict[str, dict],
    info: dict[str, _Found],
) -> list[Problem]:
    """What is wrong with `join`, the column that says which row of one table belongs to which row of the other."""
    if join is None or join == "":
        detail = f"{xref[0]!r} and {yref[0]!r} are different datasets and no `join` key is declared"
        return [Problem(claim=cid, key="join", code=WARNING, category="missing_join", detail=detail)]
    if not _nonempty_str(join):
        return [_error(cid, "join", f"`join` must be a non-empty string column name, got {join!r}")]
    if xref[0] not in info or yref[0] not in info:
        return []
    # Each of the two tables needs the column, as far as they are on disk.
    absent = [
        problem
        for did in (xref[0], yref[0])
        if info[did][1]
        for problem in _column_problems(cid, "join", f"{did}.{join}", did, specs, info)
    ]
    if absent:
        return absent
    # A joined row has one value for each name, and it is that of the table of x. If this table also has a column with
    # the name of y, the claim would compare x with a neighbour in its own table.
    in_both = info[xref[0]][0] & info[yref[0]][0]
    baseline = bref[1] if bref is not None and bref[0] == yref[0] else None
    clash = join_collision(in_both, join, yref[1], baseline)
    if not clash:
        return []
    key, column = clash
    return [
        Problem(
            claim=cid,
            key=key,
            code=ERROR,
            category="join_collision",
            dataset=yref[0],
            name=column,
            detail=join_collision_message(column, xref[0], yref[0]),
        )
    ]


def _missing_units(
    cid: str,
    refs: dict[str, tuple[str, str] | None],
    specs: dict[str, dict],
    info: dict[str, _Found],
    declared: dict[tuple[str, str], dict],
) -> list[Problem]:
    """A warning for each column of a claim that has no unit, and only one if the claim names the column twice.

    A column that its table does not have, and a unit that is blank, are errors already and get no warning as well.
    """
    without: dict[tuple[str, str], str] = {}
    for key, ref in refs.items():
        if ref is None or ref[0] not in specs or declared.get(ref, {}).get("unit") is not None:
            continue
        cols, present, _, _ = info[ref[0]]
        if ref[1] in cols or not present:
            without.setdefault(ref, key)
    return [
        Problem(
            claim=cid,
            key=key,
            code=WARNING,
            category="missing_unit",
            dataset=did,
            name=column,
            detail=(
                f"no unit declared for {did}.{column}, so this claim will be 'unverifiable'. "
                + (
                    "Add `unit` to its [[variables]] block"
                    if (did, column) in declared
                    else f'Add a [[variables]] block with dataset = "{did}", name = "{column}" and its unit'
                )
            ),
        )
        for (did, column), key in without.items()
    ]


def _datasets_named(rel: dict, only: str | None) -> dict[str, str]:
    """The dataset that each of `x`, `y` and `baseline` is in. A key for which that is not clear is left out."""
    named = {}
    for key in COLUMN_KEYS:
        text = rel.get(key)
        if isinstance(text, str) and "." in text:
            named[key] = text.partition(".")[0]
        elif isinstance(text, str) and text and only is not None:
            named[key] = only
    return named


def _column_problems(
    cid: str, key: str, text: str, did: str | None, specs: dict[str, dict], info: dict[str, _Found]
) -> list[Problem]:
    """What is wrong with the column that `x`, `y` or `baseline` names. `did` is its dataset, or None if unclear."""
    if did is None:
        detail = (
            f"{text!r} does not say which dataset it is in, and this project "
            f"declares {len(specs)} of them, so the reference is ambiguous"
        )
        return [_error(cid, key, detail, AMBIGUOUS_REF, text)]
    if did not in specs:
        detail = f"names dataset {did!r}, which is not declared. Declared: {', '.join(sorted(specs)) or 'none'}"
        return [_error(cid, key, detail, NO_DATASET, did)]
    # Without the file nothing can be said about the column. If it is there and cannot be read, that is an error. If it
    # is not there, `_validate_datasets` has said so already.
    column = text.partition(".")[2] if "." in text else text
    cols, present, _, unreadable = info[did]
    if not present and unreadable:
        detail = f"dataset {did!r} could not be read: {', '.join(unreadable)}"
        return [_error(cid, key, detail, "unreadable", column)]
    if not present or column in cols:
        return []
    category, words = _categorise(column, cols, {d: info[d][0] for d in specs if d != did})
    detail = f"column {column!r} is not in dataset {did!r} ({len(cols)} columns in {', '.join(present)}){words}"
    return [_error(cid, key, detail, category, column)]


def _bare_column_problems(
    cid: str, key: str, column: str, tables: list[str], specs: dict[str, dict], info: dict[str, _Found]
) -> list[Problem]:
    """What is wrong with a column that a claim names without a dataset, to be looked up in all of `tables`."""
    declared = [did for did in tables if did in specs]
    # `x` and `y` already have an error if they name a dataset that is not declared.
    if not declared:
        return []
    present = [did for did in declared if info[did][1]]
    if any(column in info[did][0] for did in present):
        return []
    # A table that is not there yet may be the one with the column.
    if len(present) < len(declared):
        unreadable = [file for did in declared for file in info[did][3]]
        if unreadable:
            detail = f"{column!r} cannot be checked because dataset file could not be read: {', '.join(unreadable)}"
            return [_error(cid, key, detail, "unreadable", column)]
        return []
    # None of them has the column. Look for one with nearly the same name, so that the message can say what to write.
    there = {name for did in declared for name in info[did][0]}
    category, words = _categorise(column, there, {d: info[d][0] for d in specs if d not in tables})
    detail = f"{key} {column!r} is not a column of {', '.join(tables)}{words}"
    return [_error(cid, key, detail, category, column)]


def _claim_problems(
    cid: str,
    rel: dict,
    specs: dict[str, dict],
    info: dict[str, _Found],
    declared: dict[tuple[str, str], dict],
    only: str | None,
) -> list[Problem]:
    """What is wrong with one claim, apart from its id.

    `specs` holds the `[[datasets]]` blocks by their id, `info` what was found in their files, and `declared` the
    `[[variables]]` blocks by dataset and column. `only` is the dataset of a project that has a single one.
    """
    problems: list[Problem] = []
    # What every claim needs, and keys that look misspelt.
    for key in ("x", "y", "kind", "method"):
        if not _nonempty_str(rel.get(key)):
            problems.append(_error(cid, key, f"claim {cid!r} must declare a non-empty string `{key}`"))
    problems += _misspelt(cid, misspelt_keys(rel))

    # The method, what is claimed, and the keys that only this method has.
    method, found = _method_of(cid, rel)
    problems += found
    _validate_claimed_fields(cid, rel, method, problems)
    xref, yref, bref = (_resolve_ref(rel.get(key), only) for key in COLUMN_KEYS)
    # A claim without a `resampling_unit` takes the one of its dataset.
    named = _datasets_named(rel, only)
    x_spec, y_spec = (specs.get(named.get(key, ""), {}) for key in ("x", "y"))
    unit = declared_unit(rel, x_spec, y_spec) or None
    if method is not None:
        _validate_method_specific(cid, {**rel, "resampling_unit": unit}, method, xref, yref, bref, problems)

    # A claim over two tables needs `join`. Only `stratified_dF` reads two tables without lining them up.
    if xref is not None and yref is not None and xref[0] != yref[0] and method not in STRATIFIED_METHODS:
        problems += _join_problems(cid, rel.get("join"), xref, yref, bref, specs, info)

    # Without the units `relate` answers "unverifiable", so say now which columns still need a `[[variables]]` block.
    refs = {"x": xref, "y": yref}
    if method in ALL_PAIRED_DIFFERENCE_METHODS:
        refs["baseline"] = bref
    problems += _missing_units(cid, refs, specs, info, declared)

    # Do the columns exist? `x`, `y` and `baseline` say themselves which table to look in.
    for key in COLUMN_KEYS:
        text = rel.get(key)
        if isinstance(text, str) and text:
            problems += _column_problems(cid, key, text, named.get(key), specs, info)
    # The other keys name a column alone.
    columns = {key: rel.get(key) for key in UNIT_KEYS} | {"resampling_unit": unit}
    # Any table of the claim may have such a column, and if the claim names no table, all are searched. But
    # `stratified_dF` does not join its two tables, so there each key belongs to one of them.
    only_in = {"y_resampling_unit": "y", "offset": "y"}
    if method in STRATIFIED_METHODS:
        only_in["resampling_unit"] = "x"
        columns["y_resampling_unit"] = columns["y_resampling_unit"] or y_spec.get("resampling_unit")
    for key, text in columns.items():
        if isinstance(text, str) and text:
            side = only_in.get(key)
            tables = [named[side]] if side in named else sorted(set(named.values())) or sorted(specs)
            problems += _bare_column_problems(cid, key, text, tables, specs, info)
        elif key == "resampling_unit" and text:
            problems.append(_error(cid, key, f"`{key}` must be the name of a column, got {text!r}"))

    # What else `relate` cannot read. A wrong key of a family is a warning, because the claim still gets its verdict.
    if not isinstance(rel.get("evidence", {}), dict):
        detail = f'`evidence` must be a table such as {{ source = "..." }}, got {rel["evidence"]!r}'
        problems.append(_error(cid, "evidence", detail))
    wrong = _family_rule(rel["family"], [rel])[2] if _nonempty_str(rel.get("family")) else None
    if wrong:
        problems.append(Problem(claim=cid, key="family", code=WARNING, category="schema", detail=wrong))
    return problems


def _validate_relationships(
    doc: dict[str, Any],
    specs: dict[str, dict],
    info: dict[str, _Found],
    declared: dict[tuple[str, str], dict],
    only: str | None,
    problems: list[Problem],
) -> list[Any]:
    """Check every `[[relationships]]` block. Each of them is a claim. Returns the blocks."""
    rels = _blocks(doc, "relationships", problems)
    seen: set[str] = set()
    for idx, rel in enumerate(rels):
        place = f"relationships[{idx}]"
        if not isinstance(rel, dict):
            problems.append(_error(place, "relationships", f"{place} must be a table"))
            continue
        # What to call this claim in the messages. A claim can do without an id, but two claims cannot share one.
        if "id" not in rel:
            cid = "<no id>"
        elif not _nonempty_str(rel["id"]):
            cid = place
            problems.append(_error(cid, "id", "relationship `id` must be a non-empty string"))
        else:
            cid = rel["id"]
            if cid in seen:
                detail = f"duplicate relationship id {cid!r}; every claim id must be unique"
                problems.append(_error(cid, "id", detail, "duplicate_id", cid))
            seen.add(cid)
        problems += _claim_problems(cid, rel, specs, info, declared, only)
    return rels


def _read_declaration(root: Path, context_text: str | None) -> tuple[dict[str, Any], Problem | None]:
    """What `context.toml` says, or `context_text` in its place, and the error if it cannot be read."""
    ctx = root / "context.toml"
    if context_text is None:
        if not ctx.is_file():
            return {}, Problem(claim="", key="", code=ERROR, detail=f"no context.toml in {root}")
        try:
            context_text = ctx.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return {}, _error("", "context.toml", f"could not read {ctx}: {exc}", "unreadable")
    try:
        return tomllib.loads(context_text), None
    except tomllib.TOMLDecodeError as exc:
        return {}, _error("", "context.toml", f"invalid TOML syntax in {ctx}: {exc}", "toml_syntax")


def validate(root: Path | str, *, context_text: str | None = None) -> dict[str, Any]:
    """Check the `context.toml` of one project, and the columns it names against the tables on disk.

    Parameters
    ----------
    root : Path or str
        The folder of the project.
    context_text : str, optional
        Check this text and not the file. The MCP server tries out a new claim this way before it writes anything.

    Returns
    -------
    dict
        `problems` is the list of findings (see `Problem`). `n_errors`, `n_warnings` and `n_pending` count them,
        `n_claims` and `n_datasets` count what was looked at, and `root` is the folder.

    Examples
    --------
    >>> result = validate(".", context_text='[project]\\nname = ""\\n')
    >>> result["n_errors"], result["problems"][0]["detail"]
    (1, '[project].name must be a non-empty string')
    """
    root = Path(root)
    doc, unreadable = _read_declaration(root, context_text)
    # Without a declaration there is nothing else to check, and the answer is this one error. It has the same keys as
    # any other answer, so nobody who calls this needs a special case.
    if unreadable is not None:
        return dict(
            root=str(root),
            problems=[unreadable],
            n_claims=0,
            n_datasets=0,
            n_errors=1,
            n_warnings=0,
            n_pending=0,
        )

    # The project, its tables and their columns come first, because the claims are compared with them.
    problems: list[Problem] = []
    _validate_project(doc, problems)
    specs, info = _validate_datasets(root, doc, problems)
    declared = _validate_variables(doc, specs, problems)
    only = next(iter(specs)) if len(specs) == 1 else None
    rels = _validate_relationships(doc, specs, info, declared, only, problems)

    # The two parts that not every project has.
    _validate_belief(root, doc, rels, only, problems)
    _validate_research(root, doc, problems)

    count = Counter(p["code"] for p in problems)
    return dict(
        root=str(root),
        n_claims=len(rels),
        n_datasets=len(specs),
        problems=problems,
        n_errors=count[ERROR],
        n_warnings=count[WARNING],
        n_pending=count[PENDING],
    )


def report(result: dict, stream: TextIO | None = None) -> None:
    """Print the findings: the errors, the warnings, what is pending, and one line that counts them all.

    Parameters
    ----------
    result : dict
        What `validate` returned.
    stream : file
        Where to print. The default is the standard output.
    """
    # Looked up here and not in the line of `def`, which runs only once. The output can be redirected after that.
    stream = sys.stdout if stream is None else stream
    errs = [p for p in result["problems"] if p["code"] == ERROR]
    warns = [p for p in result["problems"] if p["code"] == WARNING]
    pend = [p for p in result["problems"] if p["code"] == PENDING]
    for p in errs:
        print(f"  ERROR   {p['claim']}  [{p['key']}] {p['detail']}", file=stream)
    for p in warns:
        print(f"  WARN    {p['claim']}  [{p['key']}] {p['detail']}", file=stream)
    for p in pend:
        print(f"  pending {p['claim']}  [{p['key']}] {p['detail']}", file=stream)
    w_str = f", {len(warns)} warning(s)" if warns else ""
    print(
        f"{len(errs)} error(s){w_str}, {len(pend)} pending, over {result['n_claims']} claim(s) "
        f"and {result['n_datasets']} dataset(s) in {result['root']}",
        file=stream,
    )


def sweep(
    trees: Iterable[str | Path], skip: tuple[str, ...] = ("/.snakemake/", "/pending/", "/fixture/")
) -> dict[str, dict[str, Any]]:
    """Validate every project below some folders.

    Parameters
    ----------
    trees : iterable of str or Path
        The folders in which to look for `context.toml`. One that does not exist is left out.
    skip : tuple of str
        Leave out a file if its path contains one of these, such as the folder that Snakemake keeps for itself.

    Returns
    -------
    dict
        For the full path of each project, what `validate` returned.
    """
    out: dict[str, dict[str, Any]] = {}
    for t in trees:
        root = Path(t)
        if not root.is_dir():
            continue
        for ctx in sorted(root.rglob("context.toml")):
            s = str(ctx)
            if any(k in s for k in skip):
                continue
            # Two of the folders can overlap, or a link can lead to the same project. It counts once.
            real = ctx.parent.resolve()
            if str(real) in out:
                continue
            out[str(real)] = validate(real)
    return out


def baseline_from(results: dict) -> dict[str, int]:
    """Count the errors of each project, for `against_baseline` to compare with later.

    Parameters
    ----------
    results : dict
        What `sweep` returned.

    Returns
    -------
    dict
        The number of errors for each project that has any.

    Examples
    --------
    >>> baseline_from({"/projects/solubility": {"n_errors": 2}, "/projects/binding": {"n_errors": 0}})
    {'/projects/solubility': 2}
    """
    return {k: v.get("n_errors", 0) for k, v in sorted(results.items()) if v.get("n_errors")}


def against_baseline(result: dict, baseline: dict) -> tuple[int, str]:
    """Say how many errors of a project are new, compared with a recorded number.

    Somebody who starts to use this check on many old projects cannot repair them all on the first day. So the errors
    that are there can be recorded once, and from then on only a new error stops a project. Only the number is
    compared: if one error is repaired and another one made, this does not see it.

    Parameters
    ----------
    result : dict
        What `validate` returned for the project.
    baseline : dict
        The recorded number of errors for each project, from `baseline_from`. A project that is not in it had none.

    Returns
    -------
    tuple
        The number of new errors, and a sentence about them. It is empty if the project has no errors at all.

    Examples
    --------
    >>> result = {"root": "/projects/solubility", "n_errors": 2}
    >>> against_baseline(result, {"/projects/solubility": 2})
    (0, '2 error(s), all in the recorded baseline for this directory')
    >>> against_baseline(result, {})[0]
    2
    """
    root = str(Path(result["root"]).resolve())
    was = int(baseline.get(root, 0))
    now = int(result.get("n_errors", 0))
    if now <= was:
        return 0, ("" if not now else f"{now} error(s), all in the recorded baseline for this directory")
    return now - was, f"{now - was} NEW error(s): this directory had {was} in the baseline and has {now} now."


def _record(path: Path, results: dict[str, dict[str, Any]]) -> None:
    """Write the number of errors of each project to `path`, and all errors to a table beside it."""
    base = baseline_from(results)
    atomic_write_text(path, json.dumps(base, indent=2, sort_keys=True) + "\n")
    # The numbers do not say what to repair. So the table has a line for each error, with the category that says which
    # kind of repair it needs.
    table = path.with_name(path.stem + "_backlog.tsv")
    errors = [(root, p) for root, res in sorted(results.items()) for p in res["problems"] if p["code"] == ERROR]
    lines = ["directory\tclaim\tkey\tcategory\tname\tdetail"]
    for root, p in errors:
        # A line break or a tab in the text would break the table.
        detail = " ".join(str(p.get("detail", "")).split())
        fields = (root, p.get("claim", ""), p.get("key", ""), p.get("category", ""), str(p.get("name", "")), detail)
        lines.append("\t".join(fields))
    atomic_write_text(table, "\n".join(lines) + "\n")
    print(f"wrote {path} with {len(base)} directory(ies), {sum(base.values())} recorded error(s)")
    count = Counter(p.get("category", "?") for _, p in errors)
    print(f"wrote {table}: " + ", ".join(f"{n} {category}" for category, n in sorted(count.items())))


def _print_tree(results: dict[str, dict[str, Any]], as_json: bool) -> None:
    """Print how many errors each of many projects has. Validate one of them alone to see what they are."""
    if as_json:
        counts = ("n_errors", "n_warnings", "n_pending", "n_claims")
        print(json.dumps({root: {key: res[key] for key in counts} for root, res in results.items()}, indent=2))
        return
    for root, res in sorted(results.items()):
        if res["n_errors"]:
            print(f"  {res['n_errors']:4d} error(s)  {root}")
    print(f"{sum(res['n_errors'] for res in results.values())} error(s) over {len(results)} directory(ies)")


@command
def main(argv: list[str] | None = None) -> int:
    """The command `python -m claimcheck.validate`.

    Its exit status is 1 only if `--check` was asked for, and 2 if a file cannot be used.
    """
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.validate",
        description="Find mistakes in context.toml, such as a misspelt key or a column that does not exist.",
    )
    ap.add_argument("root", type=Path, nargs="?", help="the folder of the project")
    ap.add_argument("--check", action="store_true", help="exit 1 if there is an error")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument(
        "--baseline", type=Path, help="a file with known error counts; --check then fails only if there are more"
    )
    ap.add_argument("--tree", action="append", help="check every project below this folder instead of one")
    ap.add_argument("--write-baseline", type=Path, help="with --tree, write that file")
    a = ap.parse_args(argv)
    # A baseline file that is not there counts as empty, and then every error is new.
    baseline = read_json(a.baseline) if a.baseline and a.baseline.is_file() else {}

    # Many projects at once, to record their errors or to count them.
    if a.tree:
        results = sweep(a.tree)
        if a.write_baseline:
            _record(a.write_baseline, results)
            return 0
        _print_tree(results, a.json)
        new = sum(against_baseline(res, baseline)[0] for res in results.values())
        if a.baseline and not a.json:
            print(f"{new} of them are not in the baseline")
        return 1 if a.check and new else 0

    # One project.
    if a.root is None:
        ap.error("name the folder of a project, or use --tree")
    result = validate(a.root)
    if a.json:
        print(json.dumps(result, indent=2))
    else:
        report(result)
    if not a.check:
        return 0
    if a.baseline:
        new, why = against_baseline(result, baseline)
        if why:
            print(("BLOCKED: " if new else "known baseline: ") + why)
        return 1 if new else 0
    return 1 if result.get("n_errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
