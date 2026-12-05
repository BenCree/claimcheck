"""Refuse a claim that names a column which is not there, before it is ever adjudicated.

    python -m claimcheck.validate <experiment-dir>            # report
    python -m claimcheck.validate <experiment-dir> --check    # exit 1 on any error
    python -m claimcheck.validate <experiment-dir> --json     # machine-readable

WHY THIS IS A MODULE AND NOT A RULE IN A DOCUMENT. `docs/RULES.md` has carried the instruction since
2026-11-18, first in the list of six registration guards: "Confirm the `resampling_unit` names an
actual column, not a unit that merely exists." It was written after `CYS1` and `CYS2` came back with
a null estimate because "cysteine" was a concept and not a column, and the note records that the
author then failed the same guard on the next claim. It has gone on failing. A claim that names a
missing column does not announce itself: `relate` returns `unverifiable` with a null estimate, which
is indistinguishable at a glance from a design that could not resolve, so the claim looks asked and
answered when it was never evaluated at all.

An instruction that is only written down is not enforced. This makes it checkable and, through the
`check_claims` rule, blocking.

WHAT IS AN ERROR AND WHAT IS NOT, because a check that refuses everything stops being consulted.

  error      the dataset's file EXISTS and does not have the column, or context.toml violates the
             schema. Nothing can fix this but editing the declaration or the rule, and no verdict
             read off it means anything.
  warning    missing [[variables]] unit declaration or missing cross-dataset `join` key; reported
             without failing legacy column-only fixtures.
  pending    the dataset's file is not on disk yet. The rule that writes it has not run, which is
             work not done rather than a defect, and `RULES.md` is explicit that the two must not
             be reported alike.
  skipped    a bare column name in a project with one dataset, which `relate` resolves itself.

Only errors set the exit status. A directory mid-build reports `pending` and passes.

WHAT IS CHECKED. Schema structure (`[project]`, `[[datasets]]`, `[[variables]]`,
`[[relationships]]`, `[belief]`), non-empty CSV data rows when files exist on disk, and every key
of a relationship that names a column: `x`, `y`, `baseline`, `group`, `protocol`, `offset`, and
`resampling_unit` and `y_resampling_unit`, which are columns too and are the ones the original
guard was written about. A resampling unit is looked for in every dataset the claim reads, because
a joined claim may legitimately carry it on either side.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tomllib
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypeGuard

from claimcheck._io import atomic_write_text
from claimcheck.belief import BeliefError, BeliefGraph
from claimcheck.datasets import COMPUTED, LEVELS, MANUAL, DatasetError, canonical_level
from claimcheck.relate import (
    ALL_PAIRED_DIFFERENCE_METHODS,
    ALPHA_METHODS,
    ESTIMATORS,
    INTERVALS,
    PAIRED_DIFFERENCE_METHODS,
    POOLED_METHODS,
    REPLICATE_MEANS,
    SIGN_EVENTS,
    STRATIFIED_METHODS,
)

#: Keys whose value is a QUALIFIED reference, `dataset.column`, or a bare name where the project
#: declares exactly one dataset. These are the ones `relate._ref` resolves, and a bare name with two
#: datasets is genuinely ambiguous there.
COLUMN_KEYS = ("x", "y", "baseline")

#: Keys whose value is a BARE column name looked up in the claim's own dataset rows, never
#: qualified. `relate` reads `group`, `protocol` and `offset` straight off the loaded rows, and
#: `resampling_unit` the same way, so requiring `dataset.` on them is an error in this checker and
#: not in the claim.
#:
#: THE FIRST VERSION OF THIS FILE PUT group, protocol AND offset IN THE LIST ABOVE, and so reported
#: 127 ambiguity errors across the corpus that were not errors at all: 98 on `group`, 29 on
#: `protocol`. That is the same defect this module exists to catch, one rule applied to keys whose
#: semantics differ, and the same shape RULES.md already records as "a check reused for a new
#: purpose is a new check and has not been validated". The real total was 85, not 224.
UNIT_KEYS = ("resampling_unit", "y_resampling_unit", "group", "protocol", "offset")

ERROR, WARNING, PENDING, SKIPPED = "error", "warning", "pending", "skipped"

#: WHY an error is an error, computed from the declarations rather than guessed, because the three
#: kinds want three different repairs and lumping them into one backlog is how a backlog stops being
#: worked.
#:
#:   near_miss         a column of the SAME dataset starts the same way: `case` against `case_id`. A
#:                     misspelling. One-line repair, and 41 of these were burned down on 2026-11-26.
#:   wrong_dataset     the name IS a column, of a DIFFERENT declared dataset. The claim is reading
#:                     the wrong table, or x and y point somewhere the unit does not live. Repair is
#:                     to say which dataset, and it needs someone who knows what the claim meant.
#:   absent_everywhere the name is in no declared dataset and no rule writes it. THIS IS THE
#:                     CATCH-ALL and it is not a defect in the claim: it is a claim registered
#:                     against a table that was never produced. RULES.md already names its home,
#:                     "claims not yet backed by a rule live in context.pending.toml and move when
#:                     the rule does", so the repair is to move the claim, not to edit it.
#:   ambiguous_ref     a bare column name in a project with several datasets. `relate` refuses it
#:                     rather than picking whichever dataset came first, so the repair is to write
#:                     dataset.column.
#:   no_dataset        the claim names a dataset that is not declared at all.
NEAR_MISS, WRONG_DATASET, ABSENT = "near_miss", "wrong_dataset", "absent_everywhere"
AMBIGUOUS_REF, NO_DATASET = "ambiguous_ref", "no_dataset"


def _categorise(name: str, expected: set, elsewhere: dict) -> tuple[str, str]:
    """(category, detail fragment) for a name that is not in the dataset(s) it should be in."""
    others = sorted(d for d, cols in elsewhere.items() if name in cols)
    if others:
        return WRONG_DATASET, f"but it IS a column of {', '.join(others)}"
    near = sorted(c for c in expected if c.lower().startswith(name.lower()[:4]))[:4]
    if near:
        return NEAR_MISS, f"Did you mean {', '.join(repr(n) for n in near)}?"
    return ABSENT, (
        "and no declared dataset has it, so no rule writes it: this claim is registered "
        "against a table that does not exist and belongs in context.pending.toml"
    )


def _is_num(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _nonempty_str(val: Any) -> TypeGuard[str]:
    return isinstance(val, str) and bool(val.strip())


class Problem(dict):
    """One finding, as a plain dict so it serialises without ceremony."""


def _headers(root: Path, spec: dict) -> tuple[set[str], list[str], list[str], list[str], list[str]]:
    """(columns, present, missing, unreadable, header_only) for one declared dataset."""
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
        if not p.stat().st_size:
            present.append(rel)
            continue
        try:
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
    proj = doc.get("project")
    if not isinstance(proj, dict):
        problems.append(Problem(
            claim="", key="project", code=ERROR, category="schema",
            detail="context.toml must declare a [project] table",
        ))
        return
    if not _nonempty_str(proj.get("name")):
        problems.append(Problem(
            claim="", key="project.name", code=ERROR, category="schema",
            detail="[project].name must be a non-empty string",
        ))
    if "license" in proj and "licence" in proj:
        us = str(proj["license"]).strip()
        uk = str(proj["licence"]).strip()
        if us != uk:
            problems.append(Problem(
                claim="", key="project.license", code=ERROR, category="schema",
                detail=(
                    f"[project] declares conflicting license={proj['license']!r} and "
                    f"licence={proj['licence']!r}; keep only `license`"
                ),
            ))


def _validate_datasets(
    root: Path, doc: dict[str, Any], problems: list[Problem]
) -> tuple[dict[str, dict], dict[str, tuple[set[str], list[str], list[str], list[str]]]]:
    raw_ds = doc.get("datasets")
    if raw_ds is not None and not isinstance(raw_ds, list):
        problems.append(Problem(
            claim="", key="datasets", code=ERROR, category="schema",
            detail="`datasets` must be an array of [[datasets]] tables",
        ))
        raw_ds = []
    specs: dict[str, dict] = {}
    seen_ids: set[str] = set()
    info: dict[str, tuple[set[str], list[str], list[str], list[str]]] = {}

    for idx, d in enumerate(raw_ds or []):
        if not isinstance(d, dict):
            problems.append(Problem(
                claim=f"datasets[{idx}]", key="datasets", code=ERROR, category="schema",
                detail=f"datasets[{idx}] must be a table",
            ))
            continue
        raw_id = d.get("id")
        label = raw_id if _nonempty_str(raw_id) else f"datasets[{idx}]"
        if not _nonempty_str(raw_id):
            problems.append(Problem(
                claim=label, key="datasets.id", code=ERROR, category="schema",
                detail=f"{label} must declare a non-empty string `id`",
            ))
        else:
            did = str(raw_id)
            if did in seen_ids:
                problems.append(Problem(
                    claim=did, key="datasets.id", code=ERROR, category="duplicate_id",
                    name=did, detail=f"duplicate dataset id {did!r}",
                ))
            else:
                seen_ids.add(did)
                specs[did] = d

        origin = d.get("origin")
        if origin not in (COMPUTED, MANUAL):
            problems.append(Problem(
                claim=label, key="datasets.origin", code=ERROR, category="schema",
                detail=(
                    f"dataset {label!r} has invalid origin {origin!r}; "
                    f"must be {COMPUTED!r} or {MANUAL!r}"
                ),
            ))

        files = d.get("files")
        if (
            not isinstance(files, list)
            or not files
            or not all(_nonempty_str(f) for f in files)
        ):
            problems.append(Problem(
                claim=label, key="datasets.files", code=ERROR, category="schema",
                detail=(
                    f"dataset {label!r} must declare `files` as a non-empty list of path strings"
                ),
            ))

        if d.get("level") is not None:
            lvl = d.get("level")
            if not isinstance(lvl, str):
                problems.append(Problem(
                    claim=label, key="datasets.level", code=ERROR, category="schema",
                    detail=f"dataset {label!r} level {lvl!r} must be one of {', '.join(LEVELS)}",
                ))
            else:
                try:
                    canonical_level(lvl)
                except DatasetError as exc:
                    problems.append(Problem(
                        claim=label, key="datasets.level", code=ERROR, category="schema",
                        detail=str(exc),
                    ))

        if origin == MANUAL:
            missing_req: list[str] = []
            if not _nonempty_str(d.get("source")):
                missing_req.append("source")
            ret = d.get("retrieved")
            if not (_nonempty_str(ret) or isinstance(ret, (date, datetime))):
                missing_req.append("retrieved")
            if not _nonempty_str(d.get("sha256")):
                missing_req.append("sha256")
            if missing_req:
                problems.append(Problem(
                    claim=label, key="datasets.manual", code=ERROR, category="schema",
                    detail=(
                        f"manual dataset {label!r} must declare "
                        f"{', '.join(missing_req)}"
                    ),
                ))

        if _nonempty_str(raw_id) and str(raw_id) in specs:
            did = str(raw_id)
            cols, present, missing, unreadable, header_only = _headers(root, d)
            info[did] = (cols, present, missing, unreadable)
            for rel_f in header_only:
                problems.append(Problem(
                    claim=did, key="datasets.files", code=ERROR, category="empty_dataset",
                    name=rel_f, detail=f"dataset {did!r} ({rel_f}) has a header and no rows",
                ))
    return specs, info


def _validate_variables(
    doc: dict[str, Any], specs: dict[str, dict], problems: list[Problem]
) -> dict[tuple[str, str], dict]:
    raw_vars = doc.get("variables")
    if raw_vars is not None and not isinstance(raw_vars, list):
        problems.append(Problem(
            claim="", key="variables", code=ERROR, category="schema",
            detail="`variables` must be an array of [[variables]] tables",
        ))
        raw_vars = []
    declared: dict[tuple[str, str], dict] = {}
    for idx, v in enumerate(raw_vars or []):
        if not isinstance(v, dict):
            problems.append(Problem(
                claim=f"variables[{idx}]", key="variables", code=ERROR, category="schema",
                detail=f"variables[{idx}] must be a table",
            ))
            continue
        vds = v.get("dataset")
        vname = v.get("name")
        vunit = v.get("unit")
        label = (
            f"{vds}.{vname}"
            if _nonempty_str(vds) and _nonempty_str(vname)
            else f"variables[{idx}]"
        )
        if not _nonempty_str(vds):
            problems.append(Problem(
                claim=label, key="variables.dataset", code=ERROR, category="schema",
                detail=f"{label} must declare a non-empty string `dataset`",
            ))
        elif str(vds) not in specs:
            problems.append(Problem(
                claim=label, key="variables.dataset", code=ERROR, category=NO_DATASET,
                name=str(vds),
                detail=(
                    f"variable {vname!r} names dataset {vds!r}, which is not declared. "
                    f"Declared: {', '.join(sorted(specs)) or 'none'}"
                ),
            ))
        if not _nonempty_str(vname):
            problems.append(Problem(
                claim=label, key="variables.name", code=ERROR, category="schema",
                detail=f"{label} must declare a non-empty string `name`",
            ))
        if vunit is None:
            problems.append(Problem(
                claim=label, key="variables.unit", code=WARNING, category="missing_unit",
                detail=f"{label} declares no `unit` (claims touching it will return unverifiable)",
            ))
        elif not _nonempty_str(vunit):
            problems.append(Problem(
                claim=label, key="variables.unit", code=ERROR, category="schema",
                detail=f"{label} must declare a non-empty string `unit`",
            ))
        if _nonempty_str(vds) and _nonempty_str(vname):
            declared[(str(vds), str(vname))] = v
    return declared


def _resolve_ref(text: Any, only: str | None) -> tuple[str, str] | None:
    if not _nonempty_str(text):
        return None
    s = str(text)
    if "." in s:
        did, _, col = s.partition(".")
        return (did, col) if did and col else None
    if only is not None:
        return (only, s)
    return None


def _validate_claimed_fields(
    cid: str, rel: dict, method: str | None, problems: list[Problem]
) -> None:
    if method == "pool_check":
        if rel.get("claimed_range") is not None:
            problems.append(Problem(
                claim=cid, key="claimed_range", code=ERROR, category="schema",
                detail="pool_check is deterministic and takes claimed = 1, not claimed_range",
            ))
        cl = rel.get("claimed")
        if cl is not None and (isinstance(cl, bool) or cl not in (1, 1.0)):
            problems.append(Problem(
                claim=cid, key="claimed", code=ERROR, category="schema",
                detail=f"pool_check requires claimed = 1 (or omitted), got {cl!r}",
            ))
    else:
        has_cl = rel.get("claimed") is not None
        has_rng = rel.get("claimed_range") is not None
        if not has_cl and not has_rng:
            problems.append(Problem(
                claim=cid, key="claimed", code=ERROR, category="schema",
                detail=f"claim {cid!r} must declare either `claimed` or `claimed_range = [lo, hi]`",
            ))
        if has_cl and has_rng:
            problems.append(Problem(
                claim=cid, key="claimed_range", code=ERROR, category="schema",
                detail=f"claim {cid!r} declares both `claimed` and `claimed_range`; keep only one",
            ))
        if has_cl:
            cl = rel.get("claimed")
            if not _is_num(cl) or not math.isfinite(float(cl)):
                problems.append(Problem(
                    claim=cid, key="claimed", code=ERROR, category="schema",
                    detail=(
                        f"`claimed` must be a finite int or float "
                        f"(got {type(cl).__name__}: {cl!r})"
                    ),
                ))
        if has_rng:
            rng = rel.get("claimed_range")
            if not isinstance(rng, list) or len(rng) != 2:
                problems.append(Problem(
                    claim=cid, key="claimed_range", code=ERROR, category="schema",
                    detail=f"`claimed_range` must be a 2-element list [lo, hi], got {rng!r}",
                ))
            else:
                lo_r, hi_r = rng[0], rng[1]
                inf_tokens = ("inf", "+inf", "-inf", "infinity", "-infinity")
                if any(
                    isinstance(b, str) and b.strip().lower() in inf_tokens
                    for b in (lo_r, hi_r)
                ):
                    problems.append(Problem(
                        claim=cid, key="claimed_range", code=ERROR, category="schema",
                        detail=(
                            f"`claimed_range` = {rng!r} uses quoted string infinity; "
                            "write bare TOML float `inf` or `-inf` without quotes"
                        ),
                    ))
                elif not (_is_num(lo_r) and _is_num(hi_r)):
                    problems.append(Problem(
                        claim=cid, key="claimed_range", code=ERROR, category="schema",
                        detail=f"`claimed_range` bounds must be numbers, got {rng!r}",
                    ))
                elif math.isnan(float(lo_r)) or math.isnan(float(hi_r)):
                    problems.append(Problem(
                        claim=cid, key="claimed_range", code=ERROR, category="schema",
                        detail=f"`claimed_range` bounds cannot be NaN, got {rng!r}",
                    ))
                elif float(lo_r) > float(hi_r):
                    problems.append(Problem(
                        claim=cid, key="claimed_range", code=ERROR, category="schema",
                        detail=f"`claimed_range` = {rng!r} has lo > hi ({lo_r} > {hi_r})",
                    ))

    if rel.get("max_ci_width") is not None:
        mcw = rel.get("max_ci_width")
        if not _is_num(mcw) or not math.isfinite(float(mcw)) or float(mcw) <= 0:
            problems.append(Problem(
                claim=cid, key="max_ci_width", code=ERROR, category="schema",
                detail=f"`max_ci_width` must be a finite positive number, got {mcw!r}",
            ))

    if rel.get("level") is not None:
        rlvl = rel.get("level")
        if not isinstance(rlvl, str):
            problems.append(Problem(
                claim=cid, key="level", code=ERROR, category="schema",
                detail=f"invalid level {rlvl!r}; valid levels: {', '.join(LEVELS)}",
            ))
        else:
            try:
                canonical_level(rlvl)
            except DatasetError as exc:
                problems.append(Problem(
                    claim=cid, key="level", code=ERROR, category="schema", detail=str(exc),
                ))


def _validate_method_specific(
    cid: str,
    rel: dict,
    method: str,
    xref: tuple[str, str] | None,
    yref: tuple[str, str] | None,
    bref: tuple[str, str] | None,
    problems: list[Problem],
) -> None:
    same_xy = (
        (xref == yref)
        if (xref is not None and yref is not None)
        else (_nonempty_str(rel.get("x")) and rel.get("x") == rel.get("y"))
    )

    if method in ALPHA_METHODS:
        alpha = rel.get("alpha")
        if not _is_num(alpha) or not math.isfinite(float(alpha)) or float(alpha) <= 0:
            problems.append(Problem(
                claim=cid, key="alpha", code=ERROR, category="schema",
                detail=f"{method} requires `alpha` > 0 (finite positive number), got {alpha!r}",
            ))

    if method in ALL_PAIRED_DIFFERENCE_METHODS:
        if not _nonempty_str(rel.get("baseline")):
            problems.append(Problem(
                claim=cid, key="baseline", code=ERROR, category="schema",
                detail=f"{method} requires `baseline = \"<dataset>.<column>\"`",
            ))
        elif bref is not None and yref is not None and bref[0] != yref[0]:
            problems.append(Problem(
                claim=cid, key="baseline", code=ERROR, category="schema",
                detail=(
                    f"{method} requires `baseline` ({bref[0]!r}) in the same dataset "
                    f"as `y` ({yref[0]!r})"
                ),
            ))
        if method in PAIRED_DIFFERENCE_METHODS and same_xy:
            problems.append(Problem(
                claim=cid, key="y", code=ERROR, category="schema",
                detail=f"{method} requires `x != y` (`x` is label and `y` is score)",
            ))
    elif rel.get("baseline") is not None:
        problems.append(Problem(
            claim=cid, key="baseline", code=ERROR, category="schema",
            detail=(
                f"`baseline` applies to {', '.join(sorted(ALL_PAIRED_DIFFERENCE_METHODS))} "
                f"only, not {method!r}"
            ),
        ))

    if method in POOLED_METHODS:
        grp = rel.get("group")
        if not _nonempty_str(grp):
            problems.append(Problem(
                claim=cid, key="group", code=ERROR, category="schema",
                detail=f"{method} requires a non-empty string `group` column",
            ))
        ru = rel.get("resampling_unit")
        if ru is not None and (not _nonempty_str(ru) or (_nonempty_str(grp) and ru != grp)):
            problems.append(Problem(
                claim=cid, key="resampling_unit", code=ERROR, category="schema",
                detail=f"{method} requires `resampling_unit` ({ru!r}) == `group` ({grp!r})",
            ))
        if not same_xy:
            problems.append(Problem(
                claim=cid, key="y", code=ERROR, category="schema",
                detail=f"{method} is a one-column method: write x = y",
            ))
        iv = rel.get("interval")
        if iv is not None:
            if method == "pool_check":
                problems.append(Problem(
                    claim=cid, key="interval", code=ERROR, category="schema",
                    detail="pool_check is deterministic and does not take `interval`",
                ))
            elif iv not in INTERVALS:
                problems.append(Problem(
                    claim=cid, key="interval", code=ERROR, category="schema",
                    detail=f"invalid interval {iv!r}; valid: {', '.join(INTERVALS)}",
                ))
        rm = rel.get("replicate_mean")
        if rm is not None:
            if method != "pooled_se" or rm not in REPLICATE_MEANS:
                problems.append(Problem(
                    claim=cid, key="replicate_mean", code=ERROR, category="schema",
                    detail=(
                        f"replicate_mean = {rm!r} applies to pooled_se with values "
                        f"{', '.join(REPLICATE_MEANS)}"
                    ),
                ))

    if method == "binomial_count":
        if not same_xy:
            problems.append(Problem(
                claim=cid, key="y", code=ERROR, category="schema",
                detail="binomial_count is a one-column method: write x = y",
            ))
        if rel.get("p_null") is not None:
            pn = rel.get("p_null")
            if not _is_num(pn) or not math.isfinite(float(pn)) or not (0.0 < float(pn) < 1.0):
                problems.append(Problem(
                    claim=cid, key="p_null", code=ERROR, category="schema",
                    detail=f"binomial_count `p_null` must lie strictly in (0, 1), got {pn!r}",
                ))
    elif rel.get("p_null") is not None:
        problems.append(Problem(
            claim=cid, key="p_null", code=ERROR, category="schema",
            detail=f"`p_null` applies to `binomial_count` only, not {method!r}",
        ))

    if method == "topn_recovery" and same_xy:
        problems.append(Problem(
            claim=cid, key="y", code=ERROR, category="schema",
            detail="topn_recovery requires `x != y` (`x` active label, `y` shortlist indicator)",
        ))

    if method in STRATIFIED_METHODS:
        kt = rel.get("kT")
        if not _is_num(kt) or not math.isfinite(float(kt)) or float(kt) <= 0:
            problems.append(Problem(
                claim=cid, key="kT", code=ERROR, category="schema",
                detail=f"stratified_dF requires `kT` > 0 (finite positive number), got {kt!r}",
            ))
        if xref is not None and yref is not None and xref[0] == yref[0]:
            problems.append(Problem(
                claim=cid, key="y", code=ERROR, category="schema",
                detail=f"stratified_dF requires `x` and `y` in different datasets, got {xref[0]!r}",
            ))

    if method == "sign_test" and rel.get("event") is not None:
        if rel.get("event") not in SIGN_EVENTS:
            problems.append(Problem(
                claim=cid, key="event", code=ERROR, category="schema",
                detail=f"sign_test `event` must be one of {', '.join(SIGN_EVENTS)}",
            ))

    if rel.get("tie_tol") is not None:
        tt = rel.get("tie_tol")
        ok_tt = _is_num(tt) and math.isfinite(float(tt)) and float(tt) > 0
        if method not in ("spearman", "kendall", "spearman_difference") or not ok_tt:
            problems.append(Problem(
                claim=cid, key="tie_tol", code=ERROR, category="schema",
                detail="tie_tol must be a positive number on method 'spearman', 'kendall' or 'spearman_difference'",
            ))


def _validate_belief(
    root: Path,
    doc: dict[str, Any],
    rels: list[Any],
    only: str | None,
    problems: list[Problem],
) -> None:
    if "belief" not in doc or doc["belief"] is None:
        return
    bdoc = doc["belief"]
    if not isinstance(bdoc, dict):
        problems.append(Problem(
            claim="belief", key="belief", code=ERROR, category="belief_schema",
            detail="[belief] must be a table",
        ))
        return
    synth_rows: list[dict[str, Any]] = []
    seen_synth_ids: set[str] = set()
    for r in rels:
        if not isinstance(r, dict):
            continue
        xr = _resolve_ref(r.get("x"), only)
        yr = _resolve_ref(r.get("y"), only)
        x_qual = f"{xr[0]}.{xr[1]}" if xr else str(r.get("x") or "")
        y_qual = f"{yr[0]}.{yr[1]}" if yr else str(r.get("y") or "")
        rid = str(r.get("id") or "") if _nonempty_str(r.get("id")) else ""
        if rid and rid in seen_synth_ids:
            continue
        if rid:
            seen_synth_ids.add(rid)
        if x_qual and y_qual:
            synth_rows.append({
                "id": rid, "x": x_qual, "y": y_qual, "status": "untested", "why": "",
            })
    try:
        recomp = BeliefGraph._index({"relationships": synth_rows})
        BeliefGraph.from_dict(bdoc, recomputed=recomp, siblings=root.resolve().parent)
    except BeliefError as exc:
        msg = str(exc)
        if "claims.json, which does not exist" in msg:
            problems.append(Problem(
                claim="belief", key="belief", code=PENDING, detail=msg,
            ))
        else:
            problems.append(Problem(
                claim="belief", key="belief", code=ERROR, category="belief_schema", detail=msg,
            ))
    except (TypeError, ValueError, KeyError) as exc:
        problems.append(Problem(
            claim="belief", key="belief", code=ERROR, category="belief_schema", detail=str(exc),
        ))


def validate(root: Path | str, *, context_text: str | None = None) -> dict[str, Any]:
    """Validate context.toml schema and column references against files on disk."""
    root = Path(root)
    ctx = root / "context.toml"
    if context_text is None:
        if not ctx.is_file():
            # Every return carries n_errors, n_warnings, and n_pending so callers have one shape.
            return dict(
                root=str(root),
                problems=[
                    Problem(claim="", key="", code=ERROR, detail=f"no context.toml in {root}")
                ],
                n_claims=0, n_datasets=0, n_errors=1, n_warnings=0, n_pending=0,
            )
        try:
            raw_toml = ctx.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return dict(
                root=str(root),
                problems=[Problem(
                    claim="", key="context.toml", code=ERROR, category="unreadable",
                    detail=f"could not read {ctx}: {exc}",
                )],
                n_claims=0, n_datasets=0, n_errors=1, n_warnings=0, n_pending=0,
            )
    else:
        raw_toml = context_text

    try:
        doc = tomllib.loads(raw_toml)
    except tomllib.TOMLDecodeError as exc:
        return dict(
            root=str(root),
            problems=[Problem(
                claim="", key="context.toml", code=ERROR, category="toml_syntax",
                detail=f"invalid TOML syntax in {ctx}: {exc}",
            )],
            n_claims=0, n_datasets=0, n_errors=1, n_warnings=0, n_pending=0,
        )

    problems: list[Problem] = []
    _validate_project(doc, problems)
    specs, info = _validate_datasets(root, doc, problems)
    declared_vars = _validate_variables(doc, specs, problems)
    only = next(iter(specs)) if len(specs) == 1 else None

    raw_rels = doc.get("relationships")
    if raw_rels is not None and not isinstance(raw_rels, list):
        problems.append(Problem(
            claim="", key="relationships", code=ERROR, category="schema",
            detail="`relationships` must be an array of [[relationships]] tables",
        ))
        rels: list[Any] = []
    else:
        rels = list(raw_rels or [])

    seen_rel_ids: set[str] = set()
    valid_methods = ", ".join(sorted(ESTIMATORS))

    for idx, rel in enumerate(rels):
        if not isinstance(rel, dict):
            problems.append(Problem(
                claim=f"relationships[{idx}]", key="relationships", code=ERROR,
                category="schema", detail=f"relationships[{idx}] must be a table",
            ))
            continue

        raw_cid = rel.get("id")
        if "id" in rel:
            if not _nonempty_str(raw_cid):
                cid = f"relationships[{idx}]"
                problems.append(Problem(
                    claim=cid, key="id", code=ERROR, category="schema",
                    detail="relationship `id` must be a non-empty string",
                ))
            else:
                cid = str(raw_cid)
                if cid in seen_rel_ids:
                    problems.append(Problem(
                        claim=cid, key="id", code=ERROR, category="duplicate_id",
                        name=cid,
                        detail=f"duplicate relationship id {cid!r}; every claim id must be unique",
                    ))
                else:
                    seen_rel_ids.add(cid)
        else:
            cid = "<no id>"

        for req_k in ("x", "y", "kind", "method"):
            if not _nonempty_str(rel.get(req_k)):
                problems.append(Problem(
                    claim=cid, key=req_k, code=ERROR, category="schema",
                    detail=f"claim {cid!r} must declare a non-empty string `{req_k}`",
                ))

        method_val = rel.get("method")
        known_method: str | None = None
        if _nonempty_str(method_val):
            m_str = str(method_val)
            if m_str not in ESTIMATORS:
                problems.append(Problem(
                    claim=cid, key="method", code=ERROR, category="unknown_method",
                    name=m_str,
                    detail=f"unknown method {m_str!r}. Valid methods: {valid_methods}",
                ))
            else:
                known_method = m_str
                expected_kind = ESTIMATORS[m_str][1]
                if _nonempty_str(rel.get("kind")) and str(rel["kind"]) != expected_kind:
                    problems.append(Problem(
                        claim=cid, key="kind", code=ERROR, category="kind_mismatch",
                        name=str(rel["kind"]),
                        detail=(
                            f"method {m_str!r} requires kind = {expected_kind!r}, "
                            f"got {rel['kind']!r}"
                        ),
                    ))

        _validate_claimed_fields(cid, rel, known_method, problems)

        xref = _resolve_ref(rel.get("x"), only)
        yref = _resolve_ref(rel.get("y"), only)
        bref = _resolve_ref(rel.get("baseline"), only)

        if known_method is not None:
            _validate_method_specific(cid, rel, known_method, xref, yref, bref, problems)

        # Cross-dataset join check (warning when omitted, preserving column-only legacy fixtures).
        if (
            xref is not None
            and yref is not None
            and xref[0] != yref[0]
            and known_method not in STRATIFIED_METHODS
        ):
            jval = rel.get("join")
            if jval is None or jval == "":
                problems.append(Problem(
                    claim=cid, key="join", code=WARNING, category="missing_join",
                    detail=(
                        f"{xref[0]!r} and {yref[0]!r} are different datasets and "
                        "no `join` key is declared"
                    ),
                ))
            elif not _nonempty_str(jval):
                problems.append(Problem(
                    claim=cid, key="join", code=ERROR, category="schema",
                    detail=f"`join` must be a non-empty string column name, got {jval!r}",
                ))

        # Missing [[variables]] unit declarations (warning, preserving column-only fixtures).
        warned_vars: set[tuple[str, str]] = set()
        ref_triples = [("x", xref), ("y", yref)]
        if known_method in ALL_PAIRED_DIFFERENCE_METHODS:
            ref_triples.append(("baseline", bref))
        for rkey, rpair in ref_triples:
            if rpair is None:
                continue
            rdid, rcol = rpair
            if rdid in specs and (rdid, rcol) not in warned_vars:
                v_entry = declared_vars.get((rdid, rcol))
                if not v_entry or not _nonempty_str(v_entry.get("unit")):
                    warned_vars.add((rdid, rcol))
                    problems.append(Problem(
                        claim=cid, key=rkey, code=WARNING, category="missing_unit",
                        dataset=rdid, name=rcol,
                        detail=(
                            f"no [[variables]] unit declared for {rdid}.{rcol}; declare "
                            f'[[variables]] with dataset={rdid!r}, name={rcol!r}, unit="..."'
                        ),
                    ))

        datasets_used: set[str] = set()
        key_dataset: dict[str, str] = {}

        for key in COLUMN_KEYS:
            text = rel.get(key)
            if not isinstance(text, str) or not text:
                continue
            if "." not in text:
                if only is None:
                    problems.append(Problem(
                        claim=cid, key=key, code=ERROR, category=AMBIGUOUS_REF, name=text,
                        detail=(
                            f"{text!r} does not say which dataset it is in, and this project "
                            f"declares {len(specs)} of them, so the reference is ambiguous"
                        ),
                    ))
                    continue
                did, col = only, text
            else:
                did, _, col = text.partition(".")
            datasets_used.add(did)
            key_dataset[key] = did
            if did not in specs:
                problems.append(Problem(
                    claim=cid, key=key, code=ERROR, category=NO_DATASET, name=did,
                    detail=(
                        f"names dataset {did!r}, which is not declared. Declared: "
                        f"{', '.join(sorted(specs)) or 'none'}"
                    ),
                ))
                continue
            cols, present, missing, unreadable = info[did]
            if not present and unreadable:
                problems.append(Problem(
                    claim=cid, key=key, code=ERROR, category="unreadable", name=col,
                    detail=f"dataset {did!r} could not be read: {', '.join(unreadable)}",
                ))
                continue
            if not present:
                problems.append(Problem(
                    claim=cid, key=key, code=PENDING,
                    detail=(
                        f"dataset {did!r} has no file on disk yet "
                        f"({', '.join(missing) or 'none declared'}), so column {col!r} "
                        "cannot be checked until the rule that writes it has run"
                    ),
                ))
                continue
            if col not in cols:
                cat, frag = _categorise(col, cols, {d: info[d][0] for d in specs if d != did})
                problems.append(Problem(
                    claim=cid, key=key, code=ERROR, category=cat, name=col,
                    detail=(
                        f"column {col!r} is not in dataset {did!r} ({len(cols)} columns in "
                        f"{', '.join(present)}) {frag}"
                    ),
                ))

        for key in UNIT_KEYS:
            unit = rel.get(key)
            if not isinstance(unit, str) or not unit:
                continue
            if key in ("y_resampling_unit", "offset") and "y" in key_dataset:
                look = [key_dataset["y"]]
            else:
                look = sorted(datasets_used) or sorted(specs)
            anywhere, any_present = False, False
            pend: list[str] = []
            unread: list[str] = []
            for did in look:
                if did not in specs:
                    continue
                cols, present, _missing, unreadable = info[did]
                if not present:
                    if unreadable:
                        unread.extend(unreadable)
                    else:
                        pend.append(did)
                    continue
                any_present = True
                if unit in cols:
                    anywhere = True
                    break
            if anywhere:
                continue
            if not any_present:
                if unread:
                    problems.append(Problem(
                        claim=cid, key=key, code=ERROR, category="unreadable", name=unit,
                        detail=(
                            f"{unit!r} cannot be checked because dataset file could not be read: "
                            f"{', '.join(unread)}"
                        ),
                    ))
                else:
                    problems.append(Problem(
                        claim=cid, key=key, code=PENDING,
                        detail=(
                            f"{unit!r} cannot be checked: no file on disk yet for "
                            f"{', '.join(pend)}"
                        ),
                    ))
                continue
            # The near miss is suggested here as well as on a column key, because the commonest
            # form of this error in the corpus is exactly a near miss: `case` against `case_id`,
            # `edge` against `edge_id`. Naming the candidate turns a refusal into a repair.
            seen: set[str] = set()
            for did in look:
                if did in specs:
                    seen |= info[did][0]
            cat, frag = _categorise(unit, seen, {d: info[d][0] for d in specs if d not in look})
            problems.append(Problem(
                claim=cid, key=key, code=ERROR, category=cat, name=unit,
                detail=(
                    f"{key} {unit!r} is not a column of {', '.join(look)} {frag}. "
                    "A unit that merely exists as a concept gives a null estimate and an "
                    "unverifiable verdict that looks like a design that could not resolve"
                ),
            ))

    _validate_belief(root, doc, rels, only, problems)

    return dict(
        root=str(root),
        n_claims=len(rels),
        n_datasets=len(specs),
        problems=problems,
        n_errors=sum(1 for p in problems if p["code"] == ERROR),
        n_warnings=sum(1 for p in problems if p["code"] == WARNING),
        n_pending=sum(1 for p in problems if p["code"] == PENDING),
    )


def report(result: dict, stream=sys.stdout) -> None:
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


def sweep(trees, skip=("/.snakemake/", "/pending/", "/fixture/")) -> dict:
    """Every experiment directory under `trees` that declares claims, validated."""
    out = {}
    for t in trees:
        root = Path(t)
        if not root.is_dir():
            continue
        for ctx in sorted(root.rglob("context.toml")):
            s = str(ctx)
            if any(k in s for k in skip):
                continue
            real = ctx.parent.resolve()
            if str(real) in out:
                continue
            out[str(real)] = validate(real)
    return out


def baseline_from(results: dict) -> dict:
    """The recorded number of errors per directory, which is the backlog this check grandfathers."""
    return {k: v.get("n_errors", 0) for k, v in sorted(results.items()) if v.get("n_errors")}


def against_baseline(result: dict, baseline: dict) -> tuple[int, str]:
    """(new errors, why). Blocks on new or grown, never on the recorded backlog.

    A CHECK THAT REFUSES EVERYTHING STOPS BEING CONSULTED, which `docs/RULES.md` records as
    measured fact: the strict form of `grading` permitted 0 of 1,534 artifacts. 224 claims across
    29 directories already name a column that is not there, and blocking all of them would stop
    29 experiments rebuilding for defects nobody introduced today. So the baseline is the backlog,
    written once and deliberately, and the check blocks on anything NEW. The same shape as
    `check_bestpractices.py` against `ledger/baseline.json`.
    """
    root = str(Path(result["root"]).resolve())
    was = int(baseline.get(root, 0))
    now = int(result.get("n_errors", 0))
    if now <= was:
        return 0, (
            "" if not now else f"{now} error(s), all in the recorded baseline for this directory"
        )
    return now - was, (
        f"{now - was} NEW error(s): this directory had {was} in the baseline and has {now} now. "
        "A claim with a schema or column error cannot be validly adjudicated: it either crashes "
        "downstream or returns a null estimate and an unverifiable verdict."
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("root", type=Path, nargs="?")
    ap.add_argument(
        "--check", action="store_true",
        help="exit 1 when any schema or column error is reported",
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--baseline", type=Path,
        help="a recorded per-directory error count; --check then blocks only on new or grown",
    )
    ap.add_argument(
        "--tree", action="append",
        help="validate every experiment under this tree instead of one directory",
    )
    ap.add_argument(
        "--write-baseline", type=Path,
        help="with --tree, write the baseline file. Deliberate and rare.",
    )
    a = ap.parse_args(argv)

    if a.tree:
        results = sweep(a.tree)
        base = baseline_from(results)
        if a.write_baseline:
            atomic_write_text(a.write_baseline, json.dumps(base, indent=2, sort_keys=True) + "\n")
            # A BARE COUNT IS NOT A BACKLOG SOMEONE CAN WORK. The companion lists every
            # grandfathered error with the category that says which repair it wants: a near miss
            # is one line, a wrong dataset needs whoever knows what the claim meant, and
            # absent_everywhere is a claim whose rule was never written and whose home is
            # context.pending.toml.
            companion = a.write_baseline.with_name(a.write_baseline.stem + "_backlog.tsv")
            lines = ["directory\tclaim\tkey\tcategory\tname\tdetail"]
            for root, res in sorted(results.items()):
                for p in res["problems"]:
                    if p["code"] != ERROR:
                        continue
                    lines.append("\t".join((
                        root, p.get("claim", ""), p.get("key", ""), p.get("category", ""),
                        str(p.get("name", "")), " ".join(str(p.get("detail", "")).split()),
                    )))
            atomic_write_text(companion, "\n".join(lines) + "\n")
            cats: dict[str, int] = {}
            for res in results.values():
                for p in res["problems"]:
                    if p["code"] == ERROR:
                        cats[p.get("category", "?")] = cats.get(p.get("category", "?"), 0) + 1
            print(
                f"wrote {a.write_baseline} with {len(base)} directory(ies), "
                f"{sum(base.values())} recorded error(s)"
            )
            print(
                f"wrote {companion}: "
                + ", ".join(f"{v} {k}" for k, v in sorted(cats.items()))
            )
            return 0
        if a.json:
            print(json.dumps({
                k: dict(
                    n_errors=v["n_errors"], n_warnings=v.get("n_warnings", 0),
                    n_pending=v["n_pending"], n_claims=v["n_claims"],
                )
                for k, v in results.items()
            }, indent=2))
        else:
            for k, v in sorted(results.items()):
                if v["n_errors"]:
                    print(f"  {v['n_errors']:4d} error(s)  {k}")
            print(
                f"{sum(v['n_errors'] for v in results.values())} error(s) over "
                f"{len(results)} directory(ies)"
            )
        return 1 if (a.check and any(v["n_errors"] for v in results.values())) else 0

    if a.root is None:
        ap.error("pass an experiment directory, or --tree")
    result = validate(a.root)
    baseline = {}
    if a.baseline and a.baseline.is_file():
        baseline = json.loads(a.baseline.read_text())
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
