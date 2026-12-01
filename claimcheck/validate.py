"""Refuse a claim that names a column which is not there, before it is ever adjudicated.

    python -m claimcheck.validate <experiment-dir>            # report
    python -m claimcheck.validate <experiment-dir> --check    # exit 1 on any error
    python -m claimcheck.validate <experiment-dir> --json     # machine-readable

WHY THIS IS A MODULE AND NOT A RULE IN A DOCUMENT. `docs/RULES.md` has carried the instruction since
2026-11-18, first in the list of six registration guards: "Confirm the `resampling_unit` names an actual
column, not a unit that merely exists." It was written after `CYS1` and `CYS2` came back with a null estimate
because "cysteine" was a concept and not a column, and the note records that the author then failed the same
guard on the next claim. It has gone on failing. A claim that names a missing column does not announce
itself: `relate` returns `unverifiable` with a null estimate, which is indistinguishable at a glance from a
design that could not resolve, so the claim looks asked and answered when it was never evaluated at all.

An instruction that is only written down is not enforced. This makes it checkable and, through the
`check_claims` rule, blocking.

WHAT IS AN ERROR AND WHAT IS NOT, because a check that refuses everything stops being consulted.

  error      the dataset's file EXISTS and does not have the column. Nothing can fix this but editing the
             declaration or the rule, and no verdict read off it means anything.
  error      the claim names a dataset that is not declared at all.
  pending    the dataset's file is not on disk yet. The rule that writes it has not run, which is work not
             done rather than a defect, and `RULES.md` is explicit that the two must not be reported alike.
  skipped    a bare column name in a project with exactly one dataset, which `relate` resolves itself.

Only errors set the exit status. A directory mid-build reports `pending` and passes.

WHAT IS CHECKED. Every key of a relationship that names a column: `x`, `y`, `baseline`, `group`, `protocol`,
`offset`, and `resampling_unit` and `y_resampling_unit`, which are columns too and are the ones the original
guard was written about. A resampling unit is looked for in every dataset the claim reads, because a joined
claim may legitimately carry it on either side.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import tomllib

#: Keys whose value is a QUALIFIED reference, `dataset.column`, or a bare name where the project declares
#: exactly one dataset. These are the ones `relate._ref` resolves, and a bare name with two datasets is
#: genuinely ambiguous there.
COLUMN_KEYS = ("x", "y", "baseline")

#: Keys whose value is a BARE column name looked up in the claim's own dataset rows, never qualified.
#: `relate` reads `group`, `protocol` and `offset` straight off the loaded rows, and `resampling_unit` the
#: same way, so requiring `dataset.` on them is an error in this checker and not in the claim.
#:
#: THE FIRST VERSION OF THIS FILE PUT group, protocol AND offset IN THE LIST ABOVE, and so reported 127
#: ambiguity errors across the corpus that were not errors at all: 98 on `group`, 29 on `protocol`. That is
#: the same defect this module exists to catch, one rule applied to keys whose semantics differ, and the
#: same shape RULES.md already records as "a check reused for a new purpose is a new check and has not been
#: validated". The real total was 85, not 224.
UNIT_KEYS = ("resampling_unit", "y_resampling_unit", "group", "protocol", "offset")

ERROR, PENDING, SKIPPED = "error", "pending", "skipped"

#: WHY an error is an error, computed from the declarations rather than guessed, because the three kinds
#: want three different repairs and lumping them into one backlog is how a backlog stops being worked.
#:
#:   near_miss         a column of the SAME dataset starts the same way: `case` against `case_id`. A
#:                     misspelling. One-line repair, and 41 of these were burned down on 2026-11-26.
#:   wrong_dataset     the name IS a column, of a DIFFERENT declared dataset. The claim is reading the
#:                     wrong table, or x and y point somewhere the unit does not live. Repair is to say
#:                     which dataset, and it needs someone who knows what the claim meant.
#:   absent_everywhere the name is in no declared dataset and no rule writes it. THIS IS THE CATCH-ALL and
#:                     it is not a defect in the claim: it is a claim registered against a table that was
#:                     never produced. RULES.md already names its home, "claims not yet backed by a rule
#:                     live in context.pending.toml and move when the rule does", so the repair is to move
#:                     the claim, not to edit it.
#:   ambiguous_ref     a bare column name in a project with several datasets. `relate` refuses it rather
#:                     than picking whichever dataset came first, so the repair is to write dataset.column.
#:   no_dataset        the claim names a dataset that is not declared at all.
NEAR_MISS, WRONG_DATASET, ABSENT = "near_miss", "wrong_dataset", "absent_everywhere"
AMBIGUOUS_REF, NO_DATASET = "ambiguous_ref", "no_dataset"


def _categorise(name: str, expected: set, elsewhere: dict) -> tuple:
    """(category, detail fragment) for a name that is not in the dataset(s) it should be in."""
    others = sorted(d for d, cols in elsewhere.items() if name in cols)
    if others:
        return WRONG_DATASET, f"but it IS a column of {', '.join(others)}"
    near = sorted(c for c in expected if c.lower().startswith(name.lower()[:4]))[:4]
    if near:
        return NEAR_MISS, f"Did you mean {', '.join(repr(n) for n in near)}?"
    return ABSENT, ("and no declared dataset has it, so no rule writes it: this claim is registered "
                    "against a table that does not exist and belongs in context.pending.toml")


class Problem(dict):
    """One finding, as a plain dict so it serialises without ceremony."""


def _headers(root: Path, spec: dict) -> tuple[set, list, list, list]:
    """(columns, files present, files missing, files unreadable) for one declared dataset, reading headers only."""
    cols: set = set()
    present, missing, unreadable = [], [], []
    for rel in spec.get("files", []) or []:
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        if not p.stat().st_size:
            present.append(rel)
            continue
        try:
            with p.open(newline="", encoding="utf-8-sig") as fh:
                head = next(csv.reader(fh), [])
            cols |= {c.strip() for c in head if c.strip()}
            present.append(rel)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            unreadable.append(f"{rel} (unreadable: {type(exc).__name__}: {exc})")
    return cols, present, missing, unreadable


def validate(root: Path | str) -> dict:
    """Every claim's column references in one experiment directory, checked against the files on disk."""
    root = Path(root)
    ctx = root / "context.toml"
    if not ctx.is_file():
        # Every return carries n_errors and n_pending. An early return that omitted them made the result
        # unusable to any caller that did not already know which path it had taken.
        return dict(root=str(root), problems=[Problem(
            claim="", key="", code=ERROR, detail=f"no context.toml in {root}")],
            n_claims=0, n_datasets=0, n_errors=1, n_pending=0)
    doc = tomllib.loads(ctx.read_text())
    specs = {str(d.get("id")): d for d in (doc.get("datasets") or []) if d.get("id")}
    info = {did: _headers(root, spec) for did, spec in specs.items()}
    only = next(iter(specs)) if len(specs) == 1 else None

    problems: list[Problem] = []
    rels = doc.get("relationships") or []
    for rel in rels:
        cid = str(rel.get("id", "<no id>"))
        datasets_used: set = set()
        key_dataset: dict[str, str] = {}

        for key in COLUMN_KEYS:
            text = rel.get(key)
            if not isinstance(text, str) or not text:
                continue
            if "." not in text:
                if only is None:
                    problems.append(Problem(
                        claim=cid, key=key, code=ERROR, category=AMBIGUOUS_REF, name=text, detail=(
                            f"{text!r} does not say which dataset it is in, and this project declares "
                            f"{len(specs)} of them, so the reference is ambiguous")))
                    continue
                did, col = only, text
            else:
                did, _, col = text.partition(".")
            datasets_used.add(did)
            key_dataset[key] = did
            if did not in specs:
                problems.append(Problem(
                    claim=cid, key=key, code=ERROR, category=NO_DATASET, name=did, detail=(
                        f"names dataset {did!r}, which is not declared. Declared: "
                        f"{', '.join(sorted(specs)) or 'none'}")))
                continue
            cols, present, missing, unreadable = info[did]
            if not present and unreadable:
                problems.append(Problem(
                    claim=cid, key=key, code=ERROR, category="unreadable", name=col, detail=(
                        f"dataset {did!r} could not be read: {', '.join(unreadable)}")))
                continue
            if not present:
                problems.append(Problem(
                    claim=cid, key=key, code=PENDING, detail=(
                        f"dataset {did!r} has no file on disk yet ({', '.join(missing) or 'none declared'}), "
                        f"so column {col!r} cannot be checked until the rule that writes it has run")))
                continue
            if col not in cols:
                cat, frag = _categorise(col, cols, {d: info[d][0] for d in specs if d != did})
                problems.append(Problem(
                    claim=cid, key=key, code=ERROR, category=cat, name=col, detail=(
                        f"column {col!r} is not in dataset {did!r} ({len(cols)} columns in "
                        f"{', '.join(present)}) {frag}")))

        for key in UNIT_KEYS:
            unit = rel.get(key)
            if not isinstance(unit, str) or not unit:
                continue
            if key in ("y_resampling_unit", "offset") and "y" in key_dataset:
                look = [key_dataset["y"]]
            else:
                look = sorted(datasets_used) or sorted(specs)
            anywhere, any_present, pend, unread = False, False, [], []
            for did in look:
                if did not in specs:
                    continue
                cols, present, missing, unreadable = info[did]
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
                        claim=cid, key=key, code=ERROR, category="unreadable", name=unit, detail=(
                            f"{unit!r} cannot be checked because dataset file could not be read: "
                            f"{', '.join(unread)}")))
                else:
                    problems.append(Problem(
                        claim=cid, key=key, code=PENDING, detail=(
                            f"{unit!r} cannot be checked: no file on disk yet for {', '.join(pend)}")))
                continue
            # The near miss is suggested here as well as on a column key, because the commonest form of
            # this error in the corpus is exactly a near miss: `case` against a column named `case_id`,
            # `edge` against `edge_id`. Naming the candidate turns a refusal into a repair.
            seen: set = set()
            for did in look:
                if did in specs:
                    seen |= info[did][0]
            cat, frag = _categorise(unit, seen, {d: info[d][0] for d in specs if d not in look})
            problems.append(Problem(
                claim=cid, key=key, code=ERROR, category=cat, name=unit, detail=(
                    f"{key} {unit!r} is not a column of {', '.join(look)} {frag}. "
                    "A unit that merely exists as a concept gives a null estimate and an unverifiable "
                    "verdict that looks like a design that could not resolve")))

    return dict(root=str(root), n_claims=len(rels), n_datasets=len(specs), problems=problems,
                n_errors=sum(1 for p in problems if p["code"] == ERROR),
                n_pending=sum(1 for p in problems if p["code"] == PENDING))


def report(result: dict, stream=sys.stdout) -> None:
    errs = [p for p in result["problems"] if p["code"] == ERROR]
    pend = [p for p in result["problems"] if p["code"] == PENDING]
    for p in errs:
        print(f"  ERROR   {p['claim']}  [{p['key']}] {p['detail']}", file=stream)
    for p in pend:
        print(f"  pending {p['claim']}  [{p['key']}] {p['detail']}", file=stream)
    print(f"{len(errs)} error(s), {len(pend)} pending, over {result['n_claims']} claim(s) "
          f"and {result['n_datasets']} dataset(s) in {result['root']}", file=stream)


def sweep(trees, skip=("/.snakemake/", "/pending/", "/fixture/")) -> dict:
    """Every experiment directory under `trees` that declares claims, validated. Keyed by absolute path."""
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

    A CHECK THAT REFUSES EVERYTHING STOPS BEING CONSULTED, which `docs/RULES.md` records as measured fact:
    the strict form of `grading` permitted 0 of 1,534 artifacts. 224 claims across 29 directories already
    name a column that is not there, and blocking all of them would stop 29 experiments rebuilding for
    defects nobody introduced today. So the baseline is the backlog, written once and deliberately, and the
    check blocks on anything NEW. The same shape as `check_bestpractices.py` against `ledger/baseline.json`.
    """
    root = str(Path(result["root"]).resolve())
    was = int(baseline.get(root, 0))
    now = int(result.get("n_errors", 0))
    if now <= was:
        return 0, ("" if not now else
                   f"{now} error(s), all in the recorded baseline for this directory")
    return now - was, (f"{now - was} NEW column error(s): this directory had {was} in the baseline and has "
                       f"{now} now. A claim naming a column that is not there is never adjudicated: it "
                       f"returns a null estimate and an unverifiable verdict that reads like a design that "
                       f"could not resolve.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, nargs="?")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 when any claim names a column that is not in a file that exists")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--baseline", type=Path,
                    help="a recorded per-directory error count; --check then blocks only on new or grown")
    ap.add_argument("--tree", action="append",
                    help="validate every experiment under this tree instead of one directory")
    ap.add_argument("--write-baseline", type=Path,
                    help="with --tree, write the baseline file. Deliberate and rare.")
    a = ap.parse_args(argv)

    if a.tree:
        results = sweep(a.tree)
        base = baseline_from(results)
        if a.write_baseline:
            a.write_baseline.write_text(json.dumps(base, indent=2, sort_keys=True) + "\n")
            # A BARE COUNT IS NOT A BACKLOG SOMEONE CAN WORK. The companion lists every grandfathered
            # error with the category that says which repair it wants: a near miss is one line, a wrong
            # dataset needs whoever knows what the claim meant, and absent_everywhere is a claim whose
            # rule was never written and whose home is context.pending.toml.
            companion = a.write_baseline.with_name(a.write_baseline.stem + "_backlog.tsv")
            lines = ["directory\tclaim\tkey\tcategory\tname\tdetail"]
            for root, res in sorted(results.items()):
                for p in res["problems"]:
                    if p["code"] != ERROR:
                        continue
                    lines.append("\t".join((root, p.get("claim", ""), p.get("key", ""),
                                            p.get("category", ""), str(p.get("name", "")),
                                            " ".join(str(p.get("detail", "")).split()))))
            companion.write_text("\n".join(lines) + "\n")
            cats: dict = {}
            for res in results.values():
                for p in res["problems"]:
                    if p["code"] == ERROR:
                        cats[p.get("category", "?")] = cats.get(p.get("category", "?"), 0) + 1
            print(f"wrote {a.write_baseline} with {len(base)} directory(ies), "
                  f"{sum(base.values())} recorded error(s)")
            print(f"wrote {companion}: " + ", ".join(f"{v} {k}" for k, v in sorted(cats.items())))
            return 0
        if a.json:
            print(json.dumps({k: dict(n_errors=v["n_errors"], n_pending=v["n_pending"],
                                      n_claims=v["n_claims"]) for k, v in results.items()}, indent=2))
        else:
            for k, v in sorted(results.items()):
                if v["n_errors"]:
                    print(f"  {v['n_errors']:4d} error(s)  {k}")
            print(f"{sum(v['n_errors'] for v in results.values())} error(s) over "
                  f"{len(results)} directory(ies)")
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
