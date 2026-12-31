"""What each claim said and what came of it, in the file `verdicts.jsonl` beside `context.toml`.

Say a claim of 5.0 is refuted, and somebody writes 3.7 over it. Now it agrees, and nothing else in the project knows
about the 5.0, because the new `results/claims.json` replaces the old one. So `python -m claimcheck.relate` adds a
line to this file for every claim whose text or verdict is new. A claim that says something else than when its result
was first seen gets a warning, until it is set back. The verdicts do not change.

Commit the file together with `context.toml`. It only knows about results in this folder, not about one that somebody
looked at in a copy of the project.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from claimcheck._io import atomic_write_text, only_writer, read_context
from claimcheck.exceptions import ProjectError
from claimcheck.workflow import PROSE_KEYS

__all__ = ["CHANGED_CLAIM", "FILE", "changed", "record"]

#: The name of the file.
FILE = "verdicts.jsonl"

#: The code of the warning about a claim that was changed.
CHANGED_CLAIM = "changed_claim"

#: Keys that do not say what is claimed.
_ABOUT_IT = PROSE_KEYS | {"id", "evidence", "level", "figure", "plot", "group_labels"}


def _declared(root: Path) -> dict[str, dict[str, Any]]:
    """What each claim says now, under its `id`, as it would be read back from the file."""
    ctx = read_context(root)
    # A claim that names no `resampling_unit` takes the one of the dataset that its `x` is from, which is the first one
    # if `x` names none. The unit changes the result, so it belongs to what the claim says. `relate` also tries the
    # dataset of `y` after that. This does not, so a new unit over there is not noticed.
    units = {d.get("id"): d.get("resampling_unit") for d in ctx.get("datasets") or []}
    said = {}
    for claim in ctx.get("relationships") or []:
        dataset, dot, _ = str(claim.get("x")).partition(".")
        unit = claim.get("resampling_unit") or (units.get(dataset) if dot else next(iter(units.values()), None))
        if claim.get("id"):
            said[claim["id"]] = {
                k: v for k, v in {**claim, "resampling_unit": unit}.items() if v is not None and k not in _ABOUT_IT
            }
    return json.loads(json.dumps(said, default=str))


def _entries(root: Path) -> list[dict[str, Any]]:
    """The lines of the file, oldest first. A line that is not a record, such as one left by a merge, is an error."""
    path = root / FILE
    entries = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines() if path.is_file() else [], start=1):
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not isinstance(entry, dict) or not {"claim", "on", "said", "verdict", "estimate"} <= entry.keys():
            raise ProjectError(f"line {number} of {path} is not a record of a claim: {line[:60]!r}")
        entries.append(entry)
    return entries


def record(root: Path | str, rows: list[dict[str, Any]]) -> None:
    """Add a line for each claim whose text or verdict differs from its last line in the file.

    Parameters
    ----------
    root
        The folder with `context.toml`.
    rows
        The claims with their verdicts, which are the `relationships` in `results/claims.json`.
    """
    root = Path(root)
    declared = _declared(root)
    # The whole file is read and written again, so nobody else may add a line in between.
    with only_writer(root):
        old = _entries(root)
        last = {e["claim"]: (e["said"], e["verdict"]) for e in old}
        new = [
            {
                "claim": r["id"],
                "on": date.today().isoformat(),
                "said": declared[r["id"]],
                "verdict": r["verdict"],
                "estimate": r.get("estimate"),
                "n_units": r.get("n_units"),
            }
            for r in rows
            if r.get("id") in declared and last.get(r["id"]) != (declared[r["id"]], r["verdict"])
        ]
        if new:
            atomic_write_text(root / FILE, "".join(json.dumps(e) + "\n" for e in old + new))


def changed(root: Path | str) -> list[dict[str, Any]]:
    """A warning for each claim that is gone, or that says something else than when its result was first seen."""
    root = Path(root)
    # The first line with a result counts. What the claim said before there was one can be changed freely.
    first: dict[str, dict[str, Any]] = {}
    for entry in _entries(root):
        if entry["estimate"] is not None:
            first.setdefault(entry["claim"], entry)
    declared = _declared(root) if first else {}
    out = []
    for name, then in first.items():
        was, now = then["said"], declared.get(name)
        if now == was:
            continue
        what = (
            "it is no longer declared"
            if now is None
            else "it has changed: "
            + ", ".join(
                f"{k} was {was.get(k, 'absent')} and is {now.get(k, 'absent')}"
                for k in {**was, **now}
                if was.get(k) != now.get(k)
            )
        )
        out.append(
            {
                "code": CHANGED_CLAIM,
                "claim": name,
                "why": (
                    f"on {then['on']} this claim was {then['verdict']} with an estimate of {then['estimate']:.6g}, "
                    f"and since then {what}. A claim that is written to fit a result it has seen cannot fail. "
                    f"Set it back and register the new one beside it. `{FILE}` holds every version."
                ),
            }
        )
    return out
