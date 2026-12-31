"""Point out claims whose verdict is correct and still says little.

`relate` compares a claim with its interval. It can do that correctly and the claim is still worth nothing, for example
because no data could have refuted it. This module reads the finished verdicts and warns about such claims. A warning
never changes a verdict. Most of the time there is a mistake behind it, but sometimes the claim is meant that way. So
each warning goes to a person, with the numbers that help to decide.

- `cannot_fail`: the claim agrees, but its range holds everything that the method can give. Or its estimate is at the
  end of what the method can give or of the claimed range, and rows were dropped on the way. These may be the very rows
  that spoke against it.
- `fixed_by_construction`: all independent units gave exactly the same value, and it is not at such an end.
  Measurements and simulations do not do that, so the number probably follows from the way it is computed.
- `refuted_control`: a control or a known answer was refuted. Either its claimed value is wrong, or the method is, and
  then the claims beside it mean nothing.
- `unvalidated_distance`: a claim is about a distance, and no claim shows that a known distance is measured correctly.
- `changed_claim`: the claim was changed or removed after its result was known. See `claimcheck.history`.
- `prose_conflict`: a text in the project quotes an estimate with another interval than the verdict has.

Three more are advice. What they ask for has to be chosen before the data exist, so a finished project cannot follow
them any more, and `--check` does not fail on them:

- `no_width_limit`: a claimed number agrees with the interval, but nothing says how wide the interval may be.
- `unanimous_share`: all units gave the same answer, and they are so few that an exact interval would lead to another
  verdict.
- `no_resampling_unit`: neither the claim nor its dataset says which rows belong together, so each row counted as
  independent.

`relate` calls `scrutinise` and writes the warnings beside the verdicts. The command below also reads the texts of the
project. In the code, a `row` is one claim with its verdict, as it stands in `results/claims.json`.

    python -m claimcheck.scrutiny my_project
    python -m claimcheck.scrutiny my_project --check                 # exit status 1 if there is more than advice
    python -m claimcheck.scrutiny my_project --json warnings.json    # write the full report to a file
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from claimcheck._io import command, read_json
from claimcheck.history import CHANGED_CLAIM, changed
from claimcheck.relate import (
    AGREES,
    DENOMINATORS,
    METHOD_RANGE,
    REFUTED,
    UNVERIFIABLE,
    clopper_pearson,
    read_verdicts,
)

__all__ = [
    "ADVICE",
    "CANNOT_FAIL",
    "CODES",
    "FIXED_BY_CONSTRUCTION",
    "NO_RESAMPLING_UNIT",
    "NO_WIDTH_LIMIT",
    "PROSE_CONFLICT",
    "REFUTED_CONTROL",
    "UNANIMOUS_SHARE",
    "UNVALIDATED_DISTANCE",
    "audit",
    "is_control",
    "is_distance",
    "prose_conflicts",
    "render",
    "scrutinise",
    "validates_a_distance",
]

#: The names of the warnings. The top of this file says what each of them means.
CANNOT_FAIL = "cannot_fail"
REFUTED_CONTROL = "refuted_control"
PROSE_CONFLICT = "prose_conflict"
UNVALIDATED_DISTANCE = "unvalidated_distance"
FIXED_BY_CONSTRUCTION = "fixed_by_construction"
NO_WIDTH_LIMIT = "no_width_limit"
UNANIMOUS_SHARE = "unanimous_share"
NO_RESAMPLING_UNIT = "no_resampling_unit"
#: All of them, in the order in which their numbers are printed.
CODES: tuple[str, ...] = (
    CANNOT_FAIL,
    REFUTED_CONTROL,
    PROSE_CONFLICT,
    UNVALIDATED_DISTANCE,
    FIXED_BY_CONSTRUCTION,
    NO_WIDTH_LIMIT,
    UNANIMOUS_SHARE,
    NO_RESAMPLING_UNIT,
    CHANGED_CLAIM,
)
#: The ones that are printed like the others, but do not make `--check` fail.
ADVICE = (NO_WIDTH_LIMIT, UNANIMOUS_SHARE, NO_RESAMPLING_UNIT)

#: Units that tell that a claim is about a distance, in small letters. "a" is angstrom without its ring.
DISTANCE_UNITS: frozenset[str] = frozenset(
    {
        "angstrom",
        "angstroms",
        "a",
        "å",
        "ang",
        "nm",
        "nanometre",
        "nanometres",
        "nanometer",
        "nanometers",
        "pm",
        "picometre",
        "picometres",
        "picometer",
        "picometers",
        "rmsd",
        "rmsd (angstrom)",
        "distance",
    }
)

#: Words that a claim uses if it moves something by a known distance and measures it. The list is long on purpose. The
#: question is whether there is such a claim at all, and not how it is worded.
_DISPLACEMENT_WORDS = re.compile(
    r"\b(translat\w*|displac\w*|shift\w*|move\w*|offset|box.?length|known.?distance|in.?place)\b", re.I
)

#: The methods that give a share of the rows. If rows were dropped, it is easy to say what the share would be had they
#: all come out the other way. For other shares it is not: `sign_test` counts units, which can have several rows each,
#: and `topn_recovery` is a share of the active compounds, while the dropped ones can be any.
SHARE_METHODS = frozenset({"fraction", "binomial_count"})

#: From 5 % on, the warning calls the dropped rows "material". The limit is our own choice. No verdict depends on it.
MATERIAL_DROP = 0.05

#: Words in an id that mark a claim as a control or a known answer. They count in capitals and as whole words, because
#: many other claims are about something that is compared with a control.
CONTROL_TOKENS: tuple[str, ...] = ("CONTROL", "CONTROLS", "DEGENERATE", "KNOWN_ANSWER", "KNOWNANSWER", "SANITY")

#: Such words at the start of the evidence of a claim, as in `source = "KNOWN ANSWER. The same poses ..."`. Here small
#: letters count too. Further on in the text they may only mention a control.
CONTROL_LABEL = re.compile(
    r"^\s*(KNOWN[ _-]?ANSWER|NEGATIVE CONTROL|POSITIVE CONTROL|RANDOM CONTROL|"
    r"CONTROL|DEGENERATE(?: CONTROL)?)\b",
    re.IGNORECASE,
)

#: An estimate and its interval as people write them: `+0.400 [+0.200, +0.600]`. The estimate has to come right before
#: the bracket, but a line may end between them. All three need a decimal point, because a whole number such as 1 would
#: fit far too many results.
PROSE_TRIPLE = re.compile(
    r"(?<![\d.])([+-]?\d+\.\d+)\s*[\[(]\s*([+-]?\d+\.\d+)\s*,\s*"
    r"([+-]?\d+\.\d+)\s*[\])]"
)

#: The texts in which quoted results are looked for, and the folders that are left out. Those hold data, code and what
#: programs wrote.
PROSE_GLOBS: tuple[str, ...] = ("*.md", "*.txt", "context.toml", "context.pending.toml")
PROSE_SKIP: tuple[str, ...] = (
    "results",
    "figures",
    "data",
    "work",
    "logs",
    "scripts",
    ".snakemake",
    ".git",
    "__pycache__",
    ".pytest_cache",
)

#: A file of more than 2 MB is a table and not a text, so it is not read. The limit is our own choice.
MAX_PROSE_BYTES = 2_000_000

#: A quoted estimate that fits more than three claims is left alone, because nobody can tell which of them it quotes.
#: This happens with numbers like 0.00. The three is our own choice.
MAX_CANDIDATES = 3


def _finite(v: Any) -> float | None:
    """The value as a float, or None if it is not a finite number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _name(row: dict) -> str:
    """What to call a claim in a warning: its id, or its two columns if it has none."""
    return row.get("id") or f"{row.get('x')} ~ {row.get('y')}"


def _method_range(row: dict) -> tuple[float | None, float | None]:
    """The lowest and the highest value that the method of a claim can give. None stands for an open end."""
    return METHOD_RANGE.get(str(row.get("method")), (None, None))


def _claimed_ends(row: dict) -> list[Any] | None:
    """The two ends of the claimed range, or None if the claim is about a single number."""
    ends = row.get("claimed_range")
    return ends if isinstance(ends, list) and len(ends) == 2 else None


def at_a_bound(row: dict) -> str | None:
    """In words, the end that the estimate sits on, or None if it is not at one.

    There are two kinds of ends: what the method can give at most or at least, such as 1 for a share, and a bound of
    the claimed range. The numbers have to be exactly equal. If a small distance were allowed, a binding constant of
    1e-12 mol/L would count as 0.
    """
    v = _finite(row.get("estimate"))
    if v is None:
        return None
    lo, hi = _method_range(row)
    if hi is not None and v == hi:
        return f"the highest value {row['method']} can produce ({hi:g})"
    if lo is not None and v == lo:
        return f"the lowest value {row['method']} can produce ({lo:g})"
    ends = _claimed_ends(row)
    if ends is not None:
        for end, name in ((ends[1], "upper"), (ends[0], "lower")):
            b = _finite(end)
            if b is not None and v == b:
                return f"the {name} bound of its own claimed range ({b:g})"
    return None


def kept_rows(row: dict) -> int | None:
    """How many rows of the table the estimate comes from.

    `n_units` counts independent units, and one unit can have many rows. So it only stands in where `n_rows` is
    missing.
    """
    for key in ("n_rows", "n_units"):
        v = row.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            return v
    return None


def dropped_share(row: dict) -> tuple[int, int, float] | None:
    """How many rows were dropped, how many went in, and the share of the two. None if nothing was dropped."""
    d = row.get("dropped")
    n = kept_rows(row)
    if not isinstance(d, int) or isinstance(d, bool) or d <= 0 or n is None:
        return None
    rows_in = n + d
    if rows_in == 0:
        return None
    return d, rows_in, d / rows_in


def worst_case_share(row: dict, dropped: int) -> float | None:
    """The share as it would be if every dropped row had come out the other way, or None if that is unknown.

    This is one number without an interval. It shows how much the dropped rows could matter, and not which verdict the
    claim would have had.
    """
    if str(row.get("method", "")) not in SHARE_METHODS:
        return None
    v = _finite(row.get("estimate"))
    n = kept_rows(row)
    if v is None or n is None or n <= 0:
        return None
    # `fraction` does not say how many rows passed, but that follows from the share and the number of rows.
    n_success = row.get("n_success")
    k = float(n_success) if isinstance(n_success, int) and not isinstance(n_success, bool) else v * n
    # The other way is the one that leads away from the estimate: down from a high share, up from a low one.
    if v >= 0.5:
        return k / (n + dropped)
    return (k + dropped) / (n + dropped)


def _in_claimed_range(row: dict, v: float) -> bool | None:
    """Whether the value lies in the claimed range, or None if the claim is about a single number.

    None does not mean no. A single number is compared with an interval, and `v` has none, so nothing can be said.
    """
    ends = _claimed_ends(row)
    if ends is None:
        return None
    lo, hi = (_finite(end) for end in ends)
    return (lo is None or lo <= v) and (hi is None or v <= hi)


def one_column(row: dict) -> bool:
    """Whether the claim reads a single column, written as x = y.

    Then a dropped row is one that has no usable value in this very column. With two columns it could be either.
    """
    x, y = row.get("x"), row.get("y")
    return bool(x) and x == y


def _fixed_by_construction(row: dict) -> dict | None:
    """A warning if all units gave the same value, and it is not at an end (see `at_a_bound`).

    The bootstrap draws whole units again and again, so an interval without any width means that the units do not
    differ at all. Take the free energy of changing a ligand into itself. Both end states have the same energy in every
    frame, so MBAR gives exactly 0 whatever was sampled, and a claim of 0 agrees even if the simulation is broken.
    """
    est = _finite(row.get("estimate"))
    if est is None or not has_no_width(row):
        return None
    n = row.get("n_units")
    # A single unit has nothing to differ from.
    if not isinstance(n, int) or n < 2:
        return None
    # At an end, equal values can be nothing special: every unit can pass a test. `_cannot_fail` warns there if rows
    # were dropped, and `_unanimous_share` if the units are few.
    if at_a_bound(row) is not None:
        return None
    # Copies that were moved by 5 angstrom all read 5, if the distance is measured correctly.
    if is_distance(row) and validates_a_distance(row):
        return None
    # To test a paired difference, one compares a column with a copy of itself. Then 0 with the interval [0, 0] is the
    # right answer, because it shows that both columns are resampled together. So every claim with a `baseline` is left
    # alone.
    if str(row.get("baseline") or "").strip():
        return None
    # This asks every claim and not only those that call themselves a control, because many a known answer does not.
    unit = row.get("resampling_unit") or "unit"
    return {
        "claim": _name(row),
        "id": row.get("id", ""),
        "code": FIXED_BY_CONSTRUCTION,
        "method": row.get("method"),
        "verdict": row.get("verdict", ""),
        "estimate": est,
        "n_units": n,
        "resampling_unit": row.get("resampling_unit"),
        "why": (
            f"{row.get('method')} = {est:g} has an interval of zero width: it comes out exactly the same whichever of "
            f"the {n} {unit}(s) are drawn. Measured or simulated numbers rarely do that, so check whether this one "
            f"could have come out differently. For a column compared with a copy of itself it is right."
        ),
        "detail": "zero-width resampled interval over 2 or more units at an interior value",
    }


def _allows_everything(row: dict) -> bool:
    """Whether the claimed range holds everything that the method can give, such as [-1, 1] for a correlation."""
    ends, (low, high) = _claimed_ends(row), _method_range(row)
    if ends is None:
        return False
    return ends[0] <= (-math.inf if low is None else low) and ends[1] >= (math.inf if high is None else high)


def _about_the_drops(
    row: dict, bound: str, dropped: int, rows_in: int, worst: float | None, decided: bool | None
) -> str:
    """The text of a warning about dropped rows: how many there were, and how much they could matter.

    `worst` is the share if they had all come out the other way, and `decided` is whether that lies outside the
    claimed range. Each is None if that cannot be said.
    """
    share, n_units = dropped / rows_in, row.get("n_units")
    material = ", which is material" if share >= MATERIAL_DROP else ""
    over = f", over {n_units} {row.get('resampling_unit') or 'unit'}(s)" if isinstance(n_units, int) else ""
    why = (
        f"{row.get('method')} = {row['estimate']} sits on {bound} and {dropped} of the {rows_in} rows that went in "
        f"were dropped ({share:.1%}{material}{over}). "
    )
    if one_column(row):
        why += (
            "The claim reads one column (x = y), so every dropped row was dropped for the very property it measures: "
            "the rows that could have failed are the rows that are gone. "
        )
    else:
        why += (
            "The claim reads two columns, so the row does not say which of them the drops came from; read the rule "
            "that wrote the table. "
        )
    if worst is not None:
        why += (
            f"Had every dropped row come back the other way the share would be {worst:.4g}, a point and not an "
            f"interval"
        )
        if decided is None:
            why += (
                ", and this claim states a point value rather than a range, so whether that would have changed the "
                "verdict is a question about an interval nobody has. "
            )
        elif decided:
            why += ", outside the claimed range: the drops alone decided this verdict. "
        else:
            why += (
                ", still inside the claimed range, so the drops could not have changed the verdict, which is not the "
                "same as the dropped rows being accounted for. "
            )
    return why + "A pass that the dropped rows could not have prevented is not evidence that it would have held."


def _cannot_fail(row: dict) -> dict | None:
    """A warning if the claim agrees, but no data could have refuted it, or maybe only the rows that were dropped."""
    if row.get("verdict") != AGREES:
        return None
    if _allows_everything(row):
        lo, hi = row["claimed_range"]
        return {
            "claim": _name(row),
            "code": CANNOT_FAIL,
            "method": row.get("method"),
            "verdict": AGREES,
            "estimate": row.get("estimate"),
            "claimed_range": row["claimed_range"],
            "why": (
                f"the claimed range [{lo:g}, {hi:g}] holds everything that {row.get('method')} can give, so no data "
                f"could have refuted it. Register a range that leaves out what you would see if the claim were false."
            ),
        }
    # Otherwise the estimate has to be at an end, with rows dropped on the way.
    bound, drops = at_a_bound(row), dropped_share(row)
    if bound is None or drops is None:
        return None
    dropped, rows_in, share = drops
    # What if the dropped rows had all come out the other way? If the share would then lie outside the claimed range,
    # it was the dropping that decided the verdict. For a claimed number, nobody can say.
    worst = worst_case_share(row, dropped)
    inside = None if worst is None else _in_claimed_range(row, worst)
    decided = None if inside is None else not inside
    return {
        "claim": _name(row),
        "code": CANNOT_FAIL,
        "method": row.get("method"),
        "verdict": row.get("verdict"),
        "estimate": row.get("estimate"),
        "bound": bound,
        "dropped": dropped,
        "rows_in": rows_in,
        "n_units": row.get("n_units"),
        "dropped_share": round(share, 6),
        "material": share >= MATERIAL_DROP,
        "dropped_for_the_measured_property": one_column(row),
        "worst_case_share": None if worst is None else round(worst, 6),
        "drops_alone_decided_it": decided,
        "why": _about_the_drops(row, bound, dropped, rows_in, worst, decided),
    }


def has_no_width(row: dict) -> bool:
    """Whether there is an interval and both its ends are the same number."""
    lo, hi = _finite(row.get("ci_lo")), _finite(row.get("ci_hi"))
    return lo is not None and lo == hi


def _no_width_limit(row: dict) -> dict | None:
    """A warning if a claimed number agrees, and nothing says how wide its interval may be.

    `max_ci_width` in the row is the limit that `relate` used, and None means that there was none. `relate` writes this
    key only for a claimed number. If such a claim lacks it, the row comes from an older version, and nothing is known.
    """
    if row.get("verdict") != AGREES or "max_ci_width" not in row:
        return None
    # A limit as wide as everything the method can give is no limit either.
    limit, (low, high) = row["max_ci_width"], _method_range(row)
    if limit is not None and (low is None or high is None or limit < high - low):
        return None
    lo, hi = _finite(row.get("ci_lo")), _finite(row.get("ci_hi"))
    if row.get("claimed") is None or lo is None or hi is None or has_no_width(row):
        return None
    says = (
        "the claim does not say how wide is too wide"
        if limit is None
        else f"no interval of {row.get('method')} is wider than its `max_ci_width` of {limit:g}"
    )
    return {
        "claim": _name(row),
        "code": NO_WIDTH_LIMIT,
        "method": row.get("method"),
        "verdict": AGREES,
        "estimate": row.get("estimate"),
        "claimed": row["claimed"],
        "n_units": row.get("n_units"),
        "why": (
            f"claimed {row['claimed']} lies in [{lo:.4g}, {hi:.4g}], every other value there would have agreed as "
            f"well, and {says}. State `max_ci_width` in the unit of the value, or a `claimed_range = [lo, hi]`, in "
            f"the next claim: a limit written after its interval was seen is not a prediction."
        ),
    }


#: The shares whose interval comes from resampling, and the key that says how many units each of them is a share of.
RESAMPLED_SHARES = {
    "fraction": "n_units",
    "sign_test": "n_units",
    "recall": "n_units_denominator",
    "precision": "n_units_denominator",
}


def verdict_on(row: dict, lo: float, hi: float) -> str | None:
    """The verdict that the claim would have with another interval, or None if the row does not say what was claimed.

    The rules are those of `relate`. The interval has to lie inside the claimed range, or it has to hold the claimed
    number and be narrow enough.
    """
    ends, claimed, limit = _claimed_ends(row), row.get("claimed"), row.get("max_ci_width")
    if ends is not None:
        a, b = ends
        return AGREES if a <= lo and hi <= b else REFUTED if hi < a or lo > b else UNVERIFIABLE
    if claimed is None:
        return None
    if not lo <= claimed <= hi:
        return REFUTED
    return UNVERIFIABLE if limit is not None and hi - lo > limit else AGREES


def _unanimous_share(row: dict) -> dict | None:
    """A warning if all units gave the same answer, and an exact interval would lead to another verdict.

    Every resample of 3 out of 3 is 3 out of 3, so the bootstrap interval is [1, 1] however few units there are. The
    exact interval, computed from the binomial distribution (Clopper and Pearson, 1934), goes from 0.29 to 1.
    """
    method, est = str(row.get("method")), _finite(row.get("estimate"))
    n = row.get(RESAMPLED_SHARES.get(method, ""))
    if (
        row.get("verdict") not in (AGREES, REFUTED)
        or not has_no_width(row)
        or est not in (0.0, 1.0)
        or not isinstance(n, int)
    ):
        return None
    # The range allows one value only: all of them, or none. That is a count and not an estimate, and the exact
    # interval would never be narrow enough for it.
    ends = _claimed_ends(row)
    if ends is not None and max(ends[0], 0.0) == min(ends[1], 1.0):
        return None
    k = n if est == 1.0 else 0
    exact = clopper_pearson(k, n)
    outcome = verdict_on(row, *exact) if exact else None
    if not exact or outcome in (None, row["verdict"]):
        return None
    # Name the method that computes the exact interval, and the table that it needs.
    unit = row.get("resampling_unit") or "row"
    which = f" {DENOMINATORS[method][1]}" if method in DENOMINATORS else ""
    instead = (
        "`topn_recovery` with the truth as x and the prediction as y"
        if method == "recall"
        else f"`binomial_count` on {'the rows' if unit == 'row' else f'one row per {unit}'}{which}"
    )
    return {
        "claim": _name(row),
        "code": UNANIMOUS_SHARE,
        "method": method,
        "verdict": row["verdict"],
        "estimate": est,
        "n_units": n,
        "exact_ci": [round(v, 6) for v in exact],
        "exact_verdict": outcome,
        "why": (
            f"all {n} {unit}(s){which} gave the same answer, so every resample does too and the interval has no width "
            f"however few they are. The exact 95% interval for {k} of {n} is [{exact[0]:.4g}, {exact[1]:.4g}], on "
            f"which this claim would be {outcome} and not {row['verdict']}. If they are a sample, use {instead}. A "
            f"count of everything there is can stand as it is."
        ),
    }


def _no_resampling_unit(row: dict) -> dict | None:
    """A warning if the claim was decided with every row as an independent unit, because it names none.

    Rows of one sample, one run or one person resemble each other. If each of them counts, the interval is too narrow.
    """
    # The second key is for a claim over two tables that are not joined, and only such a claim has it. If the first is
    # missing altogether, the row comes from an older version, and then nothing is known.
    key = next((k for k in ("resampling_unit", "y_resampling_unit") if k in row and not row[k]), None)
    if (
        row.get("verdict") not in (AGREES, REFUTED)
        or key is None
        or _finite(row.get("ci_lo")) is None
        or has_no_width(row)
    ):
        return None
    n = row.get("n_units" if key == "resampling_unit" else "n_units_y")
    return {
        "claim": _name(row),
        "code": NO_RESAMPLING_UNIT,
        "method": row.get("method"),
        "verdict": row["verdict"],
        "n_units": n,
        "why": (
            f"the claim names no `{key}`, so each of the {n} rows counted as independent. If several of them come "
            f"from one sample, run or person, the interval is too narrow. In the next claim, name the column that "
            f"says which rows belong together, or a column with a label of its own on every row."
        ),
    }


def is_control(row: dict) -> bool:
    """Whether a claim calls itself a control, a degenerate case or a known answer.

    Only two places count: a word in capitals in its id (or the ending `_control`), and the first words of its
    evidence. Many claims mention a control further on, because they are compared with one.

    Parameters
    ----------
    row : dict
        One claim with its verdict.

    Examples
    --------
    >>> is_control({"id": "S2_shuffled_labels_CONTROL"})
    True
    >>> is_control({"id": "S1_score_beats_its_control_on_both_targets"})
    False
    """
    ident = str(row.get("id") or "")
    tokens = [t for t in re.split(r"[_\s-]+", ident) if t]
    joined = "_".join(tokens)
    for tok in CONTROL_TOKENS:
        if re.search(rf"(?:^|_){re.escape(tok)}(?:_|$)", joined):
            return True
    # In small letters the word counts only at the end. `beats_its_control_on_both_targets` is no control.
    if ident.lower().endswith("_control"):
        return True
    ev = row.get("evidence")
    if isinstance(ev, dict):
        return bool(CONTROL_LABEL.match(str(ev.get("source", "") or "")))
    return False


def _refuted_control(row: dict) -> dict | None:
    """A warning if a control, a degenerate case or a known answer was refuted."""
    if row.get("verdict") != REFUTED or not is_control(row):
        return None
    return {
        "claim": _name(row),
        "code": REFUTED_CONTROL,
        "method": row.get("method"),
        "verdict": REFUTED,
        "estimate": row.get("estimate"),
        "claimed": row.get("claimed"),
        "claimed_range": row.get("claimed_range"),
        "why": (
            f"a control or known answer was refuted. Check whether its claimed value is right. If it is, do not trust "
            f"the other claims until you know the reason. Its verdict: {row.get('why', '')}"
        ),
    }


def scrutinise(rows: list[dict]) -> list[dict]:
    """Collect the warnings about a list of finished verdicts.

    Parameters
    ----------
    rows : list of dict
        The claims with their verdicts, which is `relationships` in `results/claims.json`.

    Returns
    -------
    list of dict
        Every warning has a `code`, the `claim` that it is about, and `why`, the text for the reader. The numbers
        behind it are there too, under keys that depend on the code.

    Examples
    --------
    >>> row = {"id": "C1", "method": "pearson", "estimate": 0.4, "claimed_range": [-1.0, 1.0], "verdict": "agrees"}
    >>> [(warning["code"], warning["claim"]) for warning in scrutinise([row])]
    [('cannot_fail', 'C1')]
    """
    # These look at one claim at a time.
    out: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        for check in (
            _cannot_fail,
            _refuted_control,
            _fixed_by_construction,
            _no_width_limit,
            _unanimous_share,
            _no_resampling_unit,
        ):
            found = check(row)
            if found is not None:
                out.append(found)
    # This one needs them all, because one claim that tests the measurement is enough for every distance beside it.
    out.extend(_unvalidated_distance([r for r in rows if isinstance(r, dict)]))
    return out


def is_distance(row: dict) -> bool:
    """Whether a claim is about a distance, going by the units of its columns.

    Parameters
    ----------
    row : dict
        One claim with its verdict.

    Examples
    --------
    >>> is_distance({"y_unit": "angstrom"}), is_distance({"y_unit": "kcal/mol"})
    (True, False)
    """
    for key in ("y_unit", "unit", "x_unit"):
        u = str(row.get(key) or "").strip().lower()
        if u in DISTANCE_UNITS:
            return True
    return False


def validates_a_distance(row: dict) -> bool:
    """Whether a claim shows that a known displacement is measured correctly.

    Four things are needed. The claim calls itself a control or a known answer, it speaks of a displacement, it agrees,
    and its estimate is not 0. A copy that was moved and still reads 0 is the very mistake that such a claim has to
    find.

    Parameters
    ----------
    row : dict
        One claim with its verdict.

    Examples
    --------
    >>> row = {"id": "copy_moved_by_5A_KNOWN_ANSWER", "estimate": 5.0, "verdict": "agrees"}
    >>> validates_a_distance(row), validates_a_distance(row | {"estimate": 0.0})
    (True, False)
    """
    # Other claims use the same words for a chemical shift, or for a water that a ligand displaces.
    if not is_control(row):
        return False
    # Not its `why`: `relate` writes that, and for a `stratified_dF` it always has the word "shift" in it.
    text = f"{row.get('id', '')} {row.get('evidence', '')}"
    if not _DISPLACEMENT_WORDS.search(text.replace("_", " ")):
        return False
    if str(row.get("verdict", "")).lower() != AGREES:
        return False
    est = _finite(row.get("estimate"))
    # Rounded, because a copy that is laid back on itself can read 1e-15.
    return est is not None and round(est, 6) != 0.0


def _unvalidated_distance(rows: list[dict]) -> list[dict]:
    """A warning for every claim about a distance, if no claim beside it tests the measurement.

    A distance that is measured wrongly can come out as 0, which looks like the best possible result. For example,
    RDKit's `GetBestRMS` lays one molecule on the other before it measures. A ligand 25 angstrom away from its place
    then gets 0, where `CalcRMS` leaves it in place and gives 25. One more claim is enough to find this out: move a
    copy by a known distance, and measure it with the same code.
    """
    distances = [r for r in rows if is_distance(r)]
    if not distances:
        return []
    if any(validates_a_distance(r) for r in rows):
        return []
    why = (
        "no control or known answer in this project tests that this distance is measured correctly. A program that "
        "first lays one molecule on the other can report 0 for a wrong pose. Move copies of at least three poses by a "
        "known distance, measure them in the same way, and claim that distance with a small tolerance, such as "
        "`claimed_range = [4.9, 5.1]`. The `id` of that claim needs `moved` and, in capitals, `KNOWN_ANSWER`, as in "
        "`copy_moved_by_5A_KNOWN_ANSWER`."
    )
    # Every warning needs `claim` and `why`, because `relate` prints them. `id` and `detail` are for programs that read
    # those.
    return [
        dict(
            code=UNVALIDATED_DISTANCE,
            id=r.get("id", ""),
            claim=_name(r),
            why=why,
            detail=why,
            unit=str(r.get("y_unit") or r.get("unit") or ""),
            estimate=r.get("estimate"),
            verdict=r.get("verdict", ""),
            n_distance_claims=len(distances),
        )
        for r in distances
    ]


def _decimals(text: str) -> int:
    """How many decimals a number was printed with."""
    _, _, frac = text.partition(".")
    return len(frac)


def _matches(printed: str, value: Any) -> bool:
    """Whether a printed number is this value, give or take one in its last decimal.

    Rounding explains only half of that. But people also cut a number off, so 0.3456 may stand for 0.345678, and that
    is no contradiction. The 1e-9 is for the rounding errors of the computer.
    """
    v = _finite(value)
    if v is None:
        return False
    d = _decimals(printed)
    return abs(v - float(printed)) <= (10.0**-d) + 1e-9


def prose_files(root: Path) -> list[Path]:
    """The texts of a project that a person wrote: Markdown files, notes and `context.toml`."""
    found: list[Path] = []
    for pattern in PROSE_GLOBS:
        for p in sorted(root.rglob(pattern)):
            rel = p.relative_to(root).parts
            if any(part in PROSE_SKIP for part in rel[:-1]):
                continue
            if p.is_file() and p.stat().st_size <= MAX_PROSE_BYTES:
                found.append(p)
    return found


def prose_conflicts(root: Path | str, rows: list[dict], seen: Counter[str] | None = None) -> list[dict]:
    """Find results that a text of the project quotes differently from the verdicts.

    Only one way of writing them is read: the estimate right before its interval, as in `0.400 [0.200, 0.600]`. It is a
    conflict if a claim has this estimate and another interval. If no claim has the estimate, the text is about
    something else, and if more than three have it, nobody can tell which one is meant. Then nothing is said. Reading
    more than this would raise false alarms, and then nobody reads the real ones.

    Parameters
    ----------
    root : Path or str
        The folder of the project.
    rows : list of dict
        The claims with their verdicts.
    seen : Counter, optional
        Is filled with how many such results were `read`, and how many `matched` a claim.

    Returns
    -------
    list of dict
        One warning for each conflict, with the `file` and the `line` where it stands.
    """
    root = Path(root)
    seen = Counter() if seen is None else seen
    # Only a claim with an estimate and an interval can be quoted like this.
    usable = [
        r
        for r in rows
        if isinstance(r, dict)
        and _finite(r.get("estimate")) is not None
        and _finite(r.get("ci_lo")) is not None
        and _finite(r.get("ci_hi")) is not None
    ]
    out: list[dict] = []
    for path in prose_files(root):
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        # Search the whole text and not each line, because a line can end between the estimate and its bracket.
        for m in PROSE_TRIPLE.finditer(text):
            seen["read"] += 1
            line_no = text.count("\n", 0, m.start()) + 1
            est, lo, hi = m.group(1), m.group(2), m.group(3)
            # Which claims have this estimate, and does the interval fit one of them?
            same_estimate = [r for r in usable if _matches(est, r["estimate"])]
            if not same_estimate or len(same_estimate) > MAX_CANDIDATES:
                continue
            if any(_matches(lo, r["ci_lo"]) and _matches(hi, r["ci_hi"]) for r in same_estimate):
                seen["matched"] += 1
                continue
            # It fits none, so show the text beside what the claims say.
            names = ", ".join(str(_name(r)) for r in same_estimate[:4])
            shown = "; ".join(f"{r['estimate']:.6g} [{r['ci_lo']:.6g}, {r['ci_hi']:.6g}]" for r in same_estimate[:4])
            out.append(
                {
                    "claim": same_estimate[0].get("id") or "",
                    "code": PROSE_CONFLICT,
                    "file": str(path.resolve()),
                    "line": line_no,
                    "prose": f"{est} [{lo}, {hi}]",
                    "candidates": [str(r.get("id") or "") for r in same_estimate[:4]],
                    "why": (
                        f"{path.resolve()}:{line_no} quotes {est} [{lo}, {hi}]. The estimate matches "
                        f"the adjudicated row(s) {names}, whose interval is not that one: {shown}. "
                        f"The verdict is what the verdict file says, and prose is not a source."
                    ),
                }
            )
    return out


def audit(root: Path | str, claims: Path | str | None = None) -> dict:
    """Collect all warnings about one project: about its verdicts, its texts, and claims that were changed.

    Nothing is computed again. The verdicts are read from the file that `relate` wrote.

    Parameters
    ----------
    root : Path or str
        The folder of the project.
    claims : Path or str, optional
        The file with the verdicts, if it is not `results/claims.json`. A project without claims of its own can be
        checked against the results that its texts quote.

    Returns
    -------
    dict
        `warnings` is the list and `total` its length, and `counts` has the number for each code. `claims_read` says
        how many claims there were, and `quoted` how many results in the texts were `read` and `matched`. `root` and
        `claims` are the paths.

    Raises
    ------
    FileNotFoundError
        If there is no file with verdicts.
    ProjectError
        If that file is damaged.
    """
    root = Path(root)
    path = Path(claims) if claims is not None else root / "results" / "claims.json"
    doc = read_verdicts(root) if claims is None else read_json(path)
    rows = doc.get("relationships") or []
    seen: Counter[str] = Counter(read=0, matched=0)
    found = scrutinise(rows) + changed(root) + prose_conflicts(root, rows, seen)
    counts: dict[str, int] = {c: 0 for c in CODES}
    for w in found:
        counts[w["code"]] = counts.get(w["code"], 0) + 1
    return {
        "root": str(root.resolve()),
        "claims": str(path.resolve()),
        "claims_read": len(rows),
        "warnings": found,
        "counts": counts,
        "quoted": dict(seen),
        "total": len(found),
    }


def render(w: dict) -> str:
    """One warning as a text of two lines.

    Examples
    --------
    >>> print(render({"code": "refuted_control", "claim": "C1", "why": "The known answer was not found."}))
      REFUTED_CONTROL  C1
          The known answer was not found.
    """
    where = f" {w['file']}:{w['line']}" if w.get("file") else ""
    advice = " (advice)" if w["code"] in ADVICE else ""
    return f"  {w['code'].upper():16} {w.get('claim') or '?'}{where}{advice}\n      {w['why']}"


@command
def main(argv: list[str] | None = None) -> int:
    """The command `python -m claimcheck.scrutiny`.

    Its exit status is 1 only if `--check` was asked for, and 2 if a file is missing or cannot be opened.
    """
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.scrutiny",
        description="Look for claims that could not have failed, controls that were refuted, and text that "
        "contradicts a result. It only warns and changes no verdict.",
    )
    ap.add_argument("root", nargs="?", default=".", help="the experiment directory")
    ap.add_argument("--claims", help="the verdict file (default: <root>/results/claims.json)")
    ap.add_argument(
        "--check",
        action="store_true",
        help=f"exit 1 if anything but advice ({', '.join(ADVICE)}) was raised, for a caller that wants a status",
    )
    ap.add_argument("--json", metavar="OUT", help="write the full report here")
    a = ap.parse_args(argv)
    # The warnings, and how many there are of each kind.
    rep = audit(a.root, a.claims)
    for w in rep["warnings"]:
        print(render(w))
    print(
        f"\n{rep['total']} warning(s) over {rep['claims_read']} claim(s) in {rep['claims']}"
        + (": " + ", ".join(f"{k} {v}" for k, v in rep["counts"].items() if v) if rep["total"] else "")
    )
    # Say also how many quoted results were read. Without it, no warning could be taken for a sign that all texts are
    # right.
    (read, matched), against = rep["quoted"].values(), rep["counts"][PROSE_CONFLICT]
    print(
        f"  {read} result(s) in the prose are written as `estimate [low, high]`: {matched} match a claim, "
        f"{against} contradict one, {read - matched - against} match none. Tables, notebooks and other wordings are "
        "not read, and a match does not show that the sentence is about that claim."
    )
    if rep["total"]:
        print("  None of these changes a verdict. Most point to a mistake, but some are intended, so look at each.")
    # Say which of them are advice, because those do not count for the exit status.
    advice = {c: rep["counts"][c] for c in ADVICE if rep["counts"][c]}
    if advice:
        print(f"  {sum(advice.values())} of them are advice ({', '.join(advice)}), which --check does not fail on.")
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"  -> {out}")
    return 1 if a.check and rep["total"] > sum(advice.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
