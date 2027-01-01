"""How wide an interval may be before "agrees" says nothing.

A statistic that runs between two fixed ends has a limit of half that span. A value in the user's own
unit has no such limit, so a claim that agrees without naming one gets the warning `no_width_limit`.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from claimcheck.relate import AGREES, ESTIMATORS, METHOD_RANGE, REFUTED, UNVERIFIABLE, check, default_width_limit
from claimcheck.scrutiny import CANNOT_FAIL, NO_WIDTH_LIMIT, scrutinise
from claimcheck.validate import validate


def adjudicate(tmp_path: Path, cols: dict[str, list], *claims: str) -> tuple[list[dict], list[tuple[str, str]]]:
    """The results of some claims over one table, and the warnings as pairs of claim and name."""
    names = list(cols)
    n = len(cols[names[0]])
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "d.csv").write_text(
        "\n".join(
            [",".join(["row", *names])] + [",".join([f"r{i}", *(str(cols[c][i]) for c in names)]) for i in range(n)]
        )
        + "\n"
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "w"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\nresampling_unit = "row"\n\n'
        + "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "kcal/mol"\n\n' for c in names)
        + "".join(f'[[relationships]]\nid = "C{i}"\n{c}\n\n' for i, c in enumerate(claims))
    )
    d = check(tmp_path)
    return d["relationships"], [(w["claim"], w["code"]) for w in d["warnings"]]


def mean(extra: str) -> str:
    return f'x = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "mean"\n{extra}'


THREE = {"v": [-9.0, 1.0, 12.0]}


def test_three_numbers_that_hold_three_contradictory_claims_say_so(tmp_path):
    rows, warned = adjudicate(tmp_path, THREE, mean("claimed = -8.0"), mean("claimed = 0.0"), mean("claimed = 11.0"))
    assert [r["verdict"] for r in rows] == [AGREES] * 3  # a warning, never a changed verdict
    assert warned == [(f"C{i}", NO_WIDTH_LIMIT) for i in range(3)] and all(r["max_ci_width"] is None for r in rows)
    w = check(tmp_path)["warnings"][1]
    assert all(words in w["why"] for words in ("claimed 0.0 lies in [-9, 12]", "max_ci_width", "claimed_range"))


@pytest.mark.parametrize("limit, verdict", [(0, UNVERIFIABLE), (20.9, UNVERIFIABLE), (21.0, AGREES), (21.1, AGREES)])
def test_a_declared_limit_decides_a_value_claim_at_its_own_width(tmp_path, limit, verdict):
    """The interval for the mean of -9, 1 and 12 is [-9, 12], which is exactly 21 wide. The limit is the
    widest interval that still agrees. With 0 the result has to be exact."""
    (r,), warned = adjudicate(tmp_path, THREE, mean(f"claimed = 0.0\nmax_ci_width = {limit}"))
    assert (r["ci_lo"], r["ci_hi"]) == (-9.0, 12.0) and r["verdict"] == verdict and r["max_ci_width"] == limit, r[
        "why"
    ]
    assert warned == [] and not [p for p in validate(tmp_path)["problems"] if p["key"] == "max_ci_width"]


@pytest.mark.parametrize("limit, verdict", [(0.6, AGREES), (0.59, UNVERIFIABLE)])
@pytest.mark.parametrize("method", ["fraction", "sign_test"])
def test_an_interval_exactly_as_wide_as_the_limit_is_not_wider(tmp_path, method, limit, verdict):
    """5 of 10 gives [0.2, 0.8]. To a computer 0.8 - 0.2 is 0.6000000000000001, and that is not wider
    than a limit of 0.6."""
    (r,), _ = adjudicate(
        tmp_path,
        {"v": [1] * 5 + [0] * 5},
        mean(f"claimed = 0.5\nmax_ci_width = {limit}").replace('"mean"', f'"{method}"'),
    )
    assert (r["ci_lo"], r["ci_hi"]) == (0.2, 0.8) and r["verdict"] == verdict, r["why"]


def test_a_limit_does_not_rescue_or_excuse_a_refutation(tmp_path):
    rows, warned = adjudicate(tmp_path, THREE, mean("claimed = 40.0\nmax_ci_width = 2.0"), mean("claimed = 40.0"))
    assert [r["verdict"] for r in rows] == [REFUTED, REFUTED] and warned == []


def test_the_claims_that_do_not_need_a_limit_are_not_told_to_state_one(tmp_path):
    rng = random.Random(1)
    cols = {"v": [round(rng.gauss(0, 1), 4) for _ in range(30)], "same": [5.0] * 30}
    rows, warned = adjudicate(
        tmp_path,
        cols,
        mean("claimed_range = [-3.0, 3.0]"),  # a range is its own limit
        mean("claimed = 5.0").replace("d.v", "d.same"),  # an interval without a width is not too wide
        mean("claimed_range = [-0.01, 0.01]"),  # nothing was decided
    )
    assert [r["verdict"] for r in rows] == [AGREES, AGREES, UNVERIFIABLE]
    assert NO_WIDTH_LIMIT not in [c for _, c in warned]


def test_a_row_written_before_the_limit_was_recorded_is_left_alone():
    """An older result file has no key `max_ci_width`, so it does not say whether the claim had a limit."""
    old = {
        "id": "C",
        "method": "mean",
        "kind": "value",
        "verdict": "agrees",
        "claimed": 1.0,
        "claimed_range": None,
        "estimate": 1.0,
        "ci_lo": 0.0,
        "ci_hi": 2.0,
        "ci_width": 2.0,
        "n_units": 9,
        "n_rows": 9,
        "dropped": 0,
    }
    assert scrutinise([old]) == []
    assert [w["code"] for w in scrutinise([old | {"max_ci_width": None}])] == [NO_WIDTH_LIMIT]


# ------------------------------------------------------------------------------- the statistics that run from 0 to 1


def screen(n_pos: int, n_neg: int, shift: float, seed: int) -> dict[str, list]:
    rng = random.Random(seed)
    label = [1] * n_pos + [0] * n_neg
    return {"active": label, "score": [round(shift * a + rng.gauss(0, 1), 5) for a in label]}


def scored(method: str, extra: str) -> str:
    alpha = "alpha = 20.0\n" if method == "bedroc" else ""
    return f'x = "d.active"\ny = "d.score"\nkind = "correlation"\nmethod = "{method}"\n{alpha}{extra}'


@pytest.mark.parametrize("method", ["roc_auc", "bedroc"])
def test_an_interval_over_half_of_zero_to_one_does_not_agree_by_default(tmp_path, method):
    few, many = screen(6, 12, 0.6, seed=0), screen(60, 120, 1.5, seed=2)
    # Few compounds give an interval that is wider than 0.5.
    (r,), _ = adjudicate(tmp_path / "few", few, scored(method, "claimed = 0.6"))
    assert 0.5 < r["ci_width"] < 1.0 and r["ci_lo"] < 0.6 < r["ci_hi"]
    assert (
        r["verdict"] == UNVERIFIABLE
        and "over the 0.5 at which it stops discriminating" in r["why"]
        and r["max_ci_width"] == 0.5
    )
    # A claim can set its own limit, and that one is used.
    (r,), warned = adjudicate(tmp_path / "wide", few, scored(method, "claimed = 0.6\nmax_ci_width = 1.0"))
    assert r["verdict"] == AGREES and r["max_ci_width"] == 1.0 and "and the claim allows 1" in r["why"]
    assert warned == [("C0", NO_WIDTH_LIMIT)], "no interval of a share is wider than 1, so this is no limit"
    # Many compounds give a narrow one. The claimed value is the estimate of a first run.
    (r,), _ = adjudicate(tmp_path / "probe", many, scored(method, "claimed_range = [0.0, 1.0]"))
    (r,), warned = adjudicate(tmp_path / "many", many, scored(method, f"claimed = {r['estimate']}"))
    assert r["ci_width"] < 0.5 and r["verdict"] == AGREES and warned == [], r["why"]


SHARES = ["fraction", "sign_test", "binomial_count", "topn_recovery", "recall", "precision", "f1"]


def share(tmp_path: Path, method: str, k: int, n: int, *extras: str) -> tuple[list[dict], list[tuple[str, str]]]:
    """Claims on k of n. Some methods read one column of n rows. The others read two columns, with n cases
    and 20 rows that are no cases."""
    case, hit = [1] * n + [0] * 20, [int(i < k) for i in range(n + 20)]
    if method in ("fraction", "sign_test", "binomial_count"):
        cols, xy = {"y": hit[:n]}, 'x = "d.y"\ny = "d.y"'
    else:  # recall is a share of the rows with y true, the rest of those with x true
        cols, xy = {"x": hit, "y": case} if method == "recall" else {"x": case, "y": hit}, 'x = "d.x"\ny = "d.y"'
    event = '\nevent = "true"' if method == "sign_test" else ""
    return adjudicate(tmp_path, cols, *(f'{xy}\nkind = "value"\nmethod = "{method}"{event}\n{e}' for e in extras))


@pytest.mark.parametrize("method", SHARES)
def test_a_share_with_a_wide_interval_does_not_hold_two_contradictory_claims(tmp_path, method):
    """The interval for 3 of 6 holds 0.25 and 0.8. Neither claim may agree, unless it allows an interval
    that wide."""
    rows, warned = share(
        tmp_path,
        method,
        3,
        6,
        "claimed = 0.25",
        "claimed = 0.8",
        "claimed = 0.8\nmax_ci_width = 1.0",
        "claimed_range = [0.0, 1.0]",
    )
    low, high, stated, ranged = rows
    assert low["ci_lo"] < 0.25 and high["ci_hi"] > 0.8 and low["ci_width"] > 0.5
    for r in (low, high):
        assert (
            r["verdict"] == UNVERIFIABLE
            and r["max_ci_width"] == 0.5
            and "half of what" in r["why"]
            and "0.5" in r["why"]
        ), r["why"]
    assert (
        stated["verdict"] == ranged["verdict"] == AGREES
        and stated["max_ci_width"] == 1.0
        and "max_ci_width" not in ranged
    )
    assert warned == [("C2", NO_WIDTH_LIMIT), ("C3", CANNOT_FAIL)], (
        "a share always agrees with these two, so each is told"
    )


@pytest.mark.parametrize("method", SHARES)
def test_a_share_with_a_narrow_interval_is_decided_as_before(tmp_path, method):
    (at, off), warned = share(tmp_path / "many", method, 40, 50, "claimed = 0.85", "claimed = 0.3")
    assert (at["verdict"], off["verdict"]) == (AGREES, REFUTED) and at["max_ci_width"] == 0.5 and warned == [], at[
        "why"
    ]
    (off,), _ = share(tmp_path / "wide", method, 4, 8, "claimed = 0.05")  # a refutation survives any width
    assert off["verdict"] == REFUTED and off["ci_width"] > 0.5


def test_a_share_without_a_width_is_not_too_wide(tmp_path):
    """Every resample of four of four is four of four, so the interval is [1, 1]. That is not too wide, and the warning
    `unanimous_share` says what is wrong with it. The exact interval of `binomial_count` has a width."""
    for method, verdict in (("fraction", AGREES), ("sign_test", AGREES), ("binomial_count", UNVERIFIABLE)):
        (r,), warned = share(tmp_path / method, method, 4, 4, "claimed = 1.0")
        assert r["verdict"] == verdict and [c for _, c in warned] == (
            ["unanimous_share"] if verdict == AGREES else []
        ), r["why"]


def test_the_default_is_half_the_span_of_every_statistic_that_has_one():
    assert {m: default_width_limit(m) for m in ESTIMATORS if default_width_limit(m) is not None} == {
        "pearson": 1.0,
        "spearman": 1.0,
        "kendall": 1.0,
        "roc_auc": 0.5,
        "bedroc": 0.5,
        "roc_auc_difference": 1.0,
        "bedroc_difference": 1.0,
        "spearman_difference": 2.0,
        "pearson_difference": 2.0,
    } | dict.fromkeys(SHARES, 0.5)
    assert {m for m, ends in METHOD_RANGE.items() if None not in ends} == {
        m for m in ESTIMATORS if default_width_limit(m) is not None
    }
    assert set(METHOD_RANGE) == set(ESTIMATORS) - {"pool_check"}  # a new method has to say what it can produce


def test_a_difference_of_errors_has_a_unit_and_so_no_default(tmp_path):
    rng = random.Random(4)
    truth = [rng.gauss(0, 3) for _ in range(20)]
    cols = {"t": truth, "a": [v + rng.gauss(0, 1) for v in truth], "b": [v + rng.gauss(0, 5) for v in truth]}
    body = 'x = "d.t"\ny = "d.a"\nbaseline = "d.b"\nkind = "correlation"\nmethod = "mae_difference"\nclaimed = -2.0\n'
    (bare, stated), warned = adjudicate(tmp_path, cols, body, body + "max_ci_width = 9.0")
    assert bare["verdict"] == stated["verdict"] == AGREES and warned == [("C0", NO_WIDTH_LIMIT)], bare["why"]
