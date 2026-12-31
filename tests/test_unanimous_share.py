"""`unanimous_share`: a warning for a share that was decided on units which all gave the same answer.

Every resample of 3 of 3 is again 3 of 3, so the interval is [1, 1] and "at least 0.9" agrees on three
units. The verdict stands, because a count of everything there is has nothing to estimate. For a
sample the exact interval (Clopper and Pearson) is the one to use, and the warning says where that one
would have decided otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE, check
from claimcheck.scrutiny import scrutinise

UNANIMOUS = "unanimous_share"


def share(
    tmp_path: Path, values: list[int], extra: str, method: str = "fraction", rows_each: int = 1
) -> tuple[dict, list[dict]]:
    """A claim on a column of 0 and 1 with one value for each unit: the result and its warnings."""
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "d.csv").write_text(
        "unit,ok\n" + "".join(f"u{i},{v}\n" for i, v in enumerate(values) for _ in range(rows_each))
    )
    event = 'event = "true"\n' if method == "sign_test" else ""
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "s"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "ok"\nunit = "1"\n\n[[relationships]]\nid = "S1"\nx = "d.ok"\ny = "d.ok"\nkind = "value"\n'
        f'method = "{method}"\nresampling_unit = "unit"\n{event}{extra}\n'
    )
    d = check(tmp_path)
    return d["relationships"][0], d["warnings"]


@pytest.mark.parametrize("method", ["fraction", "sign_test"])
def test_three_of_three_is_flagged_and_the_exact_count_is_not(tmp_path, method):
    r, (w,) = share(tmp_path / method, [1] * 3, "claimed_range = [0.9, 1.0]", method)
    assert r["verdict"] == AGREES and (r["ci_lo"], r["ci_hi"]) == (1.0, 1.0)
    assert w["code"] == UNANIMOUS and w["n_units"] == 3 and w["exact_verdict"] == UNVERIFIABLE
    assert w["exact_ci"] == pytest.approx([0.025 ** (1 / 3), 1.0], abs=1e-6)
    assert (
        "binomial_count" in w["why"]
        and "[0.2924, 1]" in w["why"]
        and "A count of everything there is can stand as it is" in w["why"]
    )
    exact, warned = share(tmp_path / "exact", [1] * 3, "claimed_range = [0.9, 1.0]", "binomial_count")
    assert exact["verdict"] == UNVERIFIABLE and warned == []


@pytest.mark.parametrize("value, claimed_range", [(1, "[0.9, 1.0]"), (0, "[0.0, 0.1]")], ids=["all", "none"])
@pytest.mark.parametrize("n, fires", [(35, True), (36, False)])
def test_it_stops_where_the_exact_interval_gives_the_same_answer(tmp_path, value, claimed_range, n, fires):
    """For n of n the exact interval begins at 0.025^(1/n). That passes 0.9 between 35 and 36 units, and
    from there on the exact interval agrees as well."""
    r, warned = share(tmp_path, [value] * n, f"claimed_range = {claimed_range}")
    assert r["verdict"] == AGREES and [w["code"] for w in warned] == ([UNANIMOUS] if fires else [])


@pytest.mark.parametrize("n, fires", [(10, True), (35, True), (36, False)])
def test_a_refutation_by_a_unanimous_sample_is_flagged_too(tmp_path, n, fires):
    r, warned = share(tmp_path, [1] * n, "claimed = 0.9")
    assert r["verdict"] == REFUTED and [w["code"] for w in warned] == ([UNANIMOUS] if fires else [])


@pytest.mark.parametrize(
    "claim",
    [
        "claimed = 1.0",
        "claimed = 0.9",
        "claimed = 0.6",
        "claimed = 1.0\nmax_ci_width = 0.2",
        "claimed_range = [0.9, 1.0]",
        "claimed_range = [0.5, 1.0]",
        "claimed_range = [0.0, 0.5]",
    ],
)
@pytest.mark.parametrize("n", [3, 10, 40, 300])
def test_it_fires_exactly_when_binomial_count_would_decide_otherwise(tmp_path, n, claim):
    """The warning names the method `binomial_count`, so it has to be right about what that would say."""
    r, warned = share(tmp_path / "f", [1] * n, claim)
    exact, _ = share(tmp_path / "b", [1] * n, claim, "binomial_count")
    assert ([w["code"] for w in warned] == [UNANIMOUS]) == (r["verdict"] != exact["verdict"]), (r["why"], exact["why"])
    assert [w["exact_verdict"] for w in warned] == [exact["verdict"]] * len(warned)


@pytest.mark.parametrize(
    "limit, fires", [("", False), ("\nmax_ci_width = 0.30", True), ("\nmax_ci_width = 0.31", False)]
)
def test_a_point_claim_of_one_is_flagged_when_the_exact_interval_passes_its_limit(tmp_path, limit, fires):
    """The exact interval for 10 of 10 is [0.692, 1], which is 0.308 wide."""
    r, warned = share(tmp_path, [1] * 10, f"claimed = 1.0{limit}")
    assert r["verdict"] == AGREES and [w["code"] for w in warned] == ([UNANIMOUS] if fires else [])


@pytest.mark.parametrize(
    "value, claim, fires",
    [
        (1, "claimed_range = [1.0, 1.0]", False),
        (1, "claimed_range = [1.0, inf]", False),
        (0, "claimed_range = [0.0, 0.0]", False),
        (1, "claimed_range = [0.99, 1.0]", True),
        (0, "claimed_range = [0.0, 0.01]", True),
        (1, "claimed = 1.0", True),
    ],
)
def test_a_range_of_one_value_gets_no_advice_it_could_not_follow(tmp_path, value, claim, fires):
    """A claim such as "every file has its checksum" is the range [1, 1]. No number of units brings the
    exact interval inside that, so there is nothing to advise."""
    r, warned = share(tmp_path, [value] * 3, claim)
    assert r["verdict"] == AGREES and [w["code"] for w in warned] == ([UNANIMOUS] if fires else [])


def test_one_dissenter_gives_the_bootstrap_something_to_resample(tmp_path):
    r, warned = share(tmp_path, [1] * 9 + [0], "claimed_range = [0.5, 1.0]")
    assert r["verdict"] == AGREES and r["ci_width"] > 0 and warned == []


def test_several_rows_per_unit_count_as_one_trial_each(tmp_path):
    """Thirty rows in five units are five trials. `binomial_count` wants one row for each unit, and the
    warning says so."""
    r, (w,) = share(tmp_path, [1] * 5, "claimed_range = [0.8, 1.0]", rows_each=6)
    assert (r["n_rows"], r["n_units"]) == (30, 5) and w["n_units"] == 5 and "one row per unit" in w["why"]
    assert w["exact_ci"][0] == pytest.approx(0.025 ** (1 / 5), abs=1e-6)


# ------------------------------------------------------------------------------------- recall and precision


def retrieval(
    tmp_path: Path, cases: list[tuple[int, int]], extra: str, method: str, x: str = "pred", y: str = "true"
) -> tuple[dict, list[dict]]:
    """A claim on a table of (prediction, truth), one row per compound."""
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "d.csv").write_text("unit,pred,true\n" + "".join(f"u{i},{p},{a}\n" for i, (p, a) in enumerate(cases)))
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "s"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "pred"\nunit = "1"\n\n[[variables]]\ndataset = "d"\nname = "true"\nunit = "1"\n\n'
        f'[[relationships]]\nid = "S1"\nx = "d.{x}"\ny = "d.{y}"\nkind = "value"\nmethod = "{method}"\nresampling_unit = "unit"\n{extra}\n'
    )
    d = check(tmp_path)
    return d["relationships"][0], d["warnings"]


CLAIMS = [
    "claimed_range = [0.9, 1.0]",
    "claimed = 0.8",
    "claimed = 1.0",
    "claimed_range = [0.0, 0.1]",
    "claimed = 0.1",
]


@pytest.mark.parametrize("claim", CLAIMS)
@pytest.mark.parametrize("found", [True, False], ids=["all", "none"])
@pytest.mark.parametrize("n", [5, 20, 40])
def test_recall_of_every_case_or_of_none_is_held_to_the_exact_count(tmp_path, n, found, claim):
    """`topn_recovery` counts the same thing exactly, with the two columns the other way round."""
    cases = [(int(found), 1)] * n + [(1, 0)] * 7 + [(0, 0)] * 100
    r, warned = retrieval(tmp_path / "r", cases, claim, "recall")
    exact, _ = retrieval(tmp_path / "t", cases, claim, "topn_recovery", x="true", y="pred")
    assert r["n_units_denominator"] == n and (r["ci_lo"], r["ci_hi"]) == ((1.0, 1.0) if found else (0.0, 0.0))
    assert ([w["code"] for w in warned] == [UNANIMOUS]) == (r["verdict"] != exact["verdict"]), (r["why"], exact["why"])
    assert all(
        w["n_units"] == n and w["exact_verdict"] == exact["verdict"] and "topn_recovery" in w["why"] for w in warned
    )


@pytest.mark.parametrize("claim", CLAIMS)
@pytest.mark.parametrize("right", [True, False], ids=["all", "none"])
@pytest.mark.parametrize("n", [5, 20, 40])
def test_precision_of_every_prediction_or_of_none_is_held_to_the_exact_count(tmp_path, n, right, claim):
    """`binomial_count` over the predicted rows alone is the exact counterpart, as the warning says."""
    r, warned = retrieval(tmp_path / "p", [(1, int(right))] * n + [(0, 1)] * 7 + [(0, 0)] * 100, claim, "precision")
    exact, _ = retrieval(tmp_path / "b", [(1, int(right))] * n, claim, "binomial_count", x="true")
    assert ([w["code"] for w in warned] == [UNANIMOUS]) == (r["verdict"] != exact["verdict"]), (r["why"], exact["why"])
    assert all(w["n_units"] == n and "binomial_count" in w["why"] and "with x true" in w["why"] for w in warned)


@pytest.mark.parametrize("method", ["recall", "precision"])
def test_a_ledger_without_the_count_has_nothing_to_judge_by(tmp_path, method):
    """An older result file does not say of how many units the share is taken."""
    r, (w,) = retrieval(tmp_path, [(1, 1)] * 6 + [(0, 0)] * 100, "claimed_range = [0.9, 1.0]", method)
    assert w["code"] == UNANIMOUS and w["n_units"] == 6
    assert scrutinise([{k: v for k, v in r.items() if k != "n_units_denominator"}]) == []
