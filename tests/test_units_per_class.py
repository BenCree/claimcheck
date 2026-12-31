"""How many independent units stand behind each class of a comparison, or behind the denominator of a share.

A class with one unit looks the same in every resample that has it, so the interval would show the
spread of the other class only. Each class needs five units before there is an interval. The p does
not need them.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from claimcheck import relate
from claimcheck.relate import AGREES, MIN_UNITS_PER_CLASS, REFUTED, UNVERIFIABLE


def every(tmp_path: Path, rows: list[tuple], bodies: list[str], unit: bool = True) -> list[dict]:
    """The verdicts on several claims over one table of (unit, x, y, b) rows."""
    (tmp_path / "d.csv").write_text("u,x,y,b\n" + "".join(",".join(str(v) for v in r) + "\n" for r in rows))
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n\n' for c in "xyb")
        + "\n".join(
            f'[[relationships]]\nid = "C{i}"\nx = "d.x"\ny = "d.y"\n'
            + ('resampling_unit = "u"\n' if unit else "")
            + body
            for i, body in enumerate(bodies, 1)
        )
    )
    return relate.check(tmp_path)["relationships"]


def one(tmp_path: Path, rows: list[tuple], body: str, unit: bool = True) -> dict:
    """The verdict on one claim over such a table."""
    (r,) = every(tmp_path, rows, [body], unit)
    return r


def replicas(n1: int, n0: int, seed: int, rows_each: int = 60) -> list[tuple]:
    """`n1` replicas in group 1 and `n0` in group 0, each with many rows and an offset of its own. The two
    groups do not differ."""
    rng = random.Random(seed)
    out = []
    for g, n in ((1, n1), (0, n0)):
        for k in range(n):
            centre = rng.gauss(0, 1)
            out += [(f"g{g}_{k}", g, round(centre + rng.gauss(0, 0.1), 6), 0) for _ in range(rows_each)]
    return out


def screen(n_act: int, n_dec: int, seed: int) -> list[tuple]:
    """One row per compound: a label, an uninformative score and a second uninformative score."""
    rng = random.Random(seed)
    return [
        (f"c{i}", int(i < n_act), round(rng.gauss(0, 1), 6), round(rng.gauss(0, 1), 6)) for i in range(n_act + n_dec)
    ]


MD = 'kind = "value"\nmethod = "mean_diff"\nclaimed = 0.0\n'
AUC = 'kind = "correlation"\nmethod = "roc_auc"\nclaimed = 0.5\nmax_ci_width = 1.0\n'


def test_one_replica_in_a_group_is_not_an_interval(tmp_path):
    """The claim is true, and an interval on the other class alone would refute it."""
    r = one(tmp_path, replicas(1, 12, seed=1), MD)
    assert r["verdict"] == UNVERIFIABLE, r["why"]
    assert (r["n_units_group_1"], r["n_units_group_0"]) == (1, 12) and (r["n_group_1"], r["n_group_0"]) == (60, 720)
    assert "1 u(s) with x = 1 and 12 with x = 0" in r["why"] and f"at least {MIN_UNITS_PER_CLASS}" in r["why"]
    assert r["estimate"] is not None and r.get("ci_lo") is None  # the number is reported, an interval on it is not


def test_the_minimum_is_five_and_five_is_enough(tmp_path):
    for n1, n0, enough in ((4, 12, False), (5, 12, True), (12, 4, False), (12, 5, True)):
        r = one(
            tmp_path, replicas(n1, n0, seed=5, rows_each=3), 'kind = "value"\nmethod = "mean_diff"\nclaimed = 50.0\n'
        )
        assert (r["n_units_group_1"], r["n_units_group_0"]) == (n1, n0)
        assert (r["verdict"] == REFUTED) is enough and (r.get("ci_lo") is not None) is enough, (n1, n0, r["why"])


@pytest.mark.parametrize(
    "body",
    [
        'kind = "correlation"\nmethod = "roc_auc"\nclaimed_range = [0.0, 1.0]\n',
        'kind = "correlation"\nmethod = "bedroc"\nalpha = 20.0\nclaimed_range = [0.0, 1.0]\n',
        'kind = "correlation"\nmethod = "roc_auc_difference"\nbaseline = "d.b"\nclaimed_range = [-1.0, 1.0]\n',
        'kind = "correlation"\nmethod = "bedroc_difference"\nalpha = 20.0\nbaseline = "d.b"\nclaimed_range = [-1.0, 1.0]\n',
    ],
)
def test_the_methods_built_on_two_classes_share_the_minimum(tmp_path, body):
    """The claimed range holds everything the method can give, so only the number of units can stop it."""
    few = one(tmp_path, screen(4, 39, seed=2), body)
    assert few["verdict"] == UNVERIFIABLE and "with x = 1" in few["why"], few["why"]
    enough = one(tmp_path, screen(5, 39, seed=2), body)
    assert enough["verdict"] == AGREES and (enough["n_units_group_1"], enough["n_units_group_0"]) == (5, 39), enough[
        "why"
    ]


def enriched(n_act: int, n_dec: int, seed: int) -> list[tuple]:
    """A screen whose first score puts the actives far above the decoys and whose second reads nothing."""
    rng = random.Random(seed)
    return [
        (f"c{i}", int(i < n_act), round(rng.gauss(5.0 * (i < n_act), 1), 6), round(rng.gauss(0, 1), 6))
        for i in range(n_act + n_dec)
    ]


SCREENS = {
    "roc_auc": "claimed_range = [0.0, 1.0]\n",
    "bedroc": "alpha = 20.0\nclaimed_range = [0.0, 1.0]\n",
    "roc_auc_difference": 'baseline = "d.b"\nclaimed_range = [-1.0, 1.0]\n',
    "bedroc_difference": 'alpha = 20.0\nbaseline = "d.b"\nclaimed_range = [-1.0, 1.0]\n',
}
OF_THE_INTERVAL = {"ci_lo", "ci_hi", "ci_level", "ci_width", "interval_source"}


@pytest.mark.parametrize("method", SCREENS)
def test_a_class_too_small_for_an_interval_loses_the_interval_and_nothing_else(tmp_path, monkeypatch, method):
    """Three actives of 40, and each of them scores far above the decoys. The result is compared with one
    that is made without the minimum. Only the interval and the verdict may differ, so the p stays."""
    body = f'kind = "correlation"\nmethod = "{method}"\n{SCREENS[method]}'
    r = one(tmp_path, enriched(3, 37, seed=2), body)
    # Now with a minimum of one unit, which is none.
    monkeypatch.setattr(relate, "MIN_UNITS_PER_CLASS", 1)
    free = one(tmp_path, enriched(3, 37, seed=2), body)
    judged = {"verdict", "status", "why"}
    assert (
        r["verdict"] == UNVERIFIABLE
        and free["verdict"] == AGREES
        and OF_THE_INTERVAL - {"interval_source"} <= set(free)
    )
    assert not OF_THE_INTERVAL & set(r) and {k: v for k, v in r.items() if k not in judged} == {
        k: v for k, v in free.items() if k not in judged | OF_THE_INTERVAL
    }
    assert r["p_value"] is not None and r["null_value"] == (
        0.5 if method == "roc_auc" else pytest.approx(r["random_expectation"], abs=1e-6) if method == "bedroc" else 0.0
    )
    assert f"p = {r['p_value']:.3g}" in r["why"] and "no such minimum" in r["why"], r["why"]


@pytest.mark.parametrize("by, adjusted", [("holm", "p_holm"), ("maxT", "p_maxT")])
def test_a_family_verdict_needs_a_p_and_not_an_interval(tmp_path, by, adjusted):
    """Three actives of 40 are too few for an interval, but there is a p, so the claims still count in
    their family and get a verdict there."""
    fam = f'family = "f"\nclaimed_family_alpha = 0.05\nfamily_method = "{by}"\n'
    auc, bed, bad = every(
        tmp_path,
        enriched(3, 37, seed=2),
        [
            'kind = "correlation"\nmethod = "roc_auc"\nclaimed = 0.9\n' + fam,
            'kind = "correlation"\nmethod = "bedroc"\nalpha = 20.0\nclaimed = 0.9\n' + fam,
            'kind = "correlation"\nmethod = "roc_auc"\nclaimed = 0.2\n' + fam,
        ],
    )
    for r in (auc, bed, bad):
        assert r["verdict"] == UNVERIFIABLE and r["family_n_tested"] == 3 and r[adjusted] <= 0.05, (
            r["why"],
            r["family_why"],
        )
    assert (auc["family_verdict"], bed["family_verdict"], bad["family_verdict"]) == (AGREES, AGREES, REFUTED), auc[
        "family_why"
    ]


def test_a_unit_with_rows_in_both_classes_counts_in_both(tmp_path):
    """Five sessions that each ran both arms: five units, and five in each class, not two and a half."""
    rng = random.Random(8)
    rows = [(f"s{s}", g, round(rng.gauss(3.0 * g, 1), 6), 0) for s in range(5) for g in (0, 1) for _ in range(4)]
    r = one(tmp_path, rows, MD)
    assert (r["n_units_group_1"], r["n_units_group_0"], r["n_units"]) == (5, 5, 5)
    assert r["verdict"] == REFUTED, r["why"]  # a true difference of 3 is still found


def test_without_a_declared_unit_the_rows_are_the_units(tmp_path):
    r = one(tmp_path, screen(4, 30, seed=2), AUC, unit=False)
    assert r["verdict"] == UNVERIFIABLE and (r["n_units_group_1"], r["n_units_group_0"], r["n_units"]) == (
        4,
        30,
        34,
    ), r["why"]


def sparse(n: int, x_at: set[int], y_at: set[int]) -> list[tuple]:
    return [(f"u{i}", int(i in x_at), int(i in y_at), 0) for i in range(n)]


R = 'kind = "correlation"\nmethod = "pearson"\nclaimed = 0.0\n'


def test_a_statistic_undefined_in_most_resamples_says_so(tmp_path):
    """One of thirty units has the only x that is not zero, and another one the only such y. A resample
    has a correlation only if it draws both, about 4 times in 10. The reason has to say that, and not
    "fewer than 3 independent units"."""
    r = one(tmp_path, sparse(30, {0}, {1}), R)
    assert r["verdict"] == UNVERIFIABLE and "fewer than 3" not in r["why"], r["why"]
    assert "pearson is undefined in more than half of the 2000 resamples of 30 u(s)" in r["why"]
    assert r["n_units"] == 30 and r.get("ci_lo") is None


def test_a_statistic_undefined_in_fewer_than_half_keeps_its_interval(tmp_path):
    """Here one unit has both values that are not zero. A resample has no correlation if it misses that
    unit, about 36% of the time, and that is still few enough for an interval."""
    r = one(tmp_path, sparse(30, {0}, {0}), 'kind = "correlation"\nmethod = "pearson"\nclaimed = 1.0\n')
    assert r["verdict"] == AGREES and r["ci_lo"] == 1.0, r["why"]


def test_two_units_are_still_reported_as_too_few_units(tmp_path):
    rng = random.Random(9)
    rows = [(f"u{i % 2}", round(rng.gauss(0, 1), 4), round(rng.gauss(0, 1), 4), 0) for i in range(20)]
    r = one(tmp_path, rows, R)
    assert r["verdict"] == UNVERIFIABLE and "fewer than 3 independent units to resample over u" in r["why"], r["why"]
    assert r["n_units"] == 2


# --------------------------------------------------------------------- the denominator of recall, precision and F1


def retrieval(method: str, k: int, found: int | None = None, total: int = 200) -> list[tuple]:
    """`total` compounds as (prediction, truth). `k` of them are in the denominator of `method`, and
    `found` of these are true positives."""
    found = k if found is None else found
    # A row that is in the denominator and is no true positive.
    miss = {"recall": (0, 1), "precision": (1, 0), "f1": (0, 1)}[method]
    # A row that is not in the denominator. For recall and precision it is positive in the other column.
    other = {"recall": (1, 0), "precision": (0, 1), "f1": (0, 0)}[method]
    cases = [(1, 1)] * found + [miss] * (k - found) + [other] * 20
    return [(f"c{i}", *(cases[i] if i < len(cases) else (0, 0)), 0) for i in range(total)]


SHARES = ["recall", "precision", "f1"]


def share(method: str, claim: str = "claimed_range = [0.5, 1.0]") -> str:
    return f'kind = "value"\nmethod = "{method}"\n{claim}\n'


@pytest.mark.parametrize("claim", ["claimed_range = [0.9, 1.0]", "claimed = 0.8"])
@pytest.mark.parametrize("k", [1, 3, 4])
@pytest.mark.parametrize("method", SHARES)
def test_a_share_of_a_few_cases_has_no_interval_however_many_rows_there_are(tmp_path, method, k, claim):
    """200 compounds with 3 hits, all found, are 3 units for recall and not 200."""
    r = one(tmp_path, retrieval(method, k), share(method, claim))
    assert r["verdict"] == UNVERIFIABLE and "ci_lo" not in r and r["estimate"] == 1.0
    assert (r["n_units"], r["n_units_denominator"]) == (200, k)
    assert f"{k} of the 200 u(s)" in r["why"] and f"at least {MIN_UNITS_PER_CLASS}" in r["why"]


@pytest.mark.parametrize("method", SHARES)
def test_the_minimum_is_met_by_five_and_the_verdict_line_says_how_many_there_were(tmp_path, method):
    r = one(tmp_path, retrieval(method, MIN_UNITS_PER_CLASS), share(method))
    assert (
        r["verdict"] == AGREES
        and (r["n_units"], r["n_units_denominator"]) == (200, 5)
        and "5 of the 200 u(s)" in r["why"]
    )


@pytest.mark.parametrize("method", SHARES)
def test_a_unit_with_many_cases_is_one_unit_of_the_denominator(tmp_path, method):
    """Forty rows in the denominator from two units are two units."""
    rows = [(f"g{i % 2}" if i < 40 else f"c{i}", x, y, b) for i, (_, x, y, b) in enumerate(retrieval(method, 40, 30))]
    r = one(tmp_path, rows, share(method))
    assert r["n_units_denominator"] == 2 and r["verdict"] == UNVERIFIABLE and "ci_lo" not in r


@pytest.mark.parametrize("method, counted", [("recall", 6), ("precision", 7), ("f1", 9)])
def test_each_share_counts_its_own_rows_and_a_value_of_one_half_is_true(tmp_path, method, counted):
    """Four hits are found, two are missed and three predictions are false alarms. So recall is a share
    of 6 rows, precision one of 7, and F1 counts all 9. A value counts as true from 0.5 on."""
    cases = [(0.5, 0.5)] * 4 + [(0.49, 0.5)] * 2 + [(0.5, 0.49)] * 3 + [(0.49, 0.49)] * 11
    r = one(
        tmp_path, [(f"c{i}", x, y, 0) for i, (x, y) in enumerate(cases)], share(method, "claimed_range = [0.0, 1.0]")
    )
    assert (
        r["n_units_denominator"] == counted
        and (r["tp"], r["fn"], r["fp"], r["tn"]) == (4, 2, 3, 11)
        and r["verdict"] == AGREES
    )


def test_a_label_of_one_half_is_in_the_class_of_ones(tmp_path):
    """The count of units and the AUC itself have to put the same rows in the same class."""
    rows = [(u, 0.5 if x else 0.49, y, b) for u, x, y, b in screen(6, 30, 1)]
    r, whole = one(tmp_path, rows, AUC), one(tmp_path, screen(6, 30, 1), AUC)
    assert (r["n_units_group_1"], r["n_units_group_0"]) == (6, 30) and [
        r[k] for k in ("estimate", "ci_lo", "ci_hi")
    ] == [whole[k] for k in ("estimate", "ci_lo", "ci_hi")]
