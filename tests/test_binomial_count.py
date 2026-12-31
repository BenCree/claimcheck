"""Tests of `binomial_count`, for claims such as "at least three quarters of the ligands are right".

When 8 of 8 ligands are right, a bootstrap gives the interval [1, 1], as if the next one could not be wrong. The exact
interval of Clopper and Pearson, [0.631, 1], says how little 8 of 8 shows, and the tests compare it with short
formulas, with its definition and with published tables.
"""

from __future__ import annotations

import math
from pathlib import Path

from claimcheck.relate import AGREES, ESTIMATORS, REFUTED, UNVERIFIABLE, beta_ppf, check, clopper_pearson, sign_test_p

VARS = (
    '[[variables]]\ndataset = "d"\nname = "unit"\nunit = "1"\n\n[[variables]]\ndataset = "d"\nname = "v"\nunit = "1"\n'
)


def project(tmp_path: Path, values: list, rels: str, units: list | None = None) -> Path:
    """Write a project with one column of values and these claims about it."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    units = units or [f"u{i}" for i in range(len(values))]
    lines = ["unit,v"] + [f"{u},{v}" for u, v in zip(units, values, strict=True)]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "b"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + VARS
        + "\n"
        + rels
    )
    return tmp_path


def rel(rid: str, claimed=None, rng=None, unit: str | None = "unit", x: str = "d.v", p_null=None) -> str:
    """One claim about the column `v`, with either a claimed value or a claimed range."""
    s = f'[[relationships]]\nid = "{rid}"\nx = "{x}"\ny = "d.v"\nkind = "value"\nmethod = "binomial_count"\n'
    if unit:
        s += f'resampling_unit = "{unit}"\n'
    if claimed is not None:
        s += f"claimed = {claimed}\n"
    if rng is not None:
        s += f"claimed_range = [{rng[0]}, {rng[1]}]\n"
    if p_null is not None:
        s += f"p_null = {p_null}\n"
    return s + "\n"


def verdicts(tmp_path: Path, values: list, rels: str, units: list | None = None) -> dict:
    return {r["id"]: r for r in check(project(tmp_path, values, rels, units))["relationships"]}


def tail_ge(k: int, n: int, p: float) -> float:
    """The chance of `k` or more successes in `n` trials, when each succeeds with the chance `p`."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def tail_le(k: int, n: int, p: float) -> float:
    """The chance of `k` or fewer successes."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


# ── the interval itself ──────────────────────────────────────────────────────


def test_closed_forms_at_the_edges():
    """When all units pass, all but one, only one, or none, one of the bounds has a short formula. The 0.025 in it is
    what a 95% interval leaves out on each side."""
    for n in (1, 3, 6, 8, 10, 24):
        cp_hi = clopper_pearson(n, n)
        assert cp_hi is not None
        lo, hi = cp_hi
        assert abs(lo - 0.025 ** (1 / n)) < 1e-12 and hi == 1.0
        cp_lo = clopper_pearson(0, n)
        assert cp_lo is not None
        lo, hi = cp_lo
        assert lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / n))) < 1e-12
    for n in (3, 6, 8, 10):
        c1 = clopper_pearson(1, n)
        cn1 = clopper_pearson(n - 1, n)
        assert c1 is not None and cn1 is not None
        assert abs(c1[0] - (1 - 0.975 ** (1 / n))) < 1e-12
        assert abs(cn1[1] - 0.975 ** (1 / n)) < 1e-12
    cp8 = clopper_pearson(8, 8)
    assert cp8 is not None
    lo, hi = cp8
    assert round(lo, 4) == 0.6306 and hi == 1.0


def test_interior_bounds_solve_the_binomial_tails():
    """This is how the interval is defined. At its lower bound `k` or more successes have a chance of 2.5%, and at its
    upper bound `k` or fewer have."""
    for k, n in ((5, 10), (7, 8), (6, 8), (1, 8), (9, 10), (5, 6), (3, 24)):
        cp = clopper_pearson(k, n)
        assert cp is not None
        lo, hi = cp
        assert abs(tail_ge(k, n, lo) - 0.025) < 1e-10
        assert abs(tail_le(k, n, hi) - 0.025) < 1e-10
        assert lo < k / n < hi
        assert abs(tail_ge(k, n, lo + 1e-4) - 0.025) > 1e-6  # a bound that is a little off does not pass


def test_published_values():
    """Four decimals, as in the standard tables and from `scipy.stats.binomtest(k, n).proportion_ci('exact')`."""
    expect = {
        (5, 10): (0.1871, 0.8129),
        (7, 8): (0.4735, 0.9968),
        (6, 8): (0.3491, 0.9681),
        (9, 10): (0.5550, 0.9975),
        (6, 6): (0.5407, 1.0),
        (5, 6): (0.3588, 0.9958),
        (0, 10): (0.0, 0.3085),
        (5, 8): (0.2449, 0.9148),
        (4, 6): (0.2228, 0.9567),
        (3, 6): (0.1181, 0.8819),
    }  # those for 6 and 8 units are also in the table of docs/binomial_count.md
    for (k, n), (elo, ehi) in expect.items():
        cp = clopper_pearson(k, n)
        assert cp is not None
        lo, hi = cp
        assert round(lo, 4) == elo and round(hi, 4) == ehi, (k, n, lo, hi)


def test_symmetry_and_monotonicity():
    """Failures count like successes the other way round, and more successes give a higher lower bound."""
    for n in (6, 8, 13):
        prev_lo = -1.0
        for k in range(n + 1):
            cp = clopper_pearson(k, n)
            cp2 = clopper_pearson(n - k, n)
            assert cp is not None and cp2 is not None
            lo, hi = cp
            lo2, hi2 = cp2
            assert abs(lo - (1 - hi2)) < 1e-12 and abs(hi - (1 - lo2)) < 1e-12
            assert lo > prev_lo
            prev_lo = lo


def test_out_of_range_inputs():
    assert clopper_pearson(0, 0) is None and clopper_pearson(3, 2) is None and clopper_pearson(-1, 4) is None
    assert beta_ppf(0.0, 2, 3) == 0.0 and beta_ppf(1.0, 2, 3) == 1.0


# ── the claim ─────────────────────────────────────────────────────────────────


def test_eight_of_eight(tmp_path):
    """The lower bound for 8 of 8 is 0.6306. A claimed 0.6305 is refuted and 0.6307 agrees, and the p value says the
    same on both sides. For a claimed range it is against 0.5 unless the claim names another share, and there 8 of 8
    gives 2/256."""
    v = verdicts(
        tmp_path,
        [1] * 8,
        rel("most", rng=[0.5, 1.0])
        + rel("q", rng=[0.75, 1.0])
        + rel("below", claimed=0.6305)
        + rel("at", claimed=0.6307),
    )
    for r in v.values():
        assert r["estimate"] == 1.0 and r["n_success"] == 8 and r["n_units"] == 8 and r["dropped"] == 0
        assert r["ci_lo"] == round(0.025**0.125, 6) and r["ci_hi"] == 1.0
        assert r["interval"] == "clopper_pearson"
        assert r["r_squared"] is None
    for rid in ("most", "q"):
        assert v[rid]["p_null"] == 0.5 and v[rid]["p_value"] == 2 / 256
    assert v["most"]["verdict"] == AGREES
    assert v["q"]["verdict"] == UNVERIFIABLE and "straddles" in v["q"]["why"]
    assert v["below"]["verdict"] == REFUTED and v["below"]["p_null"] == 0.6305 and v["below"]["p_value"] < 0.05
    assert v["at"]["verdict"] == AGREES and v["at"]["p_null"] == 0.6307 and v["at"]["p_value"] > 0.05
    assert "8 of 8 unit(s) pass" in v["most"]["why"] and "Clopper-Pearson" in v["most"]["why"]


def test_fair_vs_loaded_die_tests_against_claimed_null_and_explicit_p_null(tmp_path):
    """A die that shows 100 sixes in 600 rolls is fair, and one that shows 170 is loaded. A claimed 1/6 has to be
    tested against 1/6, because against 0.5 the fair die would look loaded too. For a claimed range, `p_null` says what
    to test against."""
    import pytest

    fair = verdicts(
        tmp_path / "fair",
        [1] * 100 + [0] * 500,
        rel("point", claimed=1 / 6)
        + rel("rng_explicit", rng=[0.12, 0.22], p_null=1 / 6)
        + rel("rng_default", rng=[0.12, 0.22]),
    )
    assert fair["point"]["verdict"] == AGREES
    assert fair["point"]["p_null"] == pytest.approx(1 / 6)
    assert fair["point"]["p_value"] > 0.8
    assert "against 0.1667" in fair["point"]["why"] and "against 0.1667" in fair["point"]["p_method"]

    assert fair["rng_explicit"]["verdict"] == AGREES
    assert fair["rng_explicit"]["p_null"] == pytest.approx(1 / 6)
    assert fair["rng_explicit"]["p_value"] > 0.8

    assert fair["rng_default"]["p_null"] == 0.5 and fair["rng_default"]["p_value"] < 1e-10

    loaded = verdicts(tmp_path / "loaded", [1] * 170 + [0] * 430, rel("point", claimed=1 / 6))["point"]
    assert loaded["verdict"] == REFUTED
    assert loaded["p_null"] == pytest.approx(1 / 6)
    assert loaded["p_value"] < 1e-10


def test_invalid_p_null_and_malformed_relationship_fields_fail_soft_as_spec_errors(tmp_path):
    """A `p_null` that is no share between 0 and 1 or stands beside another method, a claim without its column, a
    claimed value that is no number: each is `unverifiable` and marked as an error in the claim. None of them stops
    the program."""
    rels = (
        rel("p0", claimed=0.5, p_null=0.0)
        + rel("p1", claimed=0.5, p_null=1.0)
        + rel("pneg", claimed=0.5, p_null=-0.1)
        + rel("pbool", claimed=0.5, p_null="true")
        + rel("pstr", claimed=0.5, p_null='"0.5"')
        + '[[relationships]]\nid = "other_method"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "fraction"\nclaimed = 0.5\np_null = 0.2\n\n'
        + '[[relationships]]\nid = "missing_x"\ny = "d.v"\nkind = "value"\nmethod = "mean"\nclaimed = 0.5\n\n'
        + '[[relationships]]\nid = "str_claimed"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "mean"\nclaimed = "0.5"\n\n'
        + '[[relationships]]\nid = "list_claimed"\nx = "d.v"\ny = "d.v"\nkind = "correlation"\nmethod = "pearson"\nclaimed = [0.4, 0.6]\n\n'
    )
    v = verdicts(tmp_path, [1, 0, 1, 0, 1, 0], rels)
    for rid in ("p0", "p1", "pneg", "pbool", "pstr", "other_method"):
        assert (
            v[rid]["verdict"] == UNVERIFIABLE
            and v[rid].get("spec_error") is True
            and v[rid].get("spec_error_key") == "p_null"
        ), rid
    assert (
        v["missing_x"]["verdict"] == UNVERIFIABLE
        and v["missing_x"].get("spec_error") is True
        and v["missing_x"].get("spec_error_key") == "x"
    )
    assert (
        v["str_claimed"]["verdict"] == UNVERIFIABLE
        and v["str_claimed"].get("spec_error") is True
        and v["str_claimed"].get("spec_error_key") == "claimed"
    )
    assert (
        v["list_claimed"]["verdict"] == UNVERIFIABLE
        and v["list_claimed"].get("spec_error") is True
        and v["list_claimed"].get("spec_error_key") == "claimed"
    )


def test_six_of_eight_and_seven_of_eight(tmp_path):
    """Neither 6 nor 7 of 8 shows a majority, because both intervals still contain 0.5."""
    v = verdicts(tmp_path, [1] * 6 + [0] * 2, rel("most", rng=[0.5, 1.0]))
    assert v["most"]["verdict"] == UNVERIFIABLE and v["most"]["n_success"] == 6
    assert v["most"]["p_value"] == sign_test_p(6, 8)
    v = verdicts(tmp_path, [1] * 7 + [0], rel("most", rng=[0.5, 1.0]) + rel("weak", rng=[0.45, 1.0]))
    assert v["most"]["verdict"] == UNVERIFIABLE and v["weak"]["verdict"] == AGREES


def test_refuted_when_the_interval_lies_below(tmp_path):
    v = verdicts(tmp_path, [0] * 10, rel("most", rng=[0.5, 1.0]) + rel("none", claimed=0.0))
    assert v["most"]["verdict"] == REFUTED
    assert v["none"]["verdict"] == AGREES and v["none"]["ci_lo"] == 0.0 and v["none"]["p_null"] == 0.5


def test_booleans_and_missing_values(tmp_path):
    v = verdicts(tmp_path, ["true", "False", "yes", "no", "", "nan", 1, 0], rel("c", claimed=0.5))["c"]
    assert v["n_success"] == 3 and v["n_units"] == 6 and v["dropped"] == 2 and v["estimate"] == 0.5


def test_a_number_that_is_not_an_indicator_is_refused(tmp_path):
    v = verdicts(tmp_path, [1, 0, 0.7, 1], rel("c", claimed=0.5))["c"]
    assert v["verdict"] == UNVERIFIABLE and "neither 0 nor 1" in v["why"]
    v = verdicts(tmp_path, [1, 0, "maybe", 1], rel("c", claimed=0.5))["c"]
    assert v["verdict"] == UNVERIFIABLE and "not an indicator" in v["why"]


def test_several_rows_per_unit_are_refused(tmp_path):
    """Three runs of one ligand are not three independent trials, so the claim is refused and the message names the
    ligands. When no column names the units, each row counts as a trial."""
    units = ["a", "a", "a", "b", "b", "b", "c", "c", "c"]
    v = verdicts(tmp_path, [1, 1, 0, 1, 1, 1, 0, 1, 1], rel("c", rng=[0.5, 1.0]), units)["c"]
    assert v["verdict"] == UNVERIFIABLE and "more than one row" in v["why"] and "a, b, c" in v["why"]
    v = verdicts(tmp_path, [1, 1, 0, 1, 1, 1, 0, 1, 1], rel("c", rng=[0.5, 1.0], unit=None))["c"]
    assert v["n_units"] == 9 and v["verdict"] == UNVERIFIABLE


def test_degenerate_cases_are_unverifiable(tmp_path):
    """A column without values, units without a name, and two different columns where one is meant. The message says
    what is wrong."""
    v = verdicts(tmp_path, ["", "", "nan"], rel("empty", rng=[0.0, 1.0]))["empty"]
    assert v["verdict"] == UNVERIFIABLE and "no unit has a usable value" in v["why"]
    v = verdicts(tmp_path, [1, 0, 1], rel("blank_units", rng=[0.0, 1.0]), units=["", "", ""])["blank_units"]
    assert v["verdict"] == UNVERIFIABLE and "EMPTY" in v["why"]
    v = verdicts(tmp_path, [1, 0, 1], rel("two", rng=[0.0, 1.0], x="d.unit"))["two"]
    assert v["verdict"] == UNVERIFIABLE and "one-column" in v["why"]


def test_one_unit_still_has_an_interval(tmp_path):
    """The bootstrap needs three units. The exact interval exists for a single one, but [0.025, 1] says almost
    nothing."""
    v = verdicts(tmp_path, [1], rel("one", rng=[0.5, 1.0]))["one"]
    assert v["verdict"] == UNVERIFIABLE and v["ci_lo"] == 0.025 and v["ci_hi"] == 1.0


def test_registered_as_a_value_method_and_the_fraction_is_unchanged(tmp_path):
    """`fraction` still takes the bootstrap, so 8 of 8 gives it the interval [1, 1]."""
    assert ESTIMATORS["binomial_count"][1] == "value"
    v = verdicts(
        tmp_path,
        [1] * 8,
        '[[relationships]]\nid = "f"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "fraction"\n'
        'resampling_unit = "unit"\nclaimed_range = [0.75, 1.0]\n',
    )["f"]
    assert v["ci_lo"] == 1.0 and v["ci_hi"] == 1.0 and v["verdict"] == AGREES and v["p_value"] is None


def test_large_n_sign_test_p_matches_the_exact_integer_path():
    """The exact sum over whole numbers takes too long for many units, so above a limit the p value is summed in
    logarithms. The two have to agree where both can be computed, here for 1,500 units."""
    import math as _m

    import pytest

    from claimcheck.relate import SIGN_TEST_EXACT_MAX_N, _sign_test_p_large

    n = 1500
    assert n <= SIGN_TEST_EXACT_MAX_N
    for k in (0, 10, 700, 750, 800, 1490, 1500):
        lower = sum(_m.comb(n, i) for i in range(k + 1))
        upper = sum(_m.comb(n, i) for i in range(k, n + 1))
        exact = min(1.0, 2 * min(lower, upper) / 2**n)
        assert _sign_test_p_large(k, n) == pytest.approx(exact, rel=1e-6, abs=1e-300)
    # A small `n` takes the exact sum.
    assert sign_test_p(10, 20) == pytest.approx(1.0) and sign_test_p(9, 10) == pytest.approx(22 / 1024)
    # A million units, all alike and then half and half.
    assert _sign_test_p_large(1_000_000, 1_000_000) == 0.0 or _sign_test_p_large(1_000_000, 1_000_000) < 1e-300
    assert _sign_test_p_large(500_000, 1_000_000) == 1.0


def test_kind_must_be_value(tmp_path):
    v = verdicts(
        tmp_path,
        [1, 0, 1],
        '[[relationships]]\nid = "k"\nx = "d.v"\ny = "d.v"\nkind = "correlation"\nmethod = "binomial_count"\n'
        "claimed = 0.5\n",
    )["k"]
    assert v["verdict"] == UNVERIFIABLE and "computes a value" in v["why"]
