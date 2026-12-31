"""Results are stored with enough digits, whatever the unit of a column is.

The same data in nmol/L and in mol/L give the same verdict, and numbers that differ by the factor and
by nothing else. At the other end, a total energy near -1.2 million keeps the decimals that tell the
two ends of its interval apart.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from claimcheck import croissant, relate
from claimcheck.relate import AGREES, REFUTED, check
from claimcheck.scrutiny import FIXED_BY_CONSTRUCTION, scrutinise

UNIT = 1e-9  # nmol/L in mol/L


def table(scale: float, seed: int = 3) -> str:
    """Two classes of eight ligands with three runs each, and two predictions. A `scale` of 1 is nmol/L."""
    rng = random.Random(seed)
    rows = ["lig,cls,v,p1,p2"]
    for k in range(8 * 2):
        centre = rng.uniform(20, 60)
        for _ in range(3):
            v = centre + rng.gauss(0, 2.5)
            rows.append(
                f"L{k},{k % 2},{v * scale!r},{(v + rng.gauss(0, 3)) * scale!r},{(v + rng.gauss(4, 6)) * scale!r}"
            )
    return "\n".join(rows) + "\n"


def run(tmp_path: Path, scale: float, body: str, name: str) -> dict:
    """The result of one claim on that table, with the names of its warnings."""
    root = tmp_path / name
    root.mkdir()
    (root / "d.csv").write_text(table(scale))
    (root / "context.toml").write_text(
        '[project]\nname = "p"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "mol/L"\n\n' for c in ("cls", "v", "p1", "p2"))
        + f'[[relationships]]\nid = "C1"\n{body}\n'
    )
    d = check(root)
    return d["relationships"][0] | {"_warnings": [w["code"] for w in d["warnings"]]}


def value(method: str, extra: str, x: str = "v") -> str:
    return f'x = "d.{x}"\ny = "d.v"\nkind = "value"\nmethod = "{method}"\n{extra}'


#: For each method the claim, with {c} where the claimed value goes, that value in nmol/L, and more fields that
#: have the unit of the column.
CASES = {
    "mean": (value("mean", 'resampling_unit = "lig"\nclaimed = {c}'), 40.0, ()),
    "median": (value("median", 'resampling_unit = "lig"\nclaimed = {c}'), 40.0, ()),
    "sd": (value("sd", 'resampling_unit = "lig"\nclaimed = {c}'), 11.0, ()),
    "mean_diff": (value("mean_diff", 'resampling_unit = "lig"\nclaimed = {c}', x="cls"), 0.0, ()),
    "pooled_sd": (
        value("pooled_sd", 'group = "lig"\nclaimed = {c}'),
        3.0,
        (
            "ci_chi2_lo",
            "ci_chi2_hi",
            "ci_bootstrap_lo",
            "ci_bootstrap_hi",
            "ci_satterthwaite_lo",
            "ci_satterthwaite_hi",
        ),
    ),
    "pooled_se": (value("pooled_se", 'group = "lig"\nclaimed = {c}'), 1.75, ("ci_chi2_lo", "ci_chi2_hi", "pooled_sd")),
    "mae_difference": (
        'x = "d.v"\ny = "d.p1"\nbaseline = "d.p2"\nkind = "correlation"\nmethod = "mae_difference"\nresampling_unit = "lig"\n'
        "claimed = {c}",
        -3.5,
        (),
    ),
}


@pytest.mark.parametrize("method", list(CASES))
def test_the_unit_of_the_column_changes_neither_the_verdict_nor_the_numbers(tmp_path, method):
    body, claimed, extra = CASES[method]
    nano = run(tmp_path, 1.0, body.format(c=claimed), "nano")
    molar = run(tmp_path, UNIT, body.format(c=repr(claimed * UNIT)), "molar")
    assert nano["verdict"] == AGREES, nano["why"]
    assert molar["verdict"] == AGREES, molar["why"]
    for k in ("estimate", "ci_lo", "ci_hi", "ci_width", *extra):
        assert math.isclose(molar[k], nano[k] * UNIT, rel_tol=1e-8), (k, molar[k], nano[k])
    assert (
        molar["ci_width"] > 0
        and molar["_warnings"] == nano["_warnings"]
        and "fixed_by_construction" not in molar["_warnings"]
    )
    assert "[0.000" not in molar["why"] and "[0," not in molar["why"], molar["why"]


def test_a_wrong_claim_is_refuted_in_either_unit(tmp_path):
    for name, scale in (("nano", 1.0), ("molar", UNIT)):
        assert (
            run(tmp_path, scale, value("pooled_sd", f'group = "lig"\nclaimed = {9.0 * scale!r}'), name)["verdict"]
            == REFUTED
        )


def test_the_groups_of_a_pooled_sd_keep_their_own_numbers(tmp_path):
    body = value("pooled_sd", 'group = "lig"\nclaimed_range = [0.0, inf]')
    nano, molar = run(tmp_path, 1.0, body, "nano"), run(tmp_path, UNIT, body, "molar")
    for k in ("group_sd", "group_mean"):
        assert all(math.isclose(molar[k][g], nano[k][g] * UNIT, rel_tol=1e-8) for g in nano[k]) and len(nano[k]) == 16


def test_a_free_energy_in_a_large_unit_keeps_its_parts(tmp_path):
    """`stratified_dF` stores many numbers in the unit of y, here once in GJ/mol and once in kcal/mol.
    They differ by the factor 4.184e-6, and the population of the second well has no unit at all."""

    def strat(scale: float, name: str) -> dict:
        rng = random.Random(5)
        root = tmp_path / name
        root.mkdir()
        (root / "f.csv").write_text(
            "rep,well\n" + "".join(f"r{k},{int(rng.random() < 0.3)}\n" for k in range(6) for _ in range(20))
        )
        (root / "e.csv").write_text(
            "inc,ddg,ref\n" + "".join(f"i{k},{(1 + rng.gauss(0, 0.3)) * scale!r},{2.5 * scale!r}\n" for k in range(6))
        )
        (root / "context.toml").write_text(
            '[project]\nname = "s"\n\n[[datasets]]\nid = "f"\norigin = "computed"\nfiles = ["f.csv"]\n\n'
            '[[datasets]]\nid = "e"\norigin = "computed"\nfiles = ["e.csv"]\n\n[[variables]]\ndataset = "f"\nname = "well"\nunit = "1"\n\n'
            '[[variables]]\ndataset = "e"\nname = "ddg"\nunit = "u"\n\n[[relationships]]\nid = "S"\nx = "f.well"\ny = "e.ddg"\nkind = "value"\n'
            f'method = "stratified_dF"\nkT = {0.593 * scale!r}\noffset = "ref"\nresampling_unit = "rep"\ny_resampling_unit = "inc"\n'
            "claimed_range = [0.0, inf]\n"
        )
        return check(root)["relationships"][0]

    small, big = strat(4.184e-6, "giga"), strat(1.0, "kcal")
    for k in ("estimate", "ci_lo", "ci_hi", "ci_width", "delta", "shift", "offset"):
        assert math.isclose(small[k], big[k] * 4.184e-6, rel_tol=1e-8), (k, small[k], big[k])
    for k in ("ci_population_only", "ci_delta_only", "ci_delta"):
        assert all(math.isclose(a, b * 4.184e-6, rel_tol=1e-8) for a, b in zip(small[k], big[k], strict=True)), k
    assert small["p_second_well"] == big["p_second_well"] == round(big["p_second_well"], 6)


def test_a_statistic_bounded_by_one_keeps_six_decimals(tmp_path):
    """Such a statistic has no unit, and nobody needs ten digits of a correlation."""
    for method, kind, x, y in (
        ("pearson", "correlation", "v", "p1"),
        ("spearman", "correlation", "v", "p1"),
        ("roc_auc", "correlation", "cls", "p1"),
        ("fraction", "value", "cls", "cls"),
    ):
        r = run(
            tmp_path,
            1.0,
            f'x = "d.{x}"\ny = "d.{y}"\nkind = "{kind}"\nmethod = "{method}"\nresampling_unit = "lig"\nclaimed = 0.5',
            method,
        )
        assert all(r[k] == round(r[k], 6) for k in ("estimate", "ci_lo", "ci_hi", "ci_width")), r


def test_scrutiny_compares_the_stored_numbers_as_they_are_at_any_size():
    """No tolerance fits every unit. One of 1e-12 is as large as a constant of 1 pmol/L written in mol/L,
    and 1e-12 of a time stamp in seconds is about 2 ms. So the numbers are compared as they are stored."""
    base = {
        "id": "C1",
        "x": "d.v",
        "y": "d.v",
        "method": "sd",
        "verdict": "agrees",
        "n_units": 12,
        "n_rows": 12,
        "dropped": 0,
        "claimed": None,
        "claimed_range": None,
        "resampling_unit": "lig",
    }

    def codes(**kw) -> list[str]:
        return [w["code"] for w in scrutinise([base | kw])]

    # An sd of 3e-13 is small, but it is not 0, and its interval has a width.
    assert codes(estimate=3e-13, ci_lo=2e-13, ci_hi=4e-13) == []
    assert codes(estimate=3e-13, ci_lo=2e-13, ci_hi=4e-13, dropped=4, n_rows=100) == []
    assert codes(estimate=0.0, ci_lo=0.0, ci_hi=0.0, dropped=4, n_rows=100) == ["cannot_fail"]
    # This mean of 3e-13 has an interval without a width.
    assert codes(method="mean", estimate=3e-13, ci_lo=3e-13, ci_hi=3e-13) == [FIXED_BY_CONSTRUCTION]
    assert (
        codes(
            method="mean", estimate=3e-13, ci_lo=2e-13, ci_hi=4e-13, claimed_range=[0.0, 1e-6], dropped=4, n_rows=100
        )
        == []
    )
    # A share close to 1 is not 1.
    share = {"method": "fraction", "ci_lo": 0.9, "ci_hi": 1.0, "dropped": 4, "n_rows": 100}
    assert codes(estimate=1.0, **share) == ["cannot_fail"] and codes(estimate=0.9999995, **share) == []
    # A time stamp in seconds: an interval of 1 ms is a width, and 1 ms from the end of a range is not the end.
    time = {"method": "mean", "estimate": 1767000014.5}
    assert codes(ci_lo=1767000014.4995, ci_hi=1767000014.5005, **time) == []
    assert codes(ci_lo=1767000014.5, ci_hi=1767000014.5, **time) == [FIXED_BY_CONSTRUCTION]
    near = time | {"ci_lo": 1767000012.0, "ci_hi": 1767000014.5, "dropped": 1}
    assert codes(claimed_range=[1767000000.0, 1767000014.501], **near) == []
    assert codes(claimed_range=[1767000000.0, 1767000014.5], **near) == ["cannot_fail"]


# ------------------------------------------------------------------------------------------------- large numbers


def column(tmp_path: Path, values: list[float], extra: str) -> Path:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "d.csv").write_text("run,v\n" + "".join(f"r{i},{v!r}\n" for i, v in enumerate(values)))
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "v"\nunit = "kcal/mol"\n\n'
        f'[[relationships]]\nid = "E1"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "mean"\nresampling_unit = "run"\n{extra}\n'
    )
    return tmp_path


@pytest.mark.parametrize(
    "centre, spread",
    [(-1234567.1234, 1e-4), (1767000014.5, 1e-3), (12345678915.5, 9.0), (98765.4321, 2e-5)],
    ids=["total-energy", "timestamp", "large-count", "five-figures"],
)
def test_a_large_number_keeps_six_decimals(tmp_path, centre, spread):
    """Ten digits of -1234567.1234 end after the third decimal, and there the estimate and both ends of
    its interval would be the same number."""
    rng = random.Random(11)
    values = [centre + rng.gauss(0, spread) for _ in range(30)]
    root = column(tmp_path, values, f"claimed = {centre!r}")
    d = check(root)
    (r,) = d["relationships"]
    lo, hi, _ = relate.bootstrap_ci([(v, v) for v in values], [f"r{i}" for i in range(30)], estimate=relate._mean)
    assert [r[k] for k in ("estimate", "ci_lo", "ci_hi")] == [
        round(v, 6) for v in (relate._mean(values, values), lo, hi)
    ]
    assert r["ci_lo"] < r["estimate"] < r["ci_hi"] and math.isclose(
        r["ci_hi"] - r["ci_lo"], r["ci_width"], rel_tol=0.05
    )
    assert FIXED_BY_CONSTRUCTION not in [w["code"] for w in d["warnings"]]
    (root / "claims.json").write_text(json.dumps(d))
    published = str(croissant.build(root, root / "claims.json", root))
    assert f"'ciLow': {r['ci_lo']!r}" in published and f"'ciHigh': {r['ci_hi']!r}" in published


def test_neither_rounding_is_ever_the_coarser_one():
    """Six decimals are too few for a small number, and ten digits for a large one. A stored number is
    as near to its value as the better of the two."""
    rng = random.Random(3)
    for power in range(-15, 13):
        v = rng.uniform(1, 10) * 10.0**power * rng.choice((-1, 1))
        off = abs(relate.stored(v, "mean") - v)
        assert off <= abs(round(v, 6) - v) and off <= abs(float(f"{v:.10g}") - v), (power, v, relate.stored(v, "mean"))
        assert relate.stored(v, "pearson") == round(v, 6)
    assert relate.stored(0.0, "mean") == 0.0 and relate.stored(math.inf, "mean") == math.inf


# ------------------------------------------------------------- the verdict comes from the numbers before rounding


def test_a_range_that_ends_exactly_at_a_bootstrap_bound_holds_the_interval(tmp_path):
    values = [random.Random(1).gauss(0, 1) + i / 7 for i in range(30)]
    lo, hi, _ = relate.bootstrap_ci([(v, v) for v in values], [f"r{i}" for i in range(30)], estimate=relate._mean)
    assert relate.stored(lo, "mean") < lo or relate.stored(hi, "mean") > hi, (
        "both are rounded inwards, so this test could not tell"
    )
    (r,) = check(column(tmp_path, values, f"claimed_range = [{lo!r}, {hi!r}]"))["relationships"]
    assert r["verdict"] == AGREES, r["why"]


@pytest.mark.parametrize("end", ["lo", "hi"])
def test_a_claim_exactly_at_a_chi_square_bound_agrees_and_the_next_number_out_does_not(tmp_path, end):
    """The stored ends of the interval are rounded, and they are not what decides."""
    root = tmp_path / "at"
    root.mkdir()
    (root / "d.csv").write_text(table(1.0))
    rows = relate.load_dataset(root, {"id": "d", "origin": "computed", "files": ["d.csv"]})["rows"]
    pairs, info = relate._pooled_groups(rows, "v", "lig", None)
    bounds = relate.pooled_chi2_interval(relate._pooled_sd([p[0] for p in pairs], [p[1] for p in pairs]), info["df"])
    bound, outside = (
        (bounds[0], math.nextafter(bounds[0], 0.0))
        if end == "lo"
        else (bounds[1], math.nextafter(bounds[1], math.inf))
    )
    # One claim on the end itself, and one on the next number outside that a computer can write.
    at = run(tmp_path, 1.0, value("pooled_sd", f'group = "lig"\nclaimed = {bound!r}'), f"{end}_at")
    out = run(tmp_path, 1.0, value("pooled_sd", f'group = "lig"\nclaimed = {outside!r}'), f"{end}_out")
    assert (at["verdict"], out["verdict"]) == (AGREES, REFUTED), (at["why"], out["why"])
    assert at[f"ci_chi2_{end}"] != bound  # the stored end is another number, so the test can tell the two apart


@pytest.mark.parametrize("method", ["binomial_count", "topn_recovery", "stratified_dF"])
def test_a_claim_exactly_at_a_bound_agrees_and_the_next_number_out_does_not(tmp_path, method):
    table = {
        "binomial_count": [(1, 1)] * 11 + [(0, 0)] * 29,  # 11 of 40 rows
        "topn_recovery": [(1, 1)] * 11 + [(1, 0)] * 29 + [(0, 1)] * 39 + [(0, 0)] * 121,  # 11 of 40 actives
        "stratified_dF": [(int(k % 3 == 0), k % 7 / 10) for k in range(40)],
    }[method]
    (tmp_path / "d.csv").write_text("a,b\n" + "".join(f"{a},{b}\n" for a, b in table))
    project = (
        '[project]\nname = "p"\n'
        + "".join(f'[[datasets]]\nid = "{d}"\norigin = "computed"\nfiles = ["d.csv"]\n' for d in "de")
        + "".join(f'[[variables]]\ndataset = "{d}"\nname = "{c}"\nunit = "1"\n' for d in "de" for c in "ab")
    )
    x, y, keys = {
        "binomial_count": ("d.b", "d.b", ""),
        "topn_recovery": ("d.a", "d.b", ""),
        "stratified_dF": ("d.a", "e.b", "kT = 1.0\n"),
    }[method]
    lo, hi = relate.clopper_pearson(11, 40)
    if method == "stratified_dF":
        rows = [{"a": str(a), "b": str(b)} for a, b in table]
        info = relate._stratified_inputs(rows, "a", None, rows, "b", None, None)
        lo, hi = relate.stratified_bootstrap(info["_xu"], info["_yu"], 1.0, info["offset"])["ci"]
    (tmp_path / "context.toml").write_text(
        project
        + "".join(
            f'[[relationships]]\nx = "{x}"\ny = "{y}"\nkind = "value"\nmethod = "{method}"\nclaimed = {c!r}\n{keys}'
            for c in (lo, hi, math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf))
        )
    )
    got = check(tmp_path)["relationships"]
    assert [r["verdict"] for r in got] == [AGREES, AGREES, REFUTED, REFUTED], got[0]["why"]
    # The stored ends are other numbers, so the test can tell them apart.
    assert got[0]["ci_lo"] != lo and got[0]["ci_hi"] != hi
