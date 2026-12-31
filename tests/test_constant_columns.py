"""Rounding errors in columns where every value is the same, and in correlations of exactly 1.

The mean of ten copies of 0.1 can come out as 0.09999999999999999. Their spread is then not quite 0, and a correlation
of such a column would be a number made of rounding errors.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from claimcheck import relate
from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE

#: 1.0 and 0.5 are exact in binary and the other three are not.
CONSTANTS = (1.0, 0.5, 0.1, 0.7, 298.15)


def noise(n: int, seed: int = 4) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(n)]


def one(tmp_path: Path, cols: dict[str, list], body: str) -> dict:
    """The verdict on one claim about a small table. Every row is a unit of its own."""
    n = len(next(iter(cols.values())))
    head = ",".join(["g", *cols])
    rows = "".join(",".join([f"u{i}", *(repr(v[i]) for v in cols.values())]) + "\n" for i in range(n))
    (tmp_path / "d.csv").write_text(head + "\n" + rows)
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n\n' for c in cols)
        + '[[relationships]]\nid = "C1"\nresampling_unit = "g"\n'
        + body
    )
    (r,) = relate.check(tmp_path)["relationships"]
    return r


@pytest.mark.parametrize("const", CONSTANTS)
def test_a_constant_column_has_no_correlation_whatever_its_value(tmp_path, const):
    r = one(
        tmp_path,
        {"a": [const] * 10, "b": noise(10)},
        'x = "d.a"\ny = "d.b"\nkind = "correlation"\nmethod = "pearson"\nclaimed = 0.0\n',
    )
    assert r["verdict"] == UNVERIFIABLE, r["why"]
    assert r.get("estimate") is None and "undefined" in r["why"]


def test_two_constant_columns_do_not_hold_a_claim_of_one(tmp_path):
    r = one(
        tmp_path,
        {"a": [0.1] * 10, "b": [0.3] * 10},
        'x = "d.a"\ny = "d.b"\nkind = "correlation"\nmethod = "pearson"\nclaimed = 1.0\n',
    )
    assert r["verdict"] == UNVERIFIABLE, r["why"]
    assert r.get("estimate") is None and "undefined" in r["why"]


@pytest.mark.parametrize("const", CONSTANTS)
def test_the_mean_and_sd_of_a_constant_column_are_the_constant_and_zero(tmp_path, const):
    mean = one(
        tmp_path, {"a": [const] * 10}, f'x = "d.a"\ny = "d.a"\nkind = "value"\nmethod = "mean"\nclaimed = {const}\n'
    )
    assert mean["verdict"] == AGREES, mean["why"]
    sd = one(tmp_path, {"a": [const] * 10}, 'x = "d.a"\ny = "d.a"\nkind = "value"\nmethod = "sd"\nclaimed = 0.0\n')
    assert sd["verdict"] == AGREES, sd["why"]
    # A claimed value that is 0.1% too large is refuted, so the check does not agree with everything.
    off = one(
        tmp_path,
        {"a": [const] * 10},
        f'x = "d.a"\ny = "d.a"\nkind = "value"\nmethod = "mean"\nclaimed = {const * 1.001}\n',
    )
    assert off["verdict"] == REFUTED, off["why"]


def test_two_groups_holding_one_shared_constant_differ_by_exactly_zero(tmp_path):
    """The means of twenty and of eight copies of 0.1 can come out 2.8e-17 apart."""
    r = one(
        tmp_path,
        {"g1": [1] * 20 + [0] * 8, "v": [0.1] * 28},
        'x = "d.g1"\ny = "d.v"\nkind = "value"\nmethod = "mean_diff"\nclaimed = 0.0\n',
    )
    assert r["verdict"] == AGREES, r["why"]


def test_replicates_that_repeat_exactly_reach_the_refusal_written_for_them(tmp_path):
    """The pooled standard deviation of repeats that are all the same is 0, and that is refused with a reason of its
    own. Rounding errors would make it about 1e-17, which looks like a measurement."""
    (tmp_path / "d.csv").write_text(
        "g,v\n" + "".join(f"u{i},{v!r}\n" for i, v in enumerate((0.1, 0.7, 298.15, 1.1, 0.3)) for _ in range(3))
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "v"\nunit = "1"\n\n'
        '[[relationships]]\nid = "C1"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "pooled_sd"\ngroup = "g"\nclaimed = 0.0\n'
    )
    (r,) = relate.check(tmp_path)["relationships"]
    assert r["verdict"] == UNVERIFIABLE and "every value is identical within every one of the 5 groups" in r["why"], r[
        "why"
    ]


def test_the_share_of_a_constant_total_is_undefined(tmp_path):
    """`var_share` divides by the variance of x, and that of a constant x is 0."""
    for const in CONSTANTS:
        r = one(
            tmp_path,
            {"a": [const] * 10, "b": noise(10)},
            'x = "d.a"\ny = "d.b"\nkind = "value"\nmethod = "var_share"\nclaimed_range = [0.0, inf]\n',
        )
        assert r["verdict"] == UNVERIFIABLE, (const, r["why"])
        assert r.get("estimate") is None


def test_an_exactly_linear_pair_lies_within_a_range_ending_at_one(tmp_path):
    """The points lie on a line, so r is 1 or -1, where the claimed range ends. Rounding can give 1.0000000000000002,
    and the interval would then reach out of the range."""
    rng = random.Random(11)
    a = [rng.gauss(0, 1) for _ in range(25)]
    for slope, rng_text, want in ((3.7, "[0.9999, 1.0]", 1.0), (-3.7, "[-1.0, -0.9999]", -1.0)):
        r = one(
            tmp_path,
            {"a": a, "b": [slope * v + 0.2 for v in a]},
            f'x = "d.a"\ny = "d.b"\nkind = "correlation"\nmethod = "pearson"\nclaimed_range = {rng_text}\n',
        )
        assert r["verdict"] == AGREES, r["why"]
        assert r["estimate"] == pytest.approx(want, abs=1e-6)


def test_the_clamp_never_moves_an_r_inside_the_range():
    """Cutting r off at 1 may only remove rounding errors. An r far from 1 has to be what the textbook formula
    gives."""
    rng = random.Random(12)
    xs = [rng.gauss(0, 1) for _ in range(40)]
    ys = [0.4 * x + rng.gauss(0, 1) for x in xs]
    mx, my = math.fsum(xs) / 40, math.fsum(ys) / 40
    want = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / math.sqrt(
        math.fsum((x - mx) ** 2 for x in xs) * math.fsum((y - my) ** 2 for y in ys)
    )
    got = relate.pearson(xs, ys)
    assert got == pytest.approx(want, abs=1e-14) and abs(want) < 0.9


def test_a_paired_difference_against_a_constant_score_is_undefined(tmp_path):
    """`pearson_difference` compares two scores. One that is the same everywhere has no correlation that could be
    subtracted."""
    rng = random.Random(13)
    truth = [rng.gauss(0, 1) for _ in range(12)]
    r = one(
        tmp_path,
        {"t": truth, "s": [t + rng.gauss(0, 0.3) for t in truth], "b": [298.15] * 12},
        'x = "d.t"\ny = "d.s"\nbaseline = "d.b"\nkind = "correlation"\nmethod = "pearson_difference"\nclaimed_range = [0.0, 2.0]\n',
    )
    assert r["verdict"] == UNVERIFIABLE, r["why"]
    assert r.get("estimate") is None
    assert relate._zscore([298.15] * 12) is None and relate._zscore([298.15] * 11 + [298.16]) is not None
    # The mean of these 43 copies is rounded to another number, so a spread taken from it would not be 0.
    assert math.fsum([-24.1] * 43) / 43 != -24.1
    assert relate._zscore([-24.1] * 43) is None
