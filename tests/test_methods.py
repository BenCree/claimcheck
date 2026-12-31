"""Each entry of `relate.METHODS` says what its statistic does, and here the statistic itself is asked.

An entry names the lowest and highest value there can be, the value for columns that have nothing to do
with each other, and how to read R squared. Without the first two, `relate` cannot even be imported. A
wrong answer, or none about R squared, is found here.
"""

import math
import random
import statistics

import pytest

from claimcheck.relate import METHODS, POOLED_METHODS, STRATIFIED_METHODS, TIE_TOL_METHODS

#: These do not read one x and one y from each row, but a pair of numbers for each group, or two tables.
#: They are tested in test_pooled_sd.py and test_stratified_dF.py.
OTHER_INPUT = {*POOLED_METHODS, *STRATIFIED_METHODS}


def _columns(m, rng, n=24):
    """An x and a y (and a baseline) that have nothing to do with each other."""
    xs = [float(i % 2) if m.units_in == "both classes" else rng.gauss(0, 1) for i in range(n)]
    ys = [rng.gauss(0, 1) for _ in xs]
    return xs, [(y, rng.gauss(0, 1)) for y in ys] if m.difference else ys


@pytest.mark.parametrize("name", [n for n in METHODS if n not in OTHER_INPUT])
def test_the_answers_of_a_method_are_what_its_function_does(name):
    m, rng = METHODS[name], random.Random(5)
    f = m.bind(20.0) if "alpha" in m.keys else m.estimate
    # 400 tables of random numbers. No value may lie outside the two ends that the entry names.
    got = [v for v in (f(*_columns(m, rng)) for _ in range(400)) if v is not None]
    lo, hi = m.span
    assert got
    assert all((lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9) for v in got), (
        f"{name} leaves its span {m.span}"
    )
    if m.kind == "value":
        return
    assert m.r_squared_is_on or m.r_squared_note, (
        f"{name} says neither what its square is a share of nor why there is none"
    )
    if name == "bedroc":
        assert m.null is None  # it depends on the share of actives, so it is worked out for each claim
    else:
        # The average over these tables is the value of pure chance, to within 5 standard errors.
        off = abs(statistics.fmean(got) - m.null)
        assert off <= 5 * statistics.stdev(got) / math.sqrt(len(got)), (
            f"{name} averages {statistics.fmean(got):.2f} on unrelated columns, not its null"
        )
    if lo is not None:
        # With y in the opposite order to x comes the lowest value, and with y in the same order the highest.
        # The baseline of a difference gets the other order.
        xs = [float(i % 2) if m.units_in == "both classes" else float(i) for i in range(24)]
        down = [-x for x in xs]
        ends = (
            f(xs, list(zip(down, xs, strict=True)) if m.difference else down),
            f(xs, list(zip(xs, down, strict=True)) if m.difference else xs),
        )
        assert ends == pytest.approx((lo, hi)), f"{name} on the reversed order and on the same one"


def test_a_key_that_changes_the_estimator_is_bound_to_it():
    """Without `bind` a `tie_tol` or an `alpha` would be accepted, put on the row and not used."""
    assert [name for name, m in METHODS.items() if bool(m.bind) != bool({"tie_tol", "alpha"} & set(m.keys))] == []
    for name in TIE_TOL_METHODS:  # a tolerance that merges nothing changes nothing
        m, columns = METHODS[name], _columns(METHODS[name], random.Random(5))
        assert m.bind(1e-12)(*columns) == pytest.approx(m.estimate(*columns)), (
            f"{name} is bound to the function of another method"
        )
