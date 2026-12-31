"""Decisions inside the checker that somebody could change in one line, and no other test would fail.

Each test goes through `check()` and compares with something that is worked out another way: by trying
every arrangement, by counting, or with another method that has to give the same number.
"""

from __future__ import annotations

import itertools
import math
import random
from pathlib import Path

import pytest

from claimcheck.relate import UNVERIFIABLE, check


def write(tmp_path: Path, tables: dict[str, dict[str, list]], claims: str) -> list[dict]:
    head = '[project]\nname = "u"\n\n'
    for name, cols in tables.items():
        n = len(next(iter(cols.values())))
        (tmp_path / f"{name}.csv").write_text(
            "\n".join([",".join(cols)] + [",".join(str(c[i]) for c in cols.values()) for i in range(n)]) + "\n"
        )
        head += f'[[datasets]]\nid = "{name}"\norigin = "computed"\nfiles = ["{name}.csv"]\n\n'
        head += "".join(f'[[variables]]\ndataset = "{name}"\nname = "{c}"\nunit = "u"\n\n' for c in cols)
    (tmp_path / "context.toml").write_text(head + claims)
    return check(tmp_path)["relationships"]


def r_of(xs: list[float], ys: list[float]) -> float:
    """Pearson's correlation, written out."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True)) / math.sqrt(
        sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)
    )


def test_the_permutation_draws_from_every_row_of_the_donor_cluster(tmp_path):
    """A shuffle gives each cluster one of the clusters as its donor, and draws every value from all of
    the donor's rows. For four clusters of two rows there are 24 ways to choose the donors and 2^8 ways to
    draw the values, so the p can be counted. Taking only the donor's first value would give another p."""
    x = [1.0, 2.0, 2.5, 4.0, 4.5, 5.0, 7.0, 8.0]
    y = [0.0, 3.0, 1.0, 5.0, 6.0, 2.0, 4.0, 9.0]
    seen = abs(r_of(x, y)) - 1e-12
    donors = list(itertools.permutations(range(4)))
    extreme = sum(
        abs(r_of(x, [y[2 * d[i // 2] + pick[i]] for i in range(8)])) >= seen
        for d in donors
        for pick in itertools.product((0, 1), repeat=8)
    )
    exact = extreme / (24 * 256)
    first_only = sum(abs(r_of(x, [y[2 * d[i // 2]] for i in range(8)])) >= seen for d in donors) / 24
    (r,) = write(
        tmp_path,
        {"d": {"g": [f"g{i // 2}" for i in range(8)], "x": x, "y": y}},
        '[[relationships]]\nid = "P"\nx = "d.x"\ny = "d.y"\nkind = "correlation"\nmethod = "pearson"\nresampling_unit = "g"\n'
        "n_perm = 20000\nclaimed_range = [-1.0, 1.0]\n",
    )
    assert abs(first_only - exact) > 0.05  # so this table can tell the two ways apart
    # Four standard errors of a share that is estimated from 20,000 shuffles.
    assert r["p_value"] == pytest.approx(exact, abs=4 * math.sqrt(exact * (1 - exact) / 20000))


def test_an_infinite_value_is_dropped_and_counted(tmp_path):
    rng = random.Random(1)
    x = [rng.gauss(0, 1) for _ in range(30)]
    y = [a + rng.gauss(0, 0.5) for a in x]
    claim = (
        '[[relationships]]\nid = "I"\nx = "d.x"\ny = "d.y"\nkind = "correlation"\nmethod = "pearson"\nclaimed_range = [0.5, 1.0]\n\n'
        '[[relationships]]\nid = "M"\nx = "d.y"\ny = "d.y"\nkind = "value"\nmethod = "mean"\nclaimed_range = [-1.0, 1.0]\n'
    )
    r, m = write(tmp_path, {"d": {"x": [*x, 0.0, 0.0], "y": [*y, "inf", "-inf"]}}, claim)
    assert (r["dropped"], r["n_rows"], r["verdict"]) == (2, 30, "agrees") and r["estimate"] == pytest.approx(
        r_of(x, y), abs=1e-6
    )
    assert (m["dropped"], m["n_rows"], m["verdict"]) == (2, 30, "agrees") and m["estimate"] == pytest.approx(
        sum(y) / 30, abs=1e-9
    )


def test_the_p_of_a_roc_auc_is_centred_on_one_half(tmp_path):
    """A score that ranks everything the wrong way round is as far from chance as its mirror image, so
    both have the same p. Measured from 0 and not from 0.5, an AUC of 0.2 would look like nothing. One
    of 0.8 would still look good, which is why a good score alone does not test this."""
    rng = random.Random(6)
    label = [1] * 10 + [0] * 20
    score = [round(1.4 * a + rng.gauss(0, 1), 5) for a in label]
    good, bad = write(
        tmp_path,
        {"d": {"a": label, "s": score, "m": [-v for v in score]}},
        "".join(
            f'[[relationships]]\nid = "{c}"\nx = "d.a"\ny = "d.{c}"\nkind = "correlation"\nmethod = "roc_auc"\nclaimed_range = [0.0, 1.0]\n\n'
            for c in "sm"
        ),
    )
    assert good["estimate"] > 0.75 and good["estimate"] + bad["estimate"] == pytest.approx(1.0, abs=1e-6)
    assert bad["p_value"] == good["p_value"] < 0.05


def test_the_interval_of_a_stratified_free_energy_is_a_95_percent_interval(tmp_path):
    """With every frame in the second well the estimate is the mean of the deltas, so its interval has to
    be that of a `mean` claim on the same column. The two use different resamples, 2,000 each, and then
    the widths differ by about 3% (one standard error). So 10% is allowed. A 90% interval would be 16%
    narrower."""
    rng = random.Random(3)
    deltas = {
        "inc": [f"i{k}" for k in range(25) for _ in range(2)],
        "ddg": [round(1 + rng.gauss(0, 0.4), 5) for _ in range(50)],
    }
    frames = {"rep": [f"r{k // 10}" for k in range(60)], "well": [1] * 60}
    s, m = write(
        tmp_path,
        {"f": frames, "e": deltas},
        '[[relationships]]\nid = "S"\nx = "f.well"\ny = "e.ddg"\nkind = "value"\nmethod = "stratified_dF"\nkT = 0.593\nresampling_unit = "rep"\n'
        'y_resampling_unit = "inc"\nclaimed_range = [-inf, inf]\n\n[[relationships]]\nid = "M"\nx = "e.ddg"\ny = "e.ddg"\nkind = "value"\n'
        'method = "mean"\nresampling_unit = "inc"\nclaimed_range = [-inf, inf]\n',
    )
    assert s["estimate"] == pytest.approx(m["estimate"], abs=1e-9) and s["ci_level"] == m["ci_level"] == 0.95
    assert s["ci_width"] == pytest.approx(m["ci_width"], rel=0.10)


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_repeated_join_key_is_refused_on_either_side(tmp_path, side):
    """If a key stands twice in a table, nobody can say which of the two rows is meant. Without this
    check the last one would win on the right side, and nobody would be told."""
    left = {"k": [f"k{i}" for i in range(12)], "x": [float(i) for i in range(12)]}
    right = {"k": [f"k{i}" for i in range(12)], "y": [float((i * 5) % 12) for i in range(12)]}
    table = left if side == "left" else right
    table["k"] = [*table["k"][:-1], "k0"]
    (r,) = write(
        tmp_path,
        {"a": left, "b": right},
        '[[relationships]]\nid = "J"\nx = "a.x"\ny = "b.y"\njoin = "k"\nkind = "correlation"\n'
        'method = "pearson"\nclaimed_range = [-1.0, 1.0]\n',
    )
    assert (
        r["verdict"] == UNVERIFIABLE and f"{'a' if side == 'left' else 'b'} has 1 repeated value(s) of 'k'" in r["why"]
    ), r["why"]
