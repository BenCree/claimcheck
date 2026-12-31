"""`claimcheck.relate` gives one of three verdicts, and each of them has to happen here.

The data are made up, and their true correlation is known. The interval has to be narrow enough to refute a
wrong claim and wide enough to let a right one pass. A check that always gives the same answer is worth nothing.
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path

import pytest

from claimcheck.relate import (
    AGREES,
    ESTIMATORS,
    REFUTED,
    UNVERIFIABLE,
    _mean,
    _median,
    bootstrap_ci,
    check,
    main,
    pearson,
)

REPO = Path(__file__).resolve().parents[1]


def _project(tmp_path: Path, rows: list[dict], relationships: str, variables: str, resampling_unit: str = "") -> Path:
    cols = list(rows[0])
    lines = [",".join(cols)]
    lines += [",".join(str(r[c]) for c in cols) for r in rows]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    ru = f'resampling_unit = "{resampling_unit}"\n' if resampling_unit else ""
    (tmp_path / "context.toml").write_text(
        f'[project]\nname = "t"\n\n'
        f'[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n{ru}\n'
        f"{variables}\n{relationships}\n"
    )
    return tmp_path


_VARS = (
    '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n\n[[variables]]\ndataset = "d"\nname = "y"\nunit = "1"\n'
)


def _rel(claimed: float) -> str:
    return f'[[relationships]]\nx = "d.x"\ny = "d.y"\nkind = "correlation"\nmethod = "pearson"\nclaimed = {claimed}\n'


def _correlated(n: int = 200, rho: float = 0.8, seed: int = 1) -> list[dict]:
    """Pairs with a known population correlation, so the truth is not in doubt."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a = rng.gauss(0, 1)
        b = rho * a + math.sqrt(1 - rho**2) * rng.gauss(0, 1)
        out.append({"x": round(a, 6), "y": round(b, 6), "g": i % 20})
    return out


# ---------------------------------------------------------------------------
# The three verdicts
# ---------------------------------------------------------------------------


def test_a_true_claim_agrees(tmp_path):
    """The data are made with a correlation of 0.8, and the claim is the value that
    this sample gives. So the answer has to be `agrees`."""
    rows = _correlated()
    r = pearson([x["x"] for x in rows], [x["y"] for x in rows])
    d = check(_project(tmp_path, rows, _rel(round(r, 3)), _VARS))
    got = d["relationships"][0]
    assert got["verdict"] == AGREES, got["why"]
    assert got["status"] == "measured"
    assert got["ci_lo"] <= got["claimed"] <= got["ci_hi"]


def test_a_wrong_claim_is_refuted(tmp_path):
    d = check(_project(tmp_path, _correlated(), _rel(0.10), _VARS))
    got = d["relationships"][0]
    assert got["verdict"] == REFUTED and got["status"] == "falsified"
    assert "OUTSIDE" in got["why"]
    assert d["any_refuted"] is True


@pytest.mark.parametrize(
    "y",
    [
        "",
        '[[variables]]\ndataset = "d"\nname = "y"\nunit = ""\n',
        '[[variables]]\ndataset = "d"\nname = "y"\nunit = " "\n',
    ],
)
def test_an_undeclared_unit_is_unverifiable_not_a_pass(tmp_path, y):
    """Without a unit nobody else can compare with the number, so there is no verdict. A blank unit counts as none."""
    only_x = '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n'
    d = check(_project(tmp_path, _correlated(), _rel(0.8), only_x + y))
    got = d["relationships"][0]
    assert got["verdict"] == UNVERIFIABLE and got["status"] == "untested"
    assert "no unit declared for y" in got["why"]
    assert d["any_unverifiable"] is True


def test_the_interval_is_not_so_wide_it_admits_anything(tmp_path):
    """With 200 points and a true correlation of 0.8 the interval must not reach down to 0."""
    d = check(_project(tmp_path, _correlated(), _rel(0.0), _VARS))
    assert d["relationships"][0]["verdict"] == REFUTED


# ---------------------------------------------------------------------------
# The resampling unit
# ---------------------------------------------------------------------------


def test_clustering_widens_the_interval(tmp_path):
    """Rows of one cluster are not independent. Resampled one by one they give an interval that is too narrow, and
    such an interval refutes claims that are true."""
    rows = _correlated(n=200)
    # Each row three times. That is more rows, and no more information.
    inflated = [dict(r) for r in rows for _ in range(3)]
    flat = bootstrap_ci([(r["x"], r["y"]) for r in inflated], None)
    clustered = bootstrap_ci([(r["x"], r["y"]) for r in inflated], [str(r["g"]) for r in inflated])
    assert flat and clustered
    assert (clustered[1] - clustered[0]) > (flat[1] - flat[0]), (
        "clustering must not report MORE precision than resampling rows"
    )
    assert clustered[2] == 20 and flat[2] == 600, "n_units is the number actually resampled, not the row count"


def test_a_resampling_unit_that_is_not_a_column_is_refused(tmp_path):
    rows = _correlated()
    d = check(_project(tmp_path, rows, _rel(0.8), _VARS, resampling_unit="no_such_column"))
    got = d["relationships"][0]
    assert got["verdict"] == UNVERIFIABLE
    assert "resampling unit 'no_such_column' is not a column of the data" in got["why"] and got["spec_error"]


def test_too_few_units_gives_no_interval(tmp_path):
    """Two clusters cannot support a percentile interval, and saying so is a
    different answer from saying the claim is wrong."""
    rows = [{"x": i, "y": i * 2 + (i % 3), "g": i % 2} for i in range(30)]
    d = check(_project(tmp_path, rows, _rel(0.9), _VARS, resampling_unit="g"))
    assert d["relationships"][0]["verdict"] == UNVERIFIABLE


# ---------------------------------------------------------------------------
# The same answer every time, and the arithmetic
# ---------------------------------------------------------------------------


def test_two_runs_of_one_dataset_give_one_interval(tmp_path):
    """An interval that moves between runs of the same data is not a
    measurement. The bootstrap seed is fixed for that reason."""
    p = _project(tmp_path, _correlated(), _rel(0.8), _VARS)
    a, b = check(p)["relationships"][0], check(p)["relationships"][0]
    assert (a["ci_lo"], a["ci_hi"]) == (b["ci_lo"], b["ci_hi"])


def test_r_is_none_rather_than_zero_where_it_is_undefined():
    """0.0 reads as 'no relationship', which is a conclusion. A constant column
    supports no conclusion at all."""
    assert pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert pearson([1.0, 2.0], [1.0, 2.0]) is None  # n < 3
    assert pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)


def test_the_shipped_example_reaches_both_verdicts():
    """The example is the first thing anyone runs. If a first run showed only
    one verdict, a reader would not learn the other exists."""
    d = check(REPO / "examples" / "energy_vs_affinity")
    assert d["verdicts"].get(AGREES) and d["verdicts"].get(REFUTED), d["verdicts"]
    assert set(d["datasets"]) == {"energies", "affinity"}


def test_an_empty_resampling_unit_says_so(tmp_path):
    """A column that is empty and one with two groups both have fewer than 3 units. More data would help with the
    second one only, so the reason has to say which it is."""
    import csv

    from claimcheck.relate import check

    (tmp_path / "data").mkdir()
    with (tmp_path / "data" / "d.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "grp"])
        for i in range(12):
            w.writerow([i, 2 * i + (i % 3), ""])
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/d.csv"]\n'
        '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n'
        '[[variables]]\ndataset = "d"\nname = "y"\nunit = "1"\n'
        '[[relationships]]\nx = "d.x"\ny = "d.y"\nkind = "correlation"\n'
        'method = "pearson"\nclaimed = 0.9\nresampling_unit = "grp"\n'
    )
    r = check(tmp_path)["relationships"][0]
    assert r["verdict"] == "unverifiable"
    assert "EMPTY" in r["why"], r["why"]
    assert "too few groups" in r["why"], r["why"]


def test_a_populated_resampling_unit_still_works(tmp_path):
    """The same table with the column filled in has four units."""
    import csv

    from claimcheck.relate import check

    (tmp_path / "data").mkdir()
    with (tmp_path / "data" / "d.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "grp"])
        for i in range(12):
            w.writerow([i, 2 * i + (i % 3), f"c{i % 4}"])
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/d.csv"]\n'
        '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n'
        '[[variables]]\ndataset = "d"\nname = "y"\nunit = "1"\n'
        '[[relationships]]\nx = "d.x"\ny = "d.y"\nkind = "correlation"\n'
        'method = "pearson"\nclaimed = 0.99\nresampling_unit = "grp"\n'
    )
    r = check(tmp_path)["relationships"][0]
    assert "EMPTY" not in r["why"], r["why"]
    assert r.get("n_units") == 4, r


# ---------------------------------------------------------------------------
# A known answer of 1 from two independent computations
# ---------------------------------------------------------------------------


def _known_answer_rows(rel_noise: float, n: int = 60, seed: int = 3) -> list[dict]:
    """One quantity computed in two ways that agree to a relative `rel_noise`, for example a derivative from a
    program and from finite differences. The numbers have 17 digits, so the file does not round the difference away."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a = rng.uniform(-150, 150)
        out.append({"x": f"{a:.17g}", "y": f"{a * (1 + rel_noise * rng.gauss(0, 1)):.17g}", "g": i})
    return out


def test_a_known_answer_of_one_agrees_at_numerical_precision(tmp_path):
    """Two computations that agree to 1e-7 have a correlation of about 1 - 5e-15. The interval is so narrow that it
    leaves 1.0 out, and the claim has to agree all the same."""
    d = check(_project(tmp_path, _known_answer_rows(1e-7), _rel(1.0), _VARS))
    got = d["relationships"][0]
    assert got["verdict"] == AGREES, got["why"]
    assert "numerical precision" in got["why"]


def test_the_known_answer_tolerance_does_not_rescue_a_real_disagreement(tmp_path):
    """Agreement to 1e-5 gives about 1 - 5e-11. The distance from 1 is fifty times the tolerance of 1e-12."""
    d = check(_project(tmp_path, _known_answer_rows(1e-5), _rel(1.0), _VARS))
    got = d["relationships"][0]
    assert got["verdict"] == REFUTED, got["why"]


# ---------------------------------------------------------------------------
# Verification levels: toy, test_case, reference, real
# ---------------------------------------------------------------------------


def test_relationship_inherits_verification_level_from_dataset(tmp_path):
    """A claim has the level of its dataset, unless it names its own."""
    rows = _correlated(n=30, rho=0.9)
    cols = list(rows[0])
    lines = [",".join(cols)] + [",".join(str(r[c]) for c in cols) for r in rows]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "lvl_test"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nlevel = "toy"\nfiles = ["d.csv"]\n\n'
        f"{_VARS}\n{_rel(0.9)}\n"
    )
    d = check(tmp_path)
    rel = d["relationships"][0]
    assert rel["level"] == "toy"
    assert "levels" in d
    assert d["levels"]["toy"]["total"] == 1


def test_relationship_explicit_verification_level_override(tmp_path):
    """The level that a claim names counts more than that of its dataset."""
    rows = _correlated(n=30, rho=0.9)
    cols = list(rows[0])
    lines = [",".join(cols)] + [",".join(str(r[c]) for c in cols) for r in rows]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    rel_toml = (
        '[[relationships]]\nx = "d.x"\ny = "d.y"\nkind = "correlation"\n'
        'method = "pearson"\nclaimed = 0.9\nlevel = "test_case"\n'
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "lvl_test"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nlevel = "reference"\nfiles = ["d.csv"]\n\n'
        f"{_VARS}\n{rel_toml}\n"
    )
    d = check(tmp_path)
    rel = d["relationships"][0]
    assert rel["level"] == "test_case"
    assert d["levels"]["test_case"]["total"] == 1


def test_the_verdicts_are_counted_for_each_level_and_for_the_claims_without_one(tmp_path):
    rows = _correlated(n=30, rho=0.9)
    (tmp_path / "d.csv").write_text(
        "\n".join([",".join(rows[0])] + [",".join(map(str, r.values())) for r in rows]) + "\n"
    )
    claims = [_rel(claimed) + '\nlevel = "toy"\n' for claimed in (0.9, 0.91, 0.0)] + [
        _rel(0.9).replace("d.y", "d.not_there")
    ]
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "lvl_test"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + "\n".join([_VARS, *claims])
    )
    assert check(tmp_path)["levels"] == {
        "toy": {"total": 3, "agrees": 2, "refuted": 1, "unverifiable": 0},
        "unspecified": {"total": 1, "agrees": 0, "refuted": 0, "unverifiable": 1},
    }


# ---------------------------------------------------------------------------
# `median`, which a few extreme values do not move
# ---------------------------------------------------------------------------


def test_median_is_registered_as_a_value_method_beside_the_mean():
    assert ESTIMATORS["median"] == (_median, "value")
    assert ESTIMATORS["mean"] == (_mean, "value"), "adding the median left the mean as it was"


def test_median_estimator_odd_even_tie_single_and_empty():
    assert _median([], [3.0, 1.0, 2.0]) == 2.0  # odd count: the middle value
    assert _median([], [4.0, 1.0, 3.0, 2.0]) == 2.5  # even count: the mean of the middle two
    assert _median([], [1.0, 2.0, 2.0, 3.0]) == 2.0  # a tie across the middle of an even count
    assert _median([], [2.0, 2.0, 2.0, 2.0]) == 2.0  # all tied
    assert _median([], [1.0, 2.0, 2.0, 10.0]) == 2.0  # a tie, and an outlier that does not move it
    assert _median([], [7.0]) == 7.0  # a single unit
    assert _median([], []) is None  # the empty case


def test_median_is_not_the_mean_on_a_skewed_set():
    skew = [0.0, 0.0, 0.0, 0.0, 100.0]
    assert _median([], skew) == 0.0 and _mean([], skew) == 20.0 and _median([], skew) != _mean([], skew)


_MVARS = (
    '[[variables]]\ndataset = "d"\nname = "unit"\nunit = "1"\n\n[[variables]]\ndataset = "d"\nname = "v"\nunit = "1"\n'
)


def _median_claim(rid: str, method: str, lo: float | None, hi: float | None) -> str:
    rng = ", ".join(("-inf" if lo is None else str(lo), "inf" if hi is None else str(hi)))
    return (
        f'[[relationships]]\nid = "{rid}"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "{method}"\n'
        f'resampling_unit = "unit"\nclaimed_range = [{rng}]\n\n'
    )


def _verdicts(tmp_path: Path, values: list, rels: str) -> dict:
    rows = [{"unit": f"u{i}", "v": v} for i, v in enumerate(values)]
    d = check(_project(tmp_path, rows, rels, _MVARS, resampling_unit="unit"))
    return {r["id"]: r for r in d["relationships"]}


def test_a_median_claim_agrees_refutes_or_straddles_on_data_whose_median_is_known(tmp_path):
    values = [0.10 + 0.001 * (i % 7) for i in range(80)]  # every unit between 0.100 and 0.106, median 0.103
    v = _verdicts(
        tmp_path,
        values,
        _median_claim("in", "median", 0.05, 0.2)
        + _median_claim("out", "median", 0.5, 1.0)
        + _median_claim("edge", "median", 0.103, 1.0)
        + _median_claim("open_below", "median", None, 0.05),
    )
    assert v["in"]["verdict"] == AGREES and v["out"]["verdict"] == REFUTED
    assert v["edge"]["verdict"] == UNVERIFIABLE, "the interval straddles the bound at the median itself"
    assert v["open_below"]["verdict"] == REFUTED, "a one-sided range with an open end: every unit is above 0.05"
    assert 0.100 <= v["in"]["estimate"] <= 0.106


def test_a_few_huge_units_move_the_mean_claim_and_not_the_median_claim(tmp_path):
    values = [(-1) ** i * 0.01 * (i % 5) for i in range(57)] + [100.0, 100.0, 100.0]  # median 0.0, mean about 5
    v = _verdicts(
        tmp_path, values, _median_claim("med", "median", -0.2, 0.2) + _median_claim("avg", "mean", -0.2, 0.2)
    )
    assert v["med"]["verdict"] == AGREES and abs(v["med"]["estimate"]) < 0.05
    assert v["avg"]["verdict"] != AGREES and v["avg"]["estimate"] > 4.0, (
        "the same range on the mean cannot agree: the method is not the mean"
    )


def test_a_median_of_one_unit_or_of_an_empty_column_reads_unverifiable_and_does_not_raise(tmp_path):
    (tmp_path / "one").mkdir()
    one = _verdicts(tmp_path / "one", [0.1], _median_claim("m", "median", 0.0, 1.0))
    assert one["m"]["verdict"] == UNVERIFIABLE  # one unit: nothing to resample, so no interval
    (tmp_path / "none").mkdir()
    rows = [{"unit": f"u{i}", "v": ""} for i in range(5)]  # five units without a value
    d = check(
        _project(tmp_path / "none", rows, _median_claim("m", "median", 0.0, 1.0), _MVARS, resampling_unit="unit")
    )
    got = d["relationships"][0]
    assert got["verdict"] == UNVERIFIABLE and got.get("estimate") is None


# ---------------------------------------------------------------------------
# Ranks with ties, and whole units in the bootstrap
# ---------------------------------------------------------------------------


def test_spearman_gives_tied_values_their_average_rank():
    """The ranks are worked out by hand, and Spearman's correlation is Pearson's on the ranks. If ties were ranked
    by their place in the list, the answer would be a different one."""
    from claimcheck.relate import spearman

    xs, ys = [1.0, 1.0, 2.0, 3.0, 3.0], [0.0, 5.0, 5.0, 7.0, 9.0]
    expected = pearson([1.5, 1.5, 3.0, 4.5, 4.5], [1.0, 2.5, 2.5, 4.0, 5.0])
    assert spearman(xs, ys) == pytest.approx(expected, abs=1e-12)
    assert spearman(xs, ys) != pytest.approx(pearson([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0]), abs=1e-6)
    # scipy has to agree, where it is installed.
    stats = pytest.importorskip("scipy.stats")
    rng = random.Random(31)
    for _ in range(10):
        a = [float(rng.randrange(6)) for _ in range(200)]
        b = [float(round(0.4 * v + rng.gauss(0, 1))) for v in a]
        assert spearman(a, b) == pytest.approx(stats.spearmanr(a, b).statistic, abs=1e-12)


def test_no_bootstrap_draw_ever_splits_a_unit():
    """Each row has its own number in x, so we can see which rows a draw took. All rows of a unit have to be there
    equally often."""
    from collections import Counter

    rng = random.Random(8)
    clusters, pairs = [], []
    for u in range(30):
        for _ in range(rng.randint(1, 5)):
            clusters.append(f"u{u}")
            pairs.append((float(len(pairs)), rng.gauss(0, 1)))
    unit_of = {int(p[0]): c for p, c in zip(pairs, clusters, strict=True)}
    size_of = Counter(clusters)
    seen = {"draws": 0, "split": 0, "sizes": set()}

    def recording(xs, ys):
        per_unit: dict[str, list[int]] = {}
        for row_id, m in Counter(int(v) for v in xs).items():
            per_unit.setdefault(unit_of[row_id], []).append(m)
        whole = all(len(ms) == size_of[u] and len(set(ms)) == 1 for u, ms in per_unit.items())
        seen["draws"] += 1
        seen["split"] += not whole
        seen["sizes"].add(sum(ms[0] for ms in per_unit.values()))
        return pearson(xs, ys)

    _, _, n_units = bootstrap_ci(pairs, clusters, estimate=recording)
    assert n_units == 30 and seen["split"] == 0 and seen["sizes"] == {30} and seen["draws"] > 1000
    # Without a unit nearly every draw takes some of them apart, so the test can see it.
    seen.update(draws=0, split=0, sizes=set())
    bootstrap_ci(pairs, None, estimate=recording)
    assert seen["split"] > 0.9 * seen["draws"]


# ---------------------------------------------------------------------------
# What the command prints
# ---------------------------------------------------------------------------


def test_each_claim_is_printed_by_its_id_with_its_source_and_a_short_note_on_the_p(tmp_path, capsys):
    """A claim without an id is printed by its columns. What else is known about the p and the source is in the file."""
    named = 'id = "R1"\nevidence = { source = "a paper", extracted_by = "a reader" }\n'
    rows = [{**r, "x": int(r["x"] > 0)} for r in _correlated()]
    bedroc = _rel(0.9).replace("pearson", "bedroc") + "alpha = 20.0\n"
    root = _project(tmp_path, rows, _rel(0.0) + named + _rel(0.0) + bedroc, _VARS)
    assert main([str(root)]) == 0
    said = capsys.readouterr().out
    assert "REFUTED R1   claimed 0.0  ->" in said and "REFUTED d.x ~ d.y   claimed 0.0  ->" in said
    assert "\n          a paper [a reader]\n" in said and "unknown" not in said and "falsified" not in said
    assert "R1: r2(values) = " in said and "p = 0.0005 (the smallest these draws can give)  [two-sided" in said
    assert re.search(r"; distance from the random-ranking expectation 0\.\d+\]\n", said), said
    assert "figure" not in said


def test_the_claims_without_a_figure_are_listed_only_when_figures_are_required(tmp_path, capsys):
    """The option may also stand between the folder and the file to write."""
    root, out = _project(tmp_path, _correlated(), _rel(0.0), _VARS), tmp_path / "out.json"
    assert main([str(root), "--require-figures", str(out)]) == 1 and out.is_file()
    assert "1 of 1 claim(s) name no `figure` that exists: d.x ~ d.y" in capsys.readouterr().out


def test_a_project_without_claims_says_so(tmp_path, capsys):
    assert main([str(_project(tmp_path, _correlated(), "", _VARS))]) == 0
    assert "  no claims over 200 row(s) -> " in capsys.readouterr().out
