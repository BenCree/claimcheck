"""Does one prediction follow the measured values better than another? Three methods that answer with a difference.

`spearman_difference`, `pearson_difference` and `mae_difference` compare two predicted columns, `y` and
`baseline`, with the same measured column `x`. A resample takes a row with both of its predictions, so what
these have in common cancels. The mean absolute error (MAE) is better when it is smaller, so there a negative
difference speaks for `y`.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from claimcheck.relate import (
    ALL_PAIRED_DIFFERENCE_METHODS,
    ESTIMATORS,
    PAIRED_METRIC_DIFFERENCE_METHODS,
    bootstrap_ci,
    check,
    mae_difference,
    mid_ranks,
    paired_raw_swap_p,
    paired_swap_p,
    pearson,
    pearson_difference,
    spearman,
    spearman_difference,
    spearman_difference_tie_tol,
)
from claimcheck.scrutiny import METHOD_RANGE


def packed(a: list[float], b: list[float]) -> list[tuple[float, float]]:
    return list(zip(a, b, strict=True))


# --- the three differences by themselves ---------------------------------------------------------


def test_self_copy_is_exactly_zero_for_all_three():
    xs = [1.0, 2.5, 4.0, 5.5, 7.0, 8.5]
    ys = [1.2, 2.0, 4.1, 5.2, 6.8, 8.9]
    assert spearman_difference(xs, packed(ys, ys)) == 0.0
    assert pearson_difference(xs, packed(ys, ys)) == 0.0
    assert mae_difference(xs, packed(ys, ys)) == 0.0


def test_sign_direction_and_extremes():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    pos = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    neg = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    better = [1.1, 2.1, 2.9, 4.0, 5.1, 5.9]
    worse = [3.0, 0.0, 5.0, 2.0, 7.0, 4.0]

    # A correlation of 1 against one of -1.
    assert spearman_difference(xs, packed(pos, neg)) == pytest.approx(2.0, abs=1e-12)
    assert spearman_difference(xs, packed(neg, pos)) == pytest.approx(-2.0, abs=1e-12)
    assert pearson_difference(xs, packed(pos, neg)) == pytest.approx(2.0, abs=1e-12)
    assert pearson_difference(xs, packed(neg, pos)) == pytest.approx(-2.0, abs=1e-12)
    assert spearman_difference(xs, packed(better, worse)) > 0.0
    assert pearson_difference(xs, packed(better, worse)) > 0.0
    # The error of `better` is the smaller one, so its difference is negative.
    assert mae_difference(xs, packed(better, worse)) < 0.0
    assert mae_difference(xs, packed(worse, better)) > 0.0
    assert mae_difference(xs, packed(better, worse)) == -mae_difference(xs, packed(worse, better))


def test_degenerate_inputs_return_none():
    xs = [1.0, 2.0, 3.0, 4.0]
    const = [5.0, 5.0, 5.0, 5.0]
    good = [1.0, 2.0, 3.0, 4.0]

    for fn in (spearman_difference, pearson_difference, mae_difference):
        assert fn([], []) is None
        assert fn([1.0, 2.0], [(1.0, 2.0)]) is None
        assert fn(xs, good) is None  # type: ignore[arg-type]

    # A correlation needs three rows, and it does not exist for a constant column.
    for fn in (spearman_difference, pearson_difference):
        assert fn([1.0, 2.0], packed([1.0, 2.0], [2.0, 1.0])) is None
        assert fn(xs, packed(const, good)) is None
        assert fn(xs, packed(good, const)) is None
        assert fn(const, packed(good, good)) is None


def test_registrations_and_ranges():
    for m in ("spearman_difference", "pearson_difference", "mae_difference"):
        fn, kind = ESTIMATORS[m]
        assert kind == "correlation"
        assert m in PAIRED_METRIC_DIFFERENCE_METHODS
        assert m in ALL_PAIRED_DIFFERENCE_METHODS
        assert callable(fn)
    assert METHOD_RANGE["spearman_difference"] == (-2.0, 2.0)
    assert METHOD_RANGE["pearson_difference"] == (-2.0, 2.0)
    assert METHOD_RANGE["mae_difference"] == (None, None)


# --- the interval and the p value ----------------------------------------------------------------


def test_paired_bootstrap_has_zero_width_on_identical_columns():
    """If the two columns were resampled separately, these intervals would have a width."""
    rng = random.Random(11)
    xs = [rng.gauss(0.0, 1.0) for _ in range(90)]
    ys = [x + rng.gauss(0.0, 0.3) for x in xs]
    units = [f"u{i // 3}" for i in range(90)]
    for fn in (spearman_difference, pearson_difference, mae_difference):
        lo, hi, n = bootstrap_ci(packed(xs, packed(ys, ys)), units, estimate=fn)
        assert (lo, hi) == (0.0, 0.0) and n == 30


def test_paired_bootstrap_is_narrower_than_separate_intervals_when_cohort_noise_dominates():
    """The two predictions are nearly the same, and the units lie far apart. So most of the uncertainty of each
    score comes from the choice of the units, which both share, and it cancels in the difference."""
    rng = random.Random(19)
    n_units, per_unit = 40, 3
    xs, a, b, units = [], [], [], []
    for u in range(n_units):
        cohort_x = rng.gauss(0.0, 2.0)
        for _ in range(per_unit):
            xv = cohort_x + rng.gauss(0.0, 0.4)
            yv = xv + rng.gauss(0.0, 0.4)
            bv = yv + rng.gauss(0.0, 0.05)
            xs.append(xv)
            a.append(yv)
            b.append(bv)
            units.append(f"u{u}")

    for diff_fn, single_fn in ((spearman_difference, spearman), (pearson_difference, pearson)):
        lo_a, hi_a, _ = bootstrap_ci(packed(xs, a), units, estimate=single_fn)
        lo_b, hi_b, _ = bootstrap_ci(packed(xs, b), units, estimate=single_fn)
        lo_d, hi_d, _ = bootstrap_ci(packed(xs, packed(a, b)), units, estimate=diff_fn)
        assert 0.0 < (hi_d - lo_d) < min(hi_a - lo_a, hi_b - lo_b) / 3.0

    def mae_single(u: list[float], v: list[float]) -> float:
        return math.fsum(abs(vi - ui) for ui, vi in zip(u, v, strict=True)) / len(u)

    lo_ma, hi_ma, _ = bootstrap_ci(packed(xs, a), units, estimate=mae_single)
    lo_mb, hi_mb, _ = bootstrap_ci(packed(xs, b), units, estimate=mae_single)
    lo_md, hi_md, _ = bootstrap_ci(packed(xs, packed(a, b)), units, estimate=mae_difference)
    assert 0.0 < (hi_md - lo_md) < min(hi_ma - lo_ma, hi_mb - lo_mb) / 2.0


def test_mid_ranks_preserves_spearman_and_zscore_preserves_pearson():
    """For the p value the two predictions trade places within a unit, so they are put on one scale first: ranks
    for Spearman, and a mean of 0 and an sd of 1 for Pearson. That must not change the correlation itself."""
    rng = random.Random(23)
    xs = [rng.gauss(0.0, 1.0) for _ in range(60)]
    ys = [x + 0.5 * rng.gauss(0.0, 1.0) for x in xs]
    tied = [float(rng.randint(0, 4)) for _ in xs]
    assert spearman(xs, mid_ranks(ys)) == pytest.approx(spearman(xs, ys), abs=1e-12)
    assert spearman(xs, mid_ranks(tied)) == pytest.approx(spearman(xs, tied), abs=1e-12)

    # The same prediction in other units is no better and no worse, so the p is 1.
    scaled = [100.0 * y + 50.0 for y in ys]
    assert pearson_difference(xs, packed(ys, scaled)) == pytest.approx(0.0, abs=1e-12)
    p, floor = paired_raw_swap_p(
        packed(xs, packed(ys, scaled)),
        [f"u{i}" for i in range(60)],
        n_perm=200,
        estimate=pearson_difference,
        standardize=True,
    )
    assert p == 1.0 and floor == pytest.approx(1 / 201)


def test_swap_p_identical_extreme_and_calibrated():
    rng = random.Random(31)
    xs = [float(i) for i in range(60)]
    ys = [x + rng.gauss(0.0, 0.2) for x in xs]
    neg = [-x + rng.gauss(0.0, 0.2) for x in xs]
    units = [f"u{i // 2}" for i in range(60)]

    # A prediction against its own copy: the largest p there is.
    p_sp_id, _ = paired_swap_p(packed(xs, packed(ys, ys)), units, n_perm=200, estimate=spearman_difference)
    p_pr_id, _ = paired_raw_swap_p(
        packed(xs, packed(ys, ys)), units, n_perm=200, estimate=pearson_difference, standardize=True
    )
    p_ma_id, _ = paired_raw_swap_p(
        packed(xs, packed(ys, ys)), units, n_perm=200, estimate=mae_difference, standardize=False
    )
    assert p_sp_id == 1.0 and p_pr_id == 1.0 and p_ma_id == 1.0

    # A good prediction against its opposite: the smallest p that 200 swaps allow.
    p_sp_ex, floor = paired_swap_p(packed(xs, packed(ys, neg)), units, n_perm=200, estimate=spearman_difference)
    p_pr_ex, _ = paired_raw_swap_p(
        packed(xs, packed(ys, neg)), units, n_perm=200, estimate=pearson_difference, standardize=True
    )
    p_ma_ex, _ = paired_raw_swap_p(
        packed(xs, packed(ys, neg)), units, n_perm=200, estimate=mae_difference, standardize=False
    )
    assert p_sp_ex == pytest.approx(floor)
    assert p_pr_ex == pytest.approx(floor)
    assert p_ma_ex == pytest.approx(floor)

    # Two units are too few for a p.
    assert (
        paired_swap_p(
            packed(xs[:4], packed(ys[:4], neg[:4])), ["u1", "u1", "u2", "u2"], n_perm=50, estimate=spearman_difference
        )
        is None
    )
    assert (
        paired_raw_swap_p(
            packed(xs[:4], packed(ys[:4], neg[:4])),
            ["u1", "u1", "u2", "u2"],
            n_perm=50,
            estimate=pearson_difference,
            standardize=True,
        )
        is None
    )

    # Two predictions that are equally good: a p of 0.05 or less should come up in about 5 of 100 tables.
    rej_pr = rej_ma = 0
    n_sets = 100
    for _ in range(n_sets):
        x_t = [rng.gauss(0.0, 1.0) for _ in range(60)]
        u_t = [f"u{i // 2}" for i in range(60)]
        a_t = [xv + rng.gauss(0.0, 0.5) for xv in x_t]
        b_t = [xv + rng.gauss(0.0, 0.5) for xv in x_t]
        pp, _ = paired_raw_swap_p(
            packed(x_t, packed(a_t, b_t)), u_t, n_perm=200, estimate=pearson_difference, standardize=True
        )
        pm, _ = paired_raw_swap_p(
            packed(x_t, packed(a_t, b_t)), u_t, n_perm=200, estimate=mae_difference, standardize=False
        )
        rej_pr += pp <= 0.05
        rej_ma += pm <= 0.05
    assert 0 < rej_pr / n_sets < 0.15
    assert 0 < rej_ma / n_sets < 0.15


def test_spearman_difference_tie_tol():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    b = [1.0 + 1e-9, 2.0 - 1e-9, 3.0 + 1e-9, 4.0 - 1e-9, 5.0 + 1e-9, 6.0 - 1e-9]
    assert spearman_difference(xs, packed(a, b)) == 0.0
    # Here the noise turns the order within each pair around, unless `tie_tol` makes the pair a tie.
    x_tied = [1.0, 1.0 + 1e-9, 2.0, 2.0 + 1e-9, 3.0, 3.0 + 1e-9]
    a_tied = [1.0, 1.0 + 1e-9, 2.0, 2.0 + 1e-9, 3.0, 3.0 + 1e-9]
    b_tied = [1.0 + 1e-9, 1.0, 2.0 + 1e-9, 2.0, 3.0 + 1e-9, 3.0]
    assert spearman_difference(x_tied, packed(a_tied, b_tied)) > 0.0
    assert spearman_difference_tie_tol(1e-6)(x_tied, packed(a_tied, b_tied)) == 0.0


# --- whole claims: verdicts, refusals and figures ------------------------------------------------


def _write_project(tmp_path: Path, rels: str, *, scale_y: float = 1.0, unit_b: str = "kcal/mol") -> Path:
    """90 compounds in units of three, with a good prediction, a copy of it, an unrelated one and a constant."""
    rng = random.Random(71)
    lines = ["id,unit,truth,pred_good,pred_copy,pred_bad,pred_const"]
    for i in range(90):
        t = rng.gauss(-8.0, 1.5)
        g = (t + rng.gauss(0.0, 0.3)) * scale_y
        bad = rng.gauss(-8.0, 1.5) * scale_y
        lines.append(f"c{i},u{i // 3},{t:.6f},{g:.6f},{g:.6f},{bad:.6f},1.0")
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "paired_test"\nlicence = "CC0-1.0"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "truth"\nunit = "kcal/mol"\n\n'
        '[[variables]]\ndataset = "d"\nname = "pred_good"\nunit = "kcal/mol"\n\n'
        '[[variables]]\ndataset = "d"\nname = "pred_copy"\nunit = "kcal/mol"\n\n'
        f'[[variables]]\ndataset = "d"\nname = "pred_bad"\nunit = "{unit_b}"\n\n'
        '[[variables]]\ndataset = "d"\nname = "pred_const"\nunit = "kcal/mol"\n\n' + rels
    )
    return tmp_path


def _rel(cid: str, method: str, extra: str = "") -> str:
    return (
        f'\n[[relationships]]\nid = "{cid}"\nkind = "correlation"\nmethod = "{method}"\n'
        f'resampling_unit = "unit"\n{extra}\n'
    )


def test_end_to_end_self_copy_direction_and_no_r_squared(tmp_path):
    """The square of a difference is no share of anything, so no row has an R squared."""
    rels = (
        _rel(
            "sp_ka", "spearman_difference", 'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_copy"\nclaimed = 0.0'
        )
        + _rel(
            "pr_ka", "pearson_difference", 'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_copy"\nclaimed = 0.0'
        )
        + _rel("ma_ka", "mae_difference", 'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_copy"\nclaimed = 0.0')
        + _rel(
            "sp_win",
            "spearman_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\nclaimed_range = [0.1, 2.0]',
        )
        + _rel(
            "pr_win",
            "pearson_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\nclaimed_range = [0.1, 2.0]',
        )
        + _rel(
            "ma_win",
            "mae_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\nclaimed_range = [-inf, -0.1]',
        )
    )
    out = {r["id"]: r for r in check(_write_project(tmp_path, rels))["relationships"]}
    for cid in ("sp_ka", "pr_ka", "ma_ka"):
        row = out[cid]
        assert row["verdict"] == "agrees"
        assert (row["estimate"], row["ci_lo"], row["ci_hi"]) == (0.0, 0.0, 0.0)
        assert row["r_squared"] is None
        assert row["p_value"] == 1.0
    assert out["sp_win"]["verdict"] == "agrees" and out["sp_win"]["spearman_y"] > out["sp_win"]["spearman_baseline"]
    assert out["pr_win"]["verdict"] == "agrees" and out["pr_win"]["pearson_y"] > out["pr_win"]["pearson_baseline"]
    assert out["ma_win"]["verdict"] == "agrees" and out["ma_win"]["mae_y"] < out["ma_win"]["mae_baseline"]
    assert all(r["r_squared"] is None for r in out.values())


def _p_values(tmp_path: Path, columns: dict[str, list[float]], rel_of: dict[str, str]) -> dict[str, dict]:
    """The verdict rows of a project with these columns, four rows of data to a unit, and one claim per entry of
    `rel_of`."""
    names = list(columns)
    rows = [",".join(["unit", *names])] + [
        ",".join([f"u{i // 4}", *map(repr, vals)]) for i, vals in enumerate(zip(*columns.values(), strict=True))
    ]
    (tmp_path / "d.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + "".join(f'[[variables]]\ndataset = "d"\nname = "{n}"\nunit = "1"\n\n' for n in names)
        + "".join(_rel(cid, method, f'x = "d.x"\nclaimed = 0.0\n{rest}') for cid, (method, rest) in rel_of.items())
    )
    return {r["id"]: r for r in check(tmp_path)["relationships"]}


def test_the_p_of_a_difference_reads_no_scale_and_no_rounding_noise(tmp_path):
    """The p stays the same if one prediction is given in other units, and if `tie_tol` removes noise of 1e-9."""
    rng = random.Random(3)
    x = [float(rng.randrange(8)) for _ in range(48)]
    y, b = ([v + rng.choice((-2.0, -1.0, 0.0, 1.0, 2.0)) for v in x] for _ in range(2))
    noisy = [v + rng.choice((-1e-9, 1e-9)) for v in b]
    out = _p_values(
        tmp_path,
        {"x": x, "y": y, "b": b, "b_in_other_units": [1000 * v for v in b], "b_noisy": noisy},
        {
            "pearson": ("pearson_difference", 'y = "d.y"\nbaseline = "d.b"'),
            "pearson_scaled": ("pearson_difference", 'y = "d.y"\nbaseline = "d.b_in_other_units"'),
            "spearman": ("spearman_difference", 'y = "d.y"\nbaseline = "d.b"'),
            "spearman_snapped": ("spearman_difference", 'y = "d.y"\nbaseline = "d.b_noisy"\ntie_tol = 1e-6'),
        },
    )
    assert 0.01 < out["pearson"]["p_value"] == out["pearson_scaled"]["p_value"] < 1
    assert 0.01 < out["spearman"]["p_value"] == out["spearman_snapped"]["p_value"] < 1


def test_a_difference_in_a_family_has_no_permutation_null_for_maxT(tmp_path):
    """maxT needs shuffled data. The p of a difference comes from swapping two columns, so only Holm's method,
    which works for any p, corrects it for the number of claims."""
    rng = random.Random(4)
    x = [rng.gauss(0, 1) for _ in range(48)]
    y, b = ([v + rng.gauss(0, 1) for v in x] for _ in range(2))
    out = _p_values(
        tmp_path,
        {"x": x, "y": y, "b": b},
        {m: (m, 'y = "d.y"\nbaseline = "d.b"\nfamily = "f"') for m in ("pearson_difference", "mae_difference")},
    )
    for row in out.values():
        assert row["p_holm"] is not None and row["p_maxT"] is None and "no permutation null" in row["p_maxT_note"]


def test_mae_difference_refuses_mismatched_units_and_allows_unbound_ci_width(tmp_path):
    # An error without a unit cannot be subtracted from one in kcal/mol.
    rels_bad = _rel(
        "ma_unit", "mae_difference", 'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\nclaimed = 0.0'
    )
    out_bad = {r["id"]: r for r in check(_write_project(tmp_path, rels_bad, unit_b="1"))["relationships"]}
    assert out_bad["ma_unit"]["verdict"] == "unverifiable"
    assert "same declared unit" in out_bad["ma_unit"]["why"]

    # An error has a unit, so no fixed limit suits the width of its interval. Here it is wide, and only a claim
    # that sets `max_ci_width` itself is stopped by it.
    p2 = tmp_path / "scaled"
    p2.mkdir()
    lines = ["id,unit,truth,pred_a,pred_b"]
    rng = random.Random(5)
    for i in range(60):
        t = rng.gauss(0.0, 200.0)
        a = t + rng.gauss(0.0, 50.0)
        b = t + rng.gauss(0.0, 50.0)
        lines.append(f"c{i},u{i // 2},{t:.4f},{a:.4f},{b:.4f}")
    (p2 / "d.csv").write_text("\n".join(lines) + "\n")
    (p2 / "context.toml").write_text(
        '[project]\nname = "scaled"\nlicence = "CC0-1.0"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "truth"\nunit = "kJ/mol"\n\n'
        '[[variables]]\ndataset = "d"\nname = "pred_a"\nunit = "kJ/mol"\n\n'
        '[[variables]]\ndataset = "d"\nname = "pred_b"\nunit = "kJ/mol"\n\n'
        + _rel("ma_wide", "mae_difference", 'x = "d.truth"\ny = "d.pred_a"\nbaseline = "d.pred_b"\nclaimed = 0.0')
        + _rel(
            "ma_capped",
            "mae_difference",
            'x = "d.truth"\ny = "d.pred_a"\nbaseline = "d.pred_b"\nclaimed = 0.0\nmax_ci_width = 1.0',
        )
    )
    out_scaled = {r["id"]: r for r in check(p2)["relationships"]}
    assert out_scaled["ma_wide"]["ci_width"] > 2.0 and out_scaled["ma_wide"]["verdict"] == "agrees"
    assert out_scaled["ma_capped"]["verdict"] == "unverifiable"
    assert "stops discriminating" in out_scaled["ma_capped"]["why"]


def test_refusals_for_constant_few_units_tie_tol_and_missing_baseline(tmp_path):
    """A constant column has no correlation, a difference needs a `baseline`, and `tie_tol` is for ranks only."""
    rels = (
        _rel(
            "sp_const",
            "spearman_difference",
            'x = "d.truth"\ny = "d.pred_const"\nbaseline = "d.pred_bad"\nclaimed = 0.0',
        )
        + _rel(
            "pr_const",
            "pearson_difference",
            'x = "d.truth"\ny = "d.pred_const"\nbaseline = "d.pred_bad"\nclaimed = 0.0',
        )
        + _rel("no_base", "spearman_difference", 'x = "d.truth"\ny = "d.pred_good"\nclaimed = 0.0')
        + _rel(
            "pr_tietol",
            "pearson_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\ntie_tol = 1e-4\nclaimed = 0.0',
        )
        + _rel(
            "ma_tietol",
            "mae_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\ntie_tol = 1e-4\nclaimed = 0.0',
        )
    )
    out = {r["id"]: r for r in check(_write_project(tmp_path, rels))["relationships"]}
    assert all(r["verdict"] == "unverifiable" for r in out.values())
    assert "needs `baseline =" in out["no_base"]["why"]
    assert "tie_tol" in out["pr_tietol"]["why"] and "tie_tol" in out["ma_tietol"]["why"]

    # Two units are too few for an interval.
    p_small = tmp_path / "small"
    p_small.mkdir()
    (p_small / "d.csv").write_text("id,unit,x,y,b\n0,u1,1,1,2\n1,u1,2,2,1\n2,u2,3,3,4\n3,u2,4,4,3\n")
    (p_small / "context.toml").write_text(
        '[project]\nname = "small"\nlicence = "CC0-1.0"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "y"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "b"\nunit = "1"\n\n'
        + _rel("two_units", "mae_difference", 'x = "d.x"\ny = "d.y"\nbaseline = "d.b"\nclaimed = 0.0')
    )
    out_small = check(p_small)["relationships"][0]
    assert out_small["verdict"] == "unverifiable" and "fewer than 3" in out_small["why"]


def test_spearman_difference_default_max_ci_width_is_scaled_for_span_4(tmp_path):
    # The difference of two correlations runs from -2 to 2, and by default its interval may be half as wide. With
    # 18 units of noise it is narrower than that, and with 7 units it is not.
    for n, expect_verdict, lo_w, hi_w in ((18, "agrees", 1.0, 2.0), (7, "unverifiable", 2.0, 4.0)):
        rng = random.Random(101)
        p = tmp_path / f"span4_{n}"
        p.mkdir()
        lines = ["id,unit,x,y,b"]
        for i in range(n):
            x = float(i)
            lines.append(f"c{i},u{i},{x},{rng.gauss(0.0, 1.0):.6f},{rng.gauss(0.0, 1.0):.6f}")
        (p / "d.csv").write_text("\n".join(lines) + "\n")
        (p / "context.toml").write_text(
            '[project]\nname = "span4"\nlicence = "CC0-1.0"\n\n'
            '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
            '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n\n'
            '[[variables]]\ndataset = "d"\nname = "y"\nunit = "1"\n\n'
            '[[variables]]\ndataset = "d"\nname = "b"\nunit = "1"\n\n'
            + _rel("sp", "spearman_difference", 'x = "d.x"\ny = "d.y"\nbaseline = "d.b"\nclaimed = 0.0')
        )
        row = check(p)["relationships"][0]
        assert lo_w < row["ci_width"] < hi_w
        assert row["verdict"] == expect_verdict


def test_figure_rendering_is_clean_nature_style_two_series_scatter(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    from claimcheck import figures

    rels = (
        _rel(
            "sp_fig",
            "spearman_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\nclaimed_range = [0.1, 2.0]',
        )
        + _rel(
            "pr_fig",
            "pearson_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\nclaimed_range = [0.1, 2.0]',
        )
        + _rel(
            "ma_fig",
            "mae_difference",
            'x = "d.truth"\ny = "d.pred_good"\nbaseline = "d.pred_bad"\nclaimed_range = [-inf, -0.1]',
        )
    )
    proj = _write_project(tmp_path, rels, unit_b="kcal/mol")
    (proj / "results").mkdir()
    out = check(proj)
    (proj / "results" / "claims.json").write_text(json.dumps(out))
    index = figures.build(proj, proj / "figures" / "claims")
    assert len(index) == 3
    for entry in index:
        assert entry["n_points"] == 90
        assert (proj / entry["figure"]).is_file()
        note = (proj / entry["commentary"]).read_text()
        assert "Two-series scatter" in note
        assert "pred_good" in note and "pred_bad" in note
        assert "y = x" in note
        assert "No error bars are drawn" in note

    # The drawing itself has no title and no notes in it, and both axes show their unit.
    claim_row = out["relationships"][2]
    ctx = __import__("tomllib").loads((proj / "context.toml").read_text())
    from claimcheck.datasets import load as load_dataset

    sets = {d["id"]: load_dataset(proj, d) for d in ctx["datasets"]}
    pairs, clusters, x_col, y_col = figures.pairs_for(proj, ctx, claim_row, sets)
    fig = figures.figure(claim_row, pairs, clusters, x_col, y_col, {"d": ["d.csv"]})
    ax = fig.axes[0]
    assert ax.get_title() == ""
    assert fig._suptitle is None
    assert not ax.texts and not fig.texts
    assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
    assert ax.get_legend() is not None and not ax.get_legend().get_frame_on()
    assert "(kcal/mol)" in ax.get_xlabel() and "(kcal/mol)" in ax.get_ylabel()
    plt.close(fig)
