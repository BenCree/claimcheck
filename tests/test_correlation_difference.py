"""`kind = "correlation_difference"`, method `spearman_paired_difference` (also pearson_ and kendall_): the change in a correlation with a label
when the score x replaces the reference score y, rho(x, against) - rho(y, against), on the rows where all three columns are finite, with an
interval from resampling the declared units and both correlations recomputed on every resample. The schema is the one already registered in
miel_relax_mopac and miel_mopac_10a context.pending.toml (x, y, against, claimed_range, resampling_unit), so those claims move unchanged.
Written before the implementation; every verdict is tested on data whose answer is known.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE, check, kendall, pearson, spearman

VARS = "".join(f'[[variables]]\ndataset = "d"\nname = "{n}"\nunit = "1"\n\n' for n in ("unit", "x", "y", "a", "other"))


def project(tmp_path: Path, rows: list[tuple], rels: str, extra_header: str = "") -> Path:
    """rows = (unit, x, y, a); a blank string is a missing value."""
    lines = ["unit,x,y,a,other"] + [",".join(str(v) for v in r) + ",1" for r in rows]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "c"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n' + extra_header + VARS + rels)
    return tmp_path


def claim(rid="c", x="d.x", y="d.y", against="d.a", method="spearman_paired_difference", extra='claimed_range = [-inf, inf]\n', unit="unit", kind="correlation_difference") -> str:
    s = f'[[relationships]]\nid = "{rid}"\nx = "{x}"\ny = "{y}"\n'
    if against is not None:
        s += f'against = "{against}"\n'
    s += f'kind = "{kind}"\nmethod = "{method}"\n'
    if unit:
        s += f'resampling_unit = "{unit}"\n'
    return s + extra + "\n"


def one(tmp_path, rows, **kw):
    return {r["id"]: r for r in check(project(tmp_path, rows, claim(**kw)))["relationships"]}["c"]


def gauss_rows(n=300, seed=3, signal_x=1.0, signal_y=0.0):
    """a is the label; x = signal_x * a + noise; y = signal_y * a + noise; one row per unit."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a = rng.gauss(0, 1)
        out.append((i, signal_x * a + rng.gauss(0, 0.5), signal_y * a + rng.gauss(0, 0.5), a))
    return out


def test_orientation_is_rho_x_minus_rho_y_exactly():
    """x increasing with a (rho +1), y decreasing with a (rho -1): the difference is +2, and swapping x and y gives -2."""
    import tempfile
    rows = [(i, float(i), float(-i), float(i)) for i in range(20)]
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        fwd = one(Path(d1), rows)
        rev = one(Path(d2), rows, x="d.y", y="d.x")
    assert fwd["estimate"] == 2.0 and fwd["rho_x"] == 1.0 and fwd["rho_ref"] == -1.0
    assert rev["estimate"] == -2.0 and rev["rho_x"] == -1.0 and rev["rho_ref"] == 1.0
    assert fwd["kind"] == "correlation_difference" and fwd["difference_of"].startswith("rho(x, against) - rho(y, against)")


def test_x_equal_to_y_gives_exactly_zero_with_a_degenerate_interval(tmp_path):
    r = one(tmp_path, gauss_rows(), y="d.x", extra="claimed_range = [-0.01, 0.01]\n")
    assert r["estimate"] == 0.0 and r["ci_lo"] == 0.0 and r["ci_hi"] == 0.0 and r["verdict"] == AGREES


def test_a_monotone_transform_of_x_changes_nothing_for_spearman_but_does_for_pearson(tmp_path):
    rng = random.Random(8)
    rows = []
    for i in range(300):
        a = rng.gauss(0, 1)
        x = a + rng.gauss(0, 0.5)
        rows.append((i, math.exp(2.0 * x), x, a))            # exp(2 x) is monotone in x
    sp = one(tmp_path, rows, extra="claimed_range = [-0.001, 0.001]\n")
    assert sp["estimate"] == 0.0 and sp["verdict"] == AGREES
    pe = one(tmp_path, rows, method="pearson_paired_difference", extra="claimed_range = [-0.001, 0.001]\n")
    assert abs(pe["estimate"]) > 0.05                         # the same data are not invariant to the transform under pearson


def test_a_real_gain_has_an_interval_above_zero_and_a_real_loss_below(tmp_path):
    gain = one(tmp_path, gauss_rows(signal_x=1.0, signal_y=0.0), extra="claimed_range = [0.0, inf]\n")
    assert gain["ci_lo"] > 0 and gain["verdict"] == AGREES and gain["rho_x"] > gain["rho_ref"]
    wrong = one(tmp_path, gauss_rows(signal_x=1.0, signal_y=0.0), extra="claimed_range = [-inf, 0.0]\n")
    assert wrong["verdict"] == REFUTED
    loss = one(tmp_path, gauss_rows(signal_x=0.0, signal_y=1.0), extra="claimed_range = [-inf, 0.0]\n")
    assert loss["ci_hi"] < 0 and loss["verdict"] == AGREES


def test_a_point_claim_is_judged_by_the_interval(tmp_path):
    rows = gauss_rows(signal_x=1.0, signal_y=0.0)
    est = one(tmp_path, rows)["estimate"]                                   # the value the data give, read first
    near = one(tmp_path, rows, extra=f"claimed = {round(est, 2)}\n")
    assert near["ci_lo"] <= round(est, 2) <= near["ci_hi"] and near["verdict"] == AGREES
    far = one(tmp_path, rows, extra=f"claimed = {round(est - 0.5, 2)}\n")   # half a rho unit below the interval
    assert far["verdict"] == REFUTED and "OUTSIDE" in far["why"]


def test_rows_are_dropped_jointly_so_both_rhos_see_the_same_rows(tmp_path):
    rows = gauss_rows(60)
    bad = [(1000, "", 0.3, 0.2), (1001, 0.4, "nan", 0.1), (1002, 0.2, 0.1, ""), (1003, "inf", 0.1, 0.1)]
    r = one(tmp_path, rows + bad)
    assert r["n_rows"] == 60 and r["dropped"] == 4
    xs, ys, a = [t[1] for t in rows], [t[2] for t in rows], [t[3] for t in rows]
    assert r["rho_x"] == round(spearman(xs, a), 6) and r["rho_ref"] == round(spearman(ys, a), 6)
    assert r["estimate"] == round(spearman(xs, a) - spearman(ys, a), 6)


def test_pearson_and_kendall_variants_use_their_own_correlation(tmp_path):
    rows = gauss_rows(80)
    xs, ys, a = [t[1] for t in rows], [t[2] for t in rows], [t[3] for t in rows]
    for method, fn in (("pearson_paired_difference", pearson), ("kendall_paired_difference", kendall)):
        r = one(tmp_path, rows, method=method)
        assert r["estimate"] == round(fn(xs, a) - fn(ys, a), 6)


def test_the_row_carries_seed_draws_a_bootstrap_p_and_no_r_squared(tmp_path):
    r = one(tmp_path, gauss_rows(), extra="claimed_range = [-inf, inf]\n")
    assert r["n_boot"] == 2000 and isinstance(r["seed"], int) and r["ci_level"] == 0.95 and r["n_units"] == 300
    assert r["r_squared"] is None and "bootstrap" in r["p_method"] and 0.0 <= r["p_value"] <= 1.0 and r["against"] == "d.a"
    strong = one(tmp_path, gauss_rows(signal_x=1.0, signal_y=0.0))
    assert strong["p_value"] < 0.01


def test_the_same_data_give_the_same_interval_twice(tmp_path):
    a = one(tmp_path, gauss_rows())
    b = one(tmp_path, gauss_rows())
    assert (a["ci_lo"], a["ci_hi"], a["p_value"]) == (b["ci_lo"], b["ci_hi"], b["p_value"])


def test_units_are_resampled_not_rows(tmp_path):
    """Two rows per unit sharing the same values: the interval resamples units, so n_units is half the rows and the row count is reported too."""
    rows = []
    for i, (u, x, y, a) in enumerate(gauss_rows(100)):
        rows += [(i, x, y, a), (i, x, y, a)]
    r = one(tmp_path, rows)
    assert r["n_rows"] == 200 and r["n_units"] == 100


def test_degenerate_inputs_are_unverifiable_not_numbers(tmp_path):
    const = [(i, 1.0, float(i), float(i)) for i in range(20)]                       # x constant: rho(x, a) is undefined
    assert one(tmp_path, const)["verdict"] == UNVERIFIABLE
    assert one(tmp_path, gauss_rows(2))["verdict"] == UNVERIFIABLE                   # fewer than 3 rows
    assert one(tmp_path, [(i, "", "", "") for i in range(10)])["verdict"] == UNVERIFIABLE
    few_units = [(i % 2, x, y, a) for i, (_, x, y, a) in enumerate(gauss_rows(60))]  # two units: no interval
    r = one(tmp_path, few_units)
    assert r["verdict"] == UNVERIFIABLE and "fewer than 3" in r["why"]
    assert one(tmp_path, gauss_rows(), against=None)["verdict"] == UNVERIFIABLE      # `against` is required
    assert "against" in one(tmp_path, gauss_rows(), against=None)["why"]
    assert one(tmp_path, gauss_rows(), against="d.nope")["verdict"] == UNVERIFIABLE   # the label column does not exist
    assert one(tmp_path, gauss_rows(), unit="nope")["verdict"] == UNVERIFIABLE        # the resampling unit is not a column


def test_a_missing_claim_value_is_unverifiable(tmp_path):
    assert one(tmp_path, gauss_rows(), extra="")["verdict"] == UNVERIFIABLE


def test_kind_and_method_must_agree_and_unknown_methods_are_refused(tmp_path):
    assert one(tmp_path, gauss_rows(), kind="correlation")["verdict"] == UNVERIFIABLE
    assert one(tmp_path, gauss_rows(), method="median_paired_difference")["verdict"] == UNVERIFIABLE
    assert one(tmp_path, gauss_rows(), method="spearman", kind="correlation_difference")["verdict"] == UNVERIFIABLE


def test_against_in_another_dataset_is_refused(tmp_path):
    rows = gauss_rows(30)
    (tmp_path / "e.csv").write_text("unit,lab\n" + "\n".join(f"{r[0]},{r[3]}" for r in rows) + "\n")
    extra = '[[datasets]]\nid = "e"\norigin = "computed"\nfiles = ["e.csv"]\n\n[[variables]]\ndataset = "e"\nname = "lab"\nunit = "1"\n\n'
    out = check(project(tmp_path, rows, claim(against="e.lab"), extra_header=extra))["relationships"][0]
    assert out["verdict"] == UNVERIFIABLE and "one dataset" in out["why"]
