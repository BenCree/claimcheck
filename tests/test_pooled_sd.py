"""The run-to-run scatter of replicates, pooled over groups: `pooled_sd`, `pooled_se` and `pool_check`.

A typical group is one ligand that was simulated three times. Three runs say little about the standard
deviation (sd), so the groups are put together, and `pool_check` asks whether they may be. The methods are
explained in `docs/pooled_sd.md`. The expected values are worked out by hand, or come from made-up groups with
a known sd, from published tables and, where it is installed, from scipy.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from claimcheck import relate
from claimcheck.relate import (
    AGREES,
    ESTIMATORS,
    POOL_BOOTSTRAP_MIN_GROUPS,
    REFUTED,
    UNVERIFIABLE,
    _pooled_groups,
    _pooled_sd,
    _pooled_se,
    _pooled_se_arithmetic,
    _sd,
    bootstrap_ci,
    brown_forsythe,
    check,
    chi2_cdf,
    chi2_ppf,
    effective_replicates,
    f_sf,
    pool_check_outcome,
    pooled_chi2_interval,
    pooling_trigger,
)

VARS = (
    '[[variables]]\ndataset = "d"\nname = "ligand"\nunit = "1"\n\n'
    '[[variables]]\ndataset = "d"\nname = "dg"\nunit = "kcal/mol"\n\n'
    '[[variables]]\ndataset = "d"\nname = "ts"\nunit = "fs"\n'
)


def project(
    tmp_path: Path, groups: dict, rels: str, protocol: dict | None = None, extra_rows: list | None = None
) -> Path:
    """A project with one row per run. `protocol` says which time step a group was run with, 2 fs by default."""
    lines = ["ligand,dg,ts"]
    for g, vs in groups.items():
        for v in vs:
            lines.append(f"{g},{v},{(protocol or {}).get(g, 2)}")
    lines += extra_rows or []
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + VARS
        + "\n"
        + rels
    )
    return tmp_path


def rel(
    rid: str,
    method: str = "pooled_sd",
    claimed=None,
    rng=None,
    extra: str = "",
    group: str | None = "ligand",
    unit: str | None = "ligand",
    y: str = "dg",
) -> str:
    s = f'[[relationships]]\nid = "{rid}"\nx = "d.{y}"\ny = "d.{y}"\nkind = "value"\nmethod = "{method}"\n'
    if group:
        s += f'group = "{group}"\n'
    if unit:
        s += f'resampling_unit = "{unit}"\n'
    if claimed is not None:
        s += f"claimed = {claimed}\n"
    if rng is not None:
        s += f"claimed_range = [{rng[0]}, {rng[1]}]\n"
    return s + extra + "\n"


def one(tmp_path: Path, groups: dict, rels: str, rid: str = "c", **kw) -> dict:
    """Check a project and return the row of claim `rid`, or the only row there is."""
    rows = {r["id"]: r for r in check(project(tmp_path, groups, rels, **kw))["relationships"]}
    return rows[rid] if rid in rows or len(rows) != 1 else next(iter(rows.values()))


def fresh(tmp_path: Path, name: str) -> Path:
    """A new empty sub-directory, for a second project in one test."""
    p = tmp_path / name
    p.mkdir()
    return p


def draw(n_groups: int, n_rep: int, sd, seed: int, mean_spread: float = 5.0) -> dict:
    """Made-up groups. Each has its own mean, and its replicates scatter around it with the given sd."""
    rng = random.Random(seed)
    sds = sd if isinstance(sd, list) else [sd] * n_groups
    out = {}
    for i in range(n_groups):
        mu = rng.uniform(-mean_spread, mean_spread)  # one mean for all replicates of the group
        out[f"L{i:02d}"] = [round(rng.gauss(mu, sds[i]), 6) for _ in range(n_rep)]
    return out


# ---------------------------------------- chi-square and F, which relate.py computes itself


@pytest.mark.parametrize(
    "df,lo,hi", [(1, 0.000982, 5.024), (2, 0.0506, 7.378), (10, 3.247, 20.483), (16, 6.908, 28.845)]
)
def test_chi_square_quantiles_match_the_table(df, lo, hi):
    assert chi2_ppf(0.025, df) == pytest.approx(lo, rel=2e-3)
    assert chi2_ppf(0.975, df) == pytest.approx(hi, rel=2e-3)


def test_chi_square_cdf_inverts_and_bounds():
    assert chi2_cdf(0.0, 4) == 0.0
    assert chi2_cdf(chi2_ppf(0.3, 7), 7) == pytest.approx(0.3, abs=1e-12)
    assert chi2_cdf(2.0, 2) == pytest.approx(1 - math.exp(-1.0), abs=1e-12)  # chi-square on 2 df is exponential
    with pytest.raises(ValueError):
        chi2_ppf(1.0, 3)


def test_f_tail_matches_closed_form_and_table():
    assert f_sf(39.0, 2, 2) == pytest.approx(0.025, abs=1e-12)  # on (2, 2) the tail is exactly 1 / (1 + f)
    assert f_sf(3.326, 5, 10) == pytest.approx(0.05, abs=5e-4)  # F(0.95; 5, 10) = 3.326
    assert f_sf(0.0, 3, 3) == 1.0


def test_distribution_functions_against_scipy_when_installed():
    st = pytest.importorskip("scipy.stats")
    for df in (1, 2, 3, 7, 16, 40):
        for p in (0.01, 0.025, 0.5, 0.975, 0.999):
            assert chi2_ppf(p, df) == pytest.approx(st.chi2.ppf(p, df), rel=1e-9)
    for f, d1, d2 in ((0.3, 2, 5), (1.0, 4, 4), (5.5, 7, 20), (40.0, 2, 3)):
        assert f_sf(f, d1, d2) == pytest.approx(st.f.sf(f, d1, d2), rel=1e-9)
    rng = random.Random(5)
    gs = [[rng.gauss(0, s) for _ in range(n)] for s, n in ((1, 5), (2, 6), (4, 7), (1.5, 4))]
    ref = st.levene(*gs, center="median")
    bf = brown_forsythe(gs)
    assert bf["statistic"] == pytest.approx(ref.statistic, rel=1e-9)
    assert bf["p_value"] == pytest.approx(ref.pvalue, rel=1e-9)


def test_pooled_interval_is_the_chi_square_interval():
    # 8 ligands with 3 runs each have 16 degrees of freedom, two for each ligand.
    lo, hi = pooled_chi2_interval(1.0, 16)
    assert (lo, hi) == (pytest.approx(0.745, abs=1e-3), pytest.approx(1.522, abs=1e-3))
    # One ligand with 3 runs has 2, and its interval is very wide.
    lo, hi = pooled_chi2_interval(1.0, 2)
    assert (lo, hi) == (pytest.approx(0.52, abs=5e-3), pytest.approx(6.29, abs=1e-2))
    assert pooled_chi2_interval(3.0, 16) == pytest.approx(tuple(3.0 * v for v in pooled_chi2_interval(1.0, 16)))


def hartley_fmax_critical(k: int, df: int, alpha: float = 0.05) -> float:
    """Hartley's bound for F-max, which is the largest group variance over the smallest.

    `k` groups that share one sd stay below it in 95% of cases. Each has `df` degrees of freedom, one less than
    its number of runs.
    """
    return relate.fmax_critical([df] * k, alpha)


def test_hartley_fmax_for_two_groups_is_the_f_quantile():
    """Either of two groups can have the larger variance. So the 5% are split in two halves, and the bound is the
    0.975 quantile of F(df, df)."""
    for df in (1, 2, 3, 10, 24):
        crit = hartley_fmax_critical(2, df, 0.05)
        assert f_sf(crit, df, df) == pytest.approx(0.025, rel=1e-6)
    assert hartley_fmax_critical(2, 1, 0.05) == pytest.approx(647.789, abs=1e-3)  # F(0.975; 1, 1)
    assert hartley_fmax_critical(2, 2, 0.05) == pytest.approx(39.0, abs=1e-5)  # F(0.975; 2, 2)
    assert hartley_fmax_critical(2, 10, 0.05) == pytest.approx(3.717, abs=0.01)  # F(0.975; 10, 10)


def test_hartley_fmax_for_many_groups_of_two_or_three_runs():
    """The expected bounds come from a separate numerical integral that was checked by simulation, and not from
    this function."""
    for k, df, bound in ((8, 1, 46271.1), (12, 1, 129019.0), (20, 1, 446336.0), (50, 1, 3.78746e6), (500, 2, 66136.7)):
        assert hartley_fmax_critical(k, df) == pytest.approx(bound, rel=1e-5), (k, df)
    # With 1 degree of freedom the smallest of k variances shrinks as 1 / k^2. So for twice as many groups the
    # bound is about four times as large.
    b100, b200, b400 = (hartley_fmax_critical(k, 1) for k in (100, 200, 400))
    assert 4.0 < b200 / b100 < 5.0 and 4.0 < b400 / b200 < 5.0


def duplicate_pairs(k: int, sds, seed: int) -> dict:
    """`k` ligands with two runs each, where `sds(i)` is the sd of ligand i."""
    rng = random.Random(seed)
    return {f"L{i:02d}": [rng.gauss(0, sds(i)) for _ in range(2)] for i in range(k)}


def test_pool_check_does_not_refute_fifty_duplicates_that_share_one_sd(tmp_path):
    """Fifty ligands run twice, all with the same sd. The largest variance is 750,000 times the smallest, which is
    ordinary for 50 pairs. If one ligand scatters a hundred times more, the claim is refuted."""
    r = one(tmp_path, duplicate_pairs(50, lambda i: 1.0, 19), check_rel())
    assert (
        r["verdict"] == UNVERIFIABLE and r["pool_failed"] == [] and "can be refuted here but not confirmed" in r["why"]
    ), r["why"]
    fm = r["pool_criteria"]["fmax"]
    assert fm["variance_ratio"] == pytest.approx(749109.6, rel=1e-3) and fm["threshold"] == pytest.approx(
        3.78746e6, rel=1e-5
    )
    bad = one(fresh(tmp_path, "one_noisy"), duplicate_pairs(50, lambda i: 100.0 if i == 7 else 1.0, 19), check_rel())
    assert bad["verdict"] == REFUTED and bad["pool_failed"] == ["fmax"], bad["why"]


# Groups with different numbers of runs. The smallest variance tends to come from the groups with the fewest runs,
# so a bound for the average group is far too low. For 10 ligands run twice and 10 run three times it is 1,380 at the
# rounded mean of the degrees of freedom, and 99,626 is right. Each entry has the degrees of freedom and the bound.

MIXED = {
    "4 on 2 runs and 4 on 3": ([1] * 4 + [2] * 4, 11002.457),
    "10 and 10": ([1] * 10 + [2] * 10, 99626.284),
    "2 on 2 runs and 18 on 3": ([1] * 2 + [2] * 18, 5772.8092),
    "4 on 3 runs and 4 on 10": ([2] * 4 + [9] * 4, 166.73182),
    "one of each from 2 to 9 runs": (list(range(1, 9)), 600.73623),
    "1 on 2 runs and 5 on 201": ([1] + [200] * 5, 284.23608),
}


def fmax_of(dfs: list[int], variances: list[float]) -> dict:
    """The F-max part of the pooling check, for groups with these degrees of freedom and variances."""
    sds = {i: math.sqrt(v) for i, v in enumerate(variances)}
    return pooling_trigger(sds, dict(enumerate(dfs)), {"not_computed": "not looked at here"})["pool_criteria"]["fmax"]


@pytest.mark.parametrize("design", MIXED)
def test_the_fmax_bound_uses_the_degrees_of_freedom_of_each_group(design):
    """The expected bounds come from integrating scipy's chi-square, and not from this function."""
    dfs, bound = MIXED[design]
    assert fmax_of(dfs, [1.0] * len(dfs))["threshold"] == pytest.approx(bound, rel=1e-6)
    # The order of the groups does not matter.
    assert fmax_of(dfs[::-1], [1.0] * len(dfs))["threshold"] == pytest.approx(bound, rel=1e-6)


@pytest.mark.parametrize("d1, d2", [(1, 2), (1, 9), (2, 5), (3, 40), (7, 1000), (1, 5000)])
def test_the_fmax_bound_for_two_unequal_groups_is_exact(d1, d2):
    """Either group can have the larger variance, so the two tails of F have to add up to 5%. The last pair is
    hard to integrate, because one distribution is very narrow compared with the range of the other."""
    r = fmax_of([d1, d2], [1.0, 1.0])["threshold"]
    assert f_sf(r, d1, d2) + f_sf(r, d2, d1) == pytest.approx(0.05, rel=1e-6)


@pytest.mark.parametrize(
    "dfs",
    [[1] * 20, [1] * 4 + [2] * 4, [1] * 10 + [2] * 10, [2] * 4 + [9] * 4],
    ids=["20 pairs", "4 on 2 runs and 4 on 3", "10 and 10", "4 on 3 runs and 4 on 10"],
)
def test_groups_that_share_one_sd_fail_one_time_in_twenty(dfs):
    """This is what the bound is for. With 4,000 draws three standard errors are 0.0103."""
    rng = random.Random(21)
    failed = sum(fmax_of(dfs, [rng.gammavariate(d / 2, 2 / d) for d in dfs])["result"] == "fail" for _ in range(4000))
    assert abs(failed / 4000 - 0.05) < 0.0103, failed / 4000


def test_a_design_that_has_no_fmax_bound_is_refused():
    for dfs in ([], [3], [2, 0]):
        with pytest.raises(ValueError):
            relate.fmax_critical(dfs)


def mixed_runs(counts: list[int], sds, seed: int) -> dict:
    """Ligands with these numbers of runs, where `sds(i)` is the sd of ligand i."""
    rng = random.Random(seed)
    return {f"L{i:02d}": [round(rng.gauss(0, sds(i)), 6) for _ in range(n)] for i, n in enumerate(counts)}


def test_pool_check_does_not_refute_ligands_run_two_and_three_times(tmp_path):
    """Ten ligands run twice and ten run three times, all with the same sd. The largest variance is 26,000 times
    the smallest, below the bound of 99,626. Two runs are too few to confirm the claim. If one ligand scatters
    three hundred times more, the claim is refuted."""
    counts = [2] * 10 + [3] * 10
    r = one(tmp_path, mixed_runs(counts, lambda i: 1.0, 8), check_rel())
    fm = r["pool_criteria"]["fmax"]
    assert 1379.8 < fm["variance_ratio"] < fm["threshold"] == pytest.approx(99626.284, rel=1e-6)
    assert r["verdict"] == UNVERIFIABLE and r["pool_failed"] == [] and "refuted here but not confirmed" in r["why"], r[
        "why"
    ]
    assert fm["df_used"] is None and fm["informative"] is False  # some groups have 1 degree of freedom only
    bad = one(fresh(tmp_path, "one_noisy"), mixed_runs(counts, lambda i: 300.0 if i == 7 else 1.0, 8), check_rel())
    assert bad["verdict"] == REFUTED and "fmax" in bad["pool_failed"], bad["why"]
    assert "exceeds the F-max bound 9.963e+04 (5%, k = 20, df of each group)" in bad["why"], bad["why"]


@pytest.mark.parametrize(
    "counts, verdict", [((3, 3), AGREES), ((2, 3), UNVERIFIABLE), ((2, 12), UNVERIFIABLE), ((2, 2), UNVERIFIABLE)]
)
def test_fmax_confirms_only_where_every_group_has_two_degrees_of_freedom(tmp_path, counts, verdict):
    """What counts is each group, and not their mean. The Brown-Forsythe test needs three groups, so F-max is the
    only test here."""
    r = one(
        tmp_path,
        {f"L{i}": [0.0, 1.0, 0.4, 0.7, 0.2, 0.9, 0.1, 0.5, 0.3, 0.8, 0.6, 0.45][:n] for i, n in enumerate(counts)},
        check_rel(),
    )
    fm = r["pool_criteria"]["fmax"]
    assert fm["result"] == "pass" and fm["informative"] is (verdict == AGREES)
    assert r["verdict"] == verdict, r["why"]


# The Brown-Forsythe test asks whether the values lie about equally far from the median of their group in all groups.
# In a group of two, both values lie equally far from it. So the group says nothing about how much these distances
# scatter, and counting it as if it did makes the statistic too large.


@pytest.mark.parametrize(
    "counts",
    [(2,) * 18 + (4,) * 3, (2,) * 18 + (5,) * 3, (2,) * 8 + (10,) * 3],
    ids=["18 of 2 and 3 of 4", "18 of 2 and 3 of 5", "8 of 2 and 3 of 10"],
)
def test_brown_forsythe_keeps_its_level_beside_groups_of_two(counts):
    """The groups share one sd, so a p of 0.10 or less must not come up in more than 10% of the draws, and it has to
    come up in some. If the groups of two counted, it would come up in 84%, 59% and 20%. Three standard errors of 1,000
    draws are 0.028."""
    rng = random.Random(31)
    low = sum(
        brown_forsythe([[rng.gauss(0, 1) for _ in range(n)] for n in counts])["p_value"] <= relate.POOL_BF_P_MIN
        for _ in range(1000)
    )
    assert 0 < low / 1000 < 0.10 + 0.028, low / 1000


def test_a_group_of_two_changes_nothing_in_brown_forsythe():
    gs = [[0.1, 0.9, 0.4, 0.2], [2.0, 5.0, 3.0], [7.0, 7.5, 7.1, 7.9, 7.3]]
    alone, beside = brown_forsythe(gs), brown_forsythe([[1.0, 2.0], *gs, [0.0, 900.0]])
    assert beside == alone and alone["n_groups"] == 3 and "p_value" in alone


def test_a_failure_among_the_larger_groups_stands_beside_groups_of_two(tmp_path):
    """Groups of two cannot confirm the claim, and they do not hide a difference among the others either."""
    r = one(tmp_path, mixed_runs([2] * 5 + [10] * 6, lambda i: 3.0 if i % 2 else 1.0, 1), check_rel())
    assert r["verdict"] == REFUTED and r["pool_failed"] == ["bf"], r["why"]
    assert "is not above 0.1 (groups of 3 or more runs)" in r["why"], r["why"]


@pytest.mark.parametrize(
    "counts, verdict",
    [([10] * 11, AGREES), ([2] + [10] * 10, UNVERIFIABLE), ([2] * 18 + [3] * 2, UNVERIFIABLE)],
    ids=["all of 10", "one of 2", "most of 2"],
)
def test_a_test_that_did_not_look_at_every_group_confirms_nothing(tmp_path, counts, verdict):
    """All groups share one sd. The claim is about every group, so a ligand with two runs leaves it undecided, and
    the reason asks for a third run."""
    r = one(tmp_path, mixed_runs(counts, lambda i: 1.0, 2), check_rel())
    assert r["pool_failed"] == [] and r["verdict"] == verdict, r["why"]
    assert ("3 or more runs in every group" in r["why"]) == (verdict == UNVERIFIABLE), r["why"]


def test_hartley_fmax_orders_with_groups_and_df():
    base = hartley_fmax_critical(4, 6)
    assert hartley_fmax_critical(8, 6) > base  # with more groups the extremes lie further apart
    assert hartley_fmax_critical(4, 20) < base  # with more runs each variance is known better
    # With 8 groups of 3 runs only a very large difference is noticed.
    assert hartley_fmax_critical(8, 2) > 50
    # A published table has about 8.4 for 3 groups with 6 degrees of freedom (see docs/pooled_sd.md).
    assert 8.2 < hartley_fmax_critical(3, 6) < 8.6


def test_numbers_quoted_in_the_docs_are_reproduced():
    """F-max bounds for three runs per group, and the chi-square factors in the table of `docs/pooled_sd.md`."""
    for k, bound in ((2, 39.0), (3, 87.49), (5, 202.38), (6, 266.18), (8, 403.08), (12, 704.41)):
        assert hartley_fmax_critical(k, 2) == pytest.approx(bound, rel=1e-3)
    assert math.sqrt(hartley_fmax_critical(8, 2)) == pytest.approx(20.08, abs=0.02)
    for df, lo, hi in ((2, 0.52, 6.29), (4, 0.60, 2.87), (16, 0.745, 1.522), (40, 0.82, 1.28)):
        assert pooled_chi2_interval(1.0, df) == (pytest.approx(lo, abs=6e-3), pytest.approx(hi, abs=6e-3))


# ---------------------------------------- the pooled sd and the pooled se


def test_hand_computed_pooled_sd():
    """The squared deviations add up to 2 in [1, 2, 3] and to 8 in [2, 4, 6], and each group has 2 degrees of
    freedom. So the pooled sd is sqrt(10 / 4)."""
    pairs, info = _pooled_groups(
        [{"g": "a", "v": v} for v in (1, 2, 3)] + [{"g": "b", "v": v} for v in (2, 4, 6)], "v", "g", None
    )
    assert pairs == [(2.0, 2.0), (2.0, 8.0)]
    assert info["df"] == 4 and info["n_groups_used"] == 2
    assert _pooled_sd([p[0] for p in pairs], [p[1] for p in pairs]) == pytest.approx(math.sqrt(2.5), abs=1e-12)
    assert info["group_sd"] == {"a": 1.0, "b": 2.0}


def test_duplicates_give_dahlbergs_method_error():
    """Two values that differ by d have the variance d^2 / 2. So the pooled sd of n pairs is sqrt(sum d^2 / 2n),
    which is known as Dahlberg's method error (see `docs/pooled_sd.md`)."""
    pairs_in = [(1.0, 1.4), (5.0, 4.1), (-2.0, -2.9), (0.3, 0.35)]
    rows = [{"g": f"p{i}", "v": v} for i, p in enumerate(pairs_in) for v in p]
    pairs, info = _pooled_groups(rows, "v", "g", None)
    dahlberg = math.sqrt(sum((a - b) ** 2 for a, b in pairs_in) / (2 * len(pairs_in)))
    assert _pooled_sd([p[0] for p in pairs], [p[1] for p in pairs]) == pytest.approx(dahlberg, abs=1e-12)
    assert info["df"] == 4 and info["group_mean"]["p0"] == pytest.approx(1.2)


def test_one_group_pooled_sd_is_the_plain_sd():
    vals = [0.3, 1.9, 2.2, 4.8, 3.1]
    pairs, _ = _pooled_groups([{"g": "a", "v": v} for v in vals], "v", "g", None)
    assert _pooled_sd([p[0] for p in pairs], [p[1] for p in pairs]) == pytest.approx(_sd([], vals), abs=1e-12)


def test_pooled_se_is_the_pooled_sd_over_root_mean_replicates():
    # Three runs in every group.
    rows = [{"g": g, "v": v} for g, vs in (("a", (1, 2, 3)), ("b", (2, 4, 6)), ("c", (5, 5.5, 6.5))) for v in vs]
    pairs, _ = _pooled_groups(rows, "v", "g", None)
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    assert _pooled_se(xs, ys) == pytest.approx(_pooled_sd(xs, ys) / math.sqrt(3), abs=1e-12)
    # Groups of 2 and 4 runs. Their mean is 3, and their harmonic mean is 2 / (1/2 + 1/4) = 8/3. The harmonic mean is
    # the default, and a claim can ask for the ordinary one.
    rows = [{"g": g, "v": v} for g, vs in (("a", (1, 2)), ("b", (2, 4, 6, 7))) for v in vs]
    pairs, info = _pooled_groups(rows, "v", "g", None)
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    assert info["mean_replicates"] == 3.0 and info["harmonic_replicates"] == pytest.approx(8.0 / 3.0)
    assert (
        effective_replicates(xs, "harmonic") == pytest.approx(8.0 / 3.0)
        and effective_replicates(xs, "arithmetic") == 3.0
    )
    assert _pooled_se(xs, ys) == pytest.approx(_pooled_sd(xs, ys) / math.sqrt(8.0 / 3.0), abs=1e-12)
    assert _pooled_se_arithmetic(xs, ys) == pytest.approx(_pooled_sd(xs, ys) / math.sqrt(3.0), abs=1e-12)
    # The harmonic mean is the smaller one, so its se is the larger one.
    assert _pooled_se(xs, ys) > _pooled_se_arithmetic(xs, ys)
    # Why the harmonic mean: the mean of n runs has the variance sigma^2 / n. The average of that over the groups is
    # sigma^2 divided by the harmonic mean of n.
    ns = [x + 1 for x in xs]
    assert sum(1.0 / n for n in ns) / len(ns) == pytest.approx(1.0 / effective_replicates(xs, "harmonic"))


def test_a_group_drawn_twice_keeps_its_own_sum_of_squares():
    """The bootstrap can draw a group twice, and then it has to count as two groups, each with its own mean. This
    is why every group is first reduced to its degrees of freedom and its sum of squares."""
    pairs, _ = _pooled_groups(
        [{"g": g, "v": v} for g, vs in (("a", (0, 2)), ("b", (10, 14))) for v in vs], "v", "g", None
    )
    twice = [pairs[0], pairs[0], pairs[1]]
    assert _pooled_sd([p[0] for p in twice], [p[1] for p in twice]) == pytest.approx(
        math.sqrt((2 + 2 + 8) / 3), abs=1e-12
    )


def test_singleton_groups_are_dropped_and_counted(tmp_path):
    groups = draw(5, 3, 1.0, seed=2) | {"S1": [9.9], "S2": [-4.0]}
    r = one(tmp_path, groups, rel("c", claimed=1.0))
    assert r["n_groups_used"] == 5 and r["n_groups_dropped"] == 2 and r["groups_dropped"] == ["S1", "S2"]
    assert r["df"] == 10 and r["n_rows"] == 17 and r["n_rows_used"] == 15


def test_the_verdict_row_carries_every_new_field(tmp_path):
    r = one(tmp_path, draw(8, 3, 1.0, seed=3), rel("c", claimed=1.0))
    for key in (
        "estimate",
        "ci_lo",
        "ci_hi",
        "ci_chi2_lo",
        "ci_chi2_hi",
        "ci_chi2_note",
        "df",
        "df_satterthwaite",
        "n_groups_used",
        "n_groups_dropped",
        "group_sd",
        "group_n",
        "sd_ratio_max_min",
        "brown_forsythe",
        "pool_justified",
        "pool_criteria",
        "pool_failed",
        "pool_unchecked",
        "pooled_note",
        "mean_replicates",
        "harmonic_replicates",
        "n_units",
        "resampling_unit",
        "group",
        "interval",
        "interval_source",
        "ci_bootstrap_lo",
        "ci_bootstrap_hi",
        "ci_satterthwaite_lo",
        "ci_satterthwaite_hi",
    ):
        assert key in r, key
    assert r["df"] == 16 and r["n_units"] == 8 and r["resampling_unit"] == "ligand" and r["group"] == "ligand"
    assert r["r_squared"] is None and r["p_value"] is None
    assert r["ci_chi2_lo"] < r["estimate"] < r["ci_chi2_hi"]
    assert "chi2 interval decides" in r["why"] and "bootstrap interval is" in r["why"] and "trigger rule" in r["why"]
    assert r["interval"] == "chi2" and "default: 8 groups, below 35" in r["interval_source"]
    # The chi-square interval decides the verdict, and the row keeps the other one too.
    assert (r["ci_lo"], r["ci_hi"]) == (r["ci_chi2_lo"], r["ci_chi2_hi"])
    for c in r["pool_criteria"].values():
        assert c["result"] in ("pass", "fail", "not_computed")
    assert r["pool_criteria"]["fmax"]["threshold"] > 1 and r["pool_criteria"]["fmax"]["df_used"] == 2
    assert "low_power_note" in r["brown_forsythe"]


def test_the_known_answer_agrees_and_a_wrong_claim_is_refuted(tmp_path):
    groups = draw(30, 3, 1.0, seed=4)
    ok = one(tmp_path, groups, rel("ok", claimed=1.0), rid="ok")
    assert ok["verdict"] == AGREES and ok["ci_lo"] <= 1.0 <= ok["ci_hi"]
    bad = one(tmp_path, groups, rel("bad", claimed=3.0), rid="bad")
    assert bad["verdict"] == REFUTED
    assert one(tmp_path, groups, rel("in", rng=[0.5, 2.0]), rid="in")["verdict"] == AGREES
    assert one(tmp_path, groups, rel("out", rng=[2.0, 5.0]), rid="out")["verdict"] == REFUTED


def test_pooled_se_row_is_the_se_not_the_sd(tmp_path):
    groups = draw(30, 3, 1.0, seed=4)
    sd = one(tmp_path, groups, rel("c", "pooled_sd", claimed=1.0))
    se = one(tmp_path, groups, rel("c", "pooled_se", claimed=1.0 / math.sqrt(3)))
    assert se["estimate"] == pytest.approx(sd["estimate"] / math.sqrt(3), abs=2e-6)
    assert se["pooled_sd"] == pytest.approx(sd["estimate"], abs=2e-6)
    assert se["ci_chi2_hi"] == pytest.approx(sd["ci_chi2_hi"] / math.sqrt(3), abs=2e-6)
    assert se["verdict"] == AGREES


# ---------------------------------------- how often the intervals are right, and the pooling check


def test_the_exact_chi_square_interval_covers_at_the_nominal_rate():
    """The interval has to contain the true sd, 1.7 here, in 95% of cases. The data are 8 groups of 3 runs.

    A single seed can be off by more than three standard errors by chance, so four seeds are put together.
    """
    n_draw, hit = 4000, 0
    for seed in (11, 12, 13, 14):
        rng = random.Random(seed)
        for _ in range(n_draw):
            ss = df = 0
            for _g in range(8):
                v = [rng.gauss(0, 1.7) for _ in range(3)]
                m = sum(v) / 3
                ss += sum((x - m) ** 2 for x in v)
                df += 2
            lo, hi = pooled_chi2_interval(math.sqrt(ss / df), df)
            hit += lo <= 1.7 <= hi
    total = 4 * n_draw
    se = math.sqrt(0.95 * 0.05 / total)
    assert abs(hit / total - 0.95) <= 3 * se, hit / total


def _bootstrap_coverage(n_groups: int, n_rep: int, n_draw: int, seed: int) -> float:
    """How often the bootstrap interval contains the true sd of 1.7."""
    rng = random.Random(seed)
    hit = 0
    for _ in range(n_draw):
        pairs = []
        for _g in range(n_groups):
            v = [rng.gauss(0, 1.7) for _ in range(n_rep)]
            m = sum(v) / n_rep
            pairs.append((float(n_rep - 1), sum((x - m) ** 2 for x in v)))
        ci = bootstrap_ci(pairs, None, estimate=_pooled_sd)
        hit += ci is not None and ci[0] <= 1.7 <= ci[1]
    return hit / n_draw


def test_the_bootstrap_interval_covers_with_many_groups_and_is_recorded_with_few():
    """With 40 groups the bootstrap interval is right about as often as it should be. With 8 it is too narrow
    and holds the true sd in about 85% of the draws. The standard error of that is 2%."""
    many = _bootstrap_coverage(40, 3, 150, seed=21)
    assert 0.88 <= many <= 0.995, many
    few = _bootstrap_coverage(8, 3, 300, seed=22)
    print(f"percentile-bootstrap coverage of the true pooled sd, 8 groups of 3: {few:.3f}; 40 groups of 3: {many:.3f}")
    assert 0.78 < few < 0.91, few


def test_equal_variance_groups_are_poolable(tmp_path):
    r = one(tmp_path, draw(6, 6, 1.0, seed=1), rel("c", claimed=1.0))
    assert r["pool_justified"] is True and r["pool_failed"] == []
    assert r["pool_criteria"]["fmax"]["result"] == "pass" and r["pool_criteria"]["bf"]["result"] == "pass"
    assert r["brown_forsythe"]["p_value"] > 0.10
    assert r["pool_unchecked"] == ["protocol"]  # the claim names no protocol column, and the row says so


def test_very_different_variances_are_flagged_and_the_verdict_is_not_changed(tmp_path):
    groups = draw(6, 6, [0.2, 0.4, 1.0, 2.0, 4.0, 8.0], seed=1)
    r = one(tmp_path, groups, rel("c", rng=[0.0, 100.0]))
    assert r["pool_justified"] is False
    assert set(r["pool_failed"]) == {"fmax", "bf"}
    assert r["brown_forsythe"]["p_value"] < 0.05
    assert r["sd_ratio_max_min"] > 5
    assert r["verdict"] == AGREES  # the warning does not change the verdict
    assert "NOT justified" in r["why"] and "the verdict is unchanged" in r["why"]


def test_brown_forsythe_cannot_be_computed_at_two_replicates_and_says_so():
    # Groups of two only, then two groups only, then one group of more than two.
    two = [[1.0, 2.0], [3.0, 5.0], [0.0, 9.0]]
    assert "not_computed" in brown_forsythe(two)
    assert "not_computed" in brown_forsythe([[1.0, 2.0, 4.0], [3.0, 5.0, 9.0]])
    mixed = brown_forsythe([[1.0, 2.0], [3.0, 5.0], [0.0, 9.0, 2.0, 4.0]])
    assert "p_value" not in mixed and "3 groups of 3 or more values, has 1" in mixed["not_computed"]
    # The pooling check then has a reason where a p would stand.
    t = pooling_trigger({"a": 1.0, "b": 1.2, "c": 0.9}, {"a": 1, "b": 1, "c": 1}, brown_forsythe(two))
    assert t["pool_criteria"]["bf"]["result"] == "not_computed" and "bf" in t["pool_unchecked"]


def test_a_zero_group_sd_fails_the_fmax_criterion():
    """If every sd is zero, there is no ratio to test."""
    t = pooling_trigger({"a": 0.0, "b": 1.0, "c": 2.0}, {"a": 2, "b": 2, "c": 2}, {"not_computed": "x"})
    assert t["pool_criteria"]["fmax"]["result"] == "fail" and t["pool_justified"] is False
    t0 = pooling_trigger({"a": 0.0, "b": 0.0}, {"a": 2, "b": 2}, {"not_computed": "x"})
    assert t0["pool_criteria"]["fmax"]["result"] == "not_computed"


def test_protocol_column_is_checked_when_declared(tmp_path):
    """Runs with a time step of 2 fs and of 4 fs are not the same procedure, so they must not be pooled together."""
    groups = draw(6, 3, 1.0, seed=6)
    same = one(tmp_path, groups, rel("c", claimed=1.0, extra='protocol = "ts"\n'), protocol={g: 2 for g in groups})
    assert same["pool_criteria"]["protocol"]["result"] == "pass" and "protocol" not in same["pool_unchecked"]
    mixed = one(
        tmp_path,
        groups,
        rel("c", claimed=1.0, extra='protocol = "ts"\n'),
        protocol={g: (2 if i < 3 else 4) for i, g in enumerate(groups)},
    )
    assert (
        mixed["pool_criteria"]["protocol"]["result"] == "fail"
        and "protocol" in mixed["pool_failed"]
        and mixed["pool_justified"] is False
    )
    assert mixed["pool_criteria"]["protocol"]["distinct_values"] == ["2", "4"]
    missing = one(tmp_path, groups, rel("c", claimed=1.0, extra='protocol = "nope"\n'))
    assert missing["verdict"] == UNVERIFIABLE and "nope" in missing["why"]


def test_satterthwaite_df_equals_the_nominal_df_for_equal_group_sds(tmp_path):
    """Satterthwaite's method counts fewer degrees of freedom when the groups differ in their sd."""
    groups = {f"L{i}": [i, i + 1.0, i + 2.0] for i in range(5)}  # every group has sd exactly 1
    r = one(tmp_path, groups, rel("c", claimed=1.0))
    assert r["df_satterthwaite"] == pytest.approx(10.0, abs=1e-3) and r["sd_ratio_max_min"] == pytest.approx(1.0)
    assert r["estimate"] == pytest.approx(1.0)
    unequal = one(tmp_path, draw(6, 3, [0.1, 0.1, 0.1, 5.0, 5.0, 5.0], seed=8), rel("c", rng=[0, 100]))
    assert unequal["df_satterthwaite"] < unequal["df"]


# ---------------------------------------- too few data, bad values and wrong keys


def test_a_constant_column_is_unverifiable_with_estimate_zero(tmp_path):
    r = one(tmp_path, {f"L{i}": [1.5, 1.5, 1.5] for i in range(4)}, rel("c", claimed=0.0))
    assert r["verdict"] == UNVERIFIABLE and r["estimate"] == 0.0 and "exactly 0" in r["why"]


def test_fewer_than_two_groups_with_replicates_is_unverifiable(tmp_path):
    r = one(tmp_path, {"A": [1.0, 2.0, 3.0], "B": [4.0], "C": [5.0]}, rel("c", claimed=1.0))
    assert (
        r["verdict"] == UNVERIFIABLE
        and "fewer than 2" in r["why"]
        and r["n_groups_used"] == 1
        and r["n_groups_dropped"] == 2
    )
    none = one(tmp_path, {"A": [1.0], "B": [4.0]}, rel("c", claimed=1.0))
    assert none["verdict"] == UNVERIFIABLE and none["n_groups_used"] == 0


def test_two_usable_groups_have_the_chi_square_interval_but_no_bootstrap(tmp_path):
    groups = {"A": [1.0, 2.0, 4.0], "B": [3.0, 3.5, 5.5]}
    # The chi-square interval decides below 35 groups, so there is a verdict.
    r = one(tmp_path, groups, rel("c", rng=[0.0, 100.0]))
    assert (
        r["verdict"] == AGREES
        and r["interval"] == "chi2"
        and r["ci_bootstrap_lo"] is None
        and "not available" in r["why"]
    )
    assert r["ci_chi2_lo"] < r["estimate"] < r["ci_chi2_hi"]
    # The bootstrap needs three groups.
    b = one(tmp_path, groups, rel("c", rng=[0.0, 100.0], extra='interval = "bootstrap"\n'))
    assert b["verdict"] == UNVERIFIABLE and "fewer than 3 independent units" in b["why"] and "ci_lo" not in b


def test_the_interval_key_chooses_which_interval_decides_and_both_stay_in_the_row(tmp_path):
    groups = draw(8, 3, 1.0, seed=3)
    c = one(tmp_path, groups, rel("c", rng=[0.0, 100.0], extra='interval = "chi2"\n'))
    b = one(tmp_path, groups, rel("c", rng=[0.0, 100.0], extra='interval = "bootstrap"\n'))
    assert c["interval"] == "chi2" and b["interval"] == "bootstrap"
    assert c["interval_source"] == b["interval_source"] == "declared in the claim"
    assert (c["ci_lo"], c["ci_hi"]) == (c["ci_chi2_lo"], c["ci_chi2_hi"]) and (b["ci_lo"], b["ci_hi"]) == (
        b["ci_bootstrap_lo"],
        b["ci_bootstrap_hi"],
    )
    # Both rows have both intervals.
    for r in (c, b):
        assert r["ci_chi2_lo"] == c["ci_chi2_lo"] and r["ci_bootstrap_hi"] == b["ci_bootstrap_hi"]
    # With 8 groups the bootstrap interval is the narrower one, too narrow to be the default.
    assert (b["ci_hi"] - b["ci_lo"]) < (c["ci_hi"] - c["ci_lo"])
    # This claimed range ends between the upper ends of the two intervals, so the choice decides the verdict.
    mid = (b["ci_hi"] + c["ci_hi"]) / 2
    assert one(tmp_path, groups, rel("c", rng=[0.0, mid], extra='interval = "bootstrap"\n'))["verdict"] == AGREES
    assert one(tmp_path, groups, rel("c", rng=[0.0, mid], extra='interval = "chi2"\n'))["verdict"] == UNVERIFIABLE
    bad = one(tmp_path, groups, rel("c", claimed=1.0, extra='interval = "bayes"\n'))
    assert bad["verdict"] == UNVERIFIABLE and "'bayes'" in bad["why"]


def test_the_default_interval_switches_to_the_bootstrap_at_the_cutoff(tmp_path):
    """The limit of 35 groups is our choice, and `docs/pooled_sd.md` says what it rests on."""
    assert POOL_BOOTSTRAP_MIN_GROUPS == 35
    below = one(tmp_path, draw(POOL_BOOTSTRAP_MIN_GROUPS - 1, 3, 1.0, seed=5), rel("c", rng=[0.0, 100.0]))
    at = one(tmp_path, draw(POOL_BOOTSTRAP_MIN_GROUPS, 3, 1.0, seed=5), rel("c", rng=[0.0, 100.0]))
    assert below["interval"] == "chi2" and at["interval"] == "bootstrap"
    assert "at or above 35" in at["interval_source"] and "below 35" in below["interval_source"]


def test_pooled_se_replicate_mean_key(tmp_path):
    """Groups of 2 and of 4 runs. The harmonic mean is the default, a claim can ask for the arithmetic one, and the
    row says which it was."""
    groups = {f"L{i}": ([1.0 + i, 2.5 + i] if i % 2 else [1.0 + i, 2.0 + i, 3.5 + i, 3.0 + i]) for i in range(6)}
    h = one(tmp_path, groups, rel("c", "pooled_se", rng=[0.0, 100.0]))
    a = one(tmp_path, groups, rel("c", "pooled_se", rng=[0.0, 100.0], extra='replicate_mean = "arithmetic"\n'))
    assert h["replicate_mean"] == "harmonic" and a["replicate_mean"] == "arithmetic"
    assert h["pooled_sd"] == pytest.approx(a["pooled_sd"], abs=1e-5)
    assert h["effective_replicates"] == pytest.approx(8 / 3, abs=1e-5) and a["effective_replicates"] == pytest.approx(
        3.0
    )
    assert h["estimate"] == pytest.approx(h["pooled_sd"] / math.sqrt(8 / 3), abs=2e-6) and a[
        "estimate"
    ] == pytest.approx(a["pooled_sd"] / math.sqrt(3), abs=2e-6)
    assert h["estimate"] > a["estimate"]
    bad = one(tmp_path, groups, rel("c", "pooled_se", claimed=1.0, extra='replicate_mean = "median"\n'))
    assert bad["verdict"] == UNVERIFIABLE and "'median'" in bad["why"]


def test_a_missing_group_column_is_named(tmp_path):
    r = one(tmp_path, draw(4, 3, 1.0, seed=1), rel("c", claimed=1.0, group="batch", unit="batch"))
    assert r["verdict"] == UNVERIFIABLE and "'batch'" in r["why"] and "not a column" in r["why"]


def test_group_is_required_and_must_be_the_resampling_unit(tmp_path):
    groups = draw(5, 3, 1.0, seed=1)
    nog = one(tmp_path, groups, rel("c", claimed=1.0, group=None, unit="ligand"))
    assert nog["verdict"] == UNVERIFIABLE and "group" in nog["why"]
    other = one(tmp_path, groups, rel("c", claimed=1.0, group="ligand", unit="ts"))
    assert other["verdict"] == UNVERIFIABLE and "'ligand'" in other["why"] and "'ts'" in other["why"]
    # Without a resampling unit, the group is the unit.
    implied = one(tmp_path, groups, rel("c", claimed=1.0, unit=None))
    assert implied["resampling_unit"] == "ligand" and implied["verdict"] == AGREES and "ci_lo" in implied


def test_x_must_equal_y(tmp_path):
    ctx = rel("c", claimed=1.0).replace('x = "d.dg"', 'x = "d.ts"')
    r = one(tmp_path, draw(5, 3, 1.0, seed=1), ctx)
    assert r["verdict"] == UNVERIFIABLE and "one-column" in r["why"]


def test_a_non_finite_value_makes_the_claim_unverifiable_naming_the_count_and_groups(tmp_path):
    """An infinite value, or one that is no number, stands for a run that failed. Leaving it out would hide that, so
    the claim stays undecided, and the reason says how many there are and in which groups."""
    groups = draw(5, 3, 1.0, seed=7)
    for method in ("pooled_sd", "pooled_se", "pool_check"):
        r = one(tmp_path, groups, rel("c", method, claimed=1.0), extra_rows=["L00,nan,2", "L02,inf,2", "L02,-inf,2"])
        assert (
            r["verdict"] == UNVERIFIABLE and "estimate" not in r and r["n_nonfinite"] == 3 and r["n_not_a_number"] == 0
        )
        assert (
            "3 non-finite" in r["why"]
            and "L00 (1)" in r["why"]
            and "L02 (2)" in r["why"]
            and "failed cell" in r["why"]
        )
    blank = one(tmp_path, groups, rel("c", claimed=1.0), extra_rows=["L01,,2"])
    assert (
        blank["verdict"] == UNVERIFIABLE
        and blank["n_not_a_number"] == 1
        and "blank or not a number" in blank["why"]
        and "L01 (1)" in blank["why"]
    )
    clean = one(tmp_path, groups, rel("c", rng=[0.0, 100.0]))
    assert clean["verdict"] == AGREES and clean["n_nonfinite"] == 0


def test_rows_without_a_group_label_refuse_every_pooled_claim(tmp_path):
    for method in ("pooled_sd", "pooled_se", "pool_check"):
        r = one(tmp_path, draw(5, 3, 1.0, seed=7), rel("c", method, claimed=1.0), extra_rows=[",3.3,2", ",4.4,2"])
        assert (
            r["verdict"] == UNVERIFIABLE
            and "2 of 17 usable row(s) have no 'ligand' label" in r["why"]
            and "estimate" not in r
        ), r["why"]
    r = one(tmp_path, draw(5, 3, 1.0, seed=7), rel("c", claimed=1.0), extra_rows=[",nan,2"])
    assert r["verdict"] == UNVERIFIABLE and "1 non-finite" in r["why"] and "(no group) (1)" in r["why"], r["why"]


def test_kind_must_be_value(tmp_path):
    bad = rel("c", claimed=1.0).replace('kind = "value"', 'kind = "correlation"')
    r = one(tmp_path, draw(5, 3, 1.0, seed=1), bad)
    assert r["verdict"] == UNVERIFIABLE and "computes a value" in r["why"]


WORKED = {
    "L1": [10.2, 10.9, 10.5],
    "L2": [-3.1, -2.6, -2.9],
    "L3": [4.0, 4.8, 4.3],
    "L4": [7.7, 7.9, 8.4],
    "L5": [1.2, 0.6, 1.0],
    "L6": [-6.0, -5.5, -6.2],
}


def test_the_worked_example_in_the_docs_is_reproduced(tmp_path):
    """Six ligands with three runs each, the worked example of `docs/pooled_sd.md`. The bootstrap has a fixed seed,
    so its interval is the same every time."""
    r = one(tmp_path, WORKED, rel("c", rng=[0.0, 1.0]))
    assert r["verdict"] == AGREES and r["interval"] == "chi2"  # 6 groups: the chi-square interval decides by default
    assert r["estimate"] == pytest.approx(0.342377, abs=1e-6)
    assert (r["ci_bootstrap_lo"], r["ci_bootstrap_hi"]) == (
        pytest.approx(0.305505, abs=2e-6),
        pytest.approx(0.375648, abs=2e-6),
    )
    assert (r["ci_chi2_lo"], r["ci_chi2_hi"]) == (pytest.approx(0.245514, abs=2e-6), pytest.approx(0.565174, abs=2e-6))
    assert (r["ci_lo"], r["ci_hi"]) == (r["ci_chi2_lo"], r["ci_chi2_hi"])
    assert r["df"] == 12 and r["n_units"] == 6 and r["df_satterthwaite"] == pytest.approx(11.19, abs=0.01)
    assert sorted(r["group_sd"].values()) == pytest.approx(
        [0.251661, 0.305505, 0.351188, 0.360555, 0.360555, 0.404145], abs=1e-6
    )
    assert r["sd_ratio_max_min"] == pytest.approx(1.61, abs=0.005)
    assert r["brown_forsythe"]["p_value"] == pytest.approx(0.995, abs=0.001)
    fm = r["pool_criteria"]["fmax"]
    assert (
        fm["variance_ratio"] == pytest.approx(2.58, abs=0.01)
        and fm["threshold"] == pytest.approx(266.18, rel=1e-3)
        and fm["k"] == 6
    )
    assert r["pool_justified"] is True and r["pool_unchecked"] == ["protocol"]
    # The document also tries a range of [0, 0.5]. Only the bootstrap interval lies inside it.
    assert r["ci_bootstrap_hi"] < 0.5 < r["ci_chi2_hi"]
    assert one(tmp_path, WORKED, rel("c", rng=[0.0, 0.5]))["verdict"] == UNVERIFIABLE
    assert one(tmp_path, WORKED, rel("c", rng=[0.0, 0.5], extra='interval = "bootstrap"\n'))["verdict"] == AGREES


# ---------------------------------------- the three cases of docs/pooled_sd.md
# Made-up numbers with fixed seeds. The document quotes the results.

SD_8 = [0.10 + 0.20 * i / 7 for i in range(8)]  # true run-to-run sds, 0.10 to 0.30 kcal/mol


def example_a():
    """(a) 8 ligands, 3 runs each, true sds 0.10 to 0.30, one time step (2 fs)."""
    d = draw(8, 3, SD_8, seed=11)
    return d, {g: 2 for g in d}


def example_b():
    """(b) 8 ligands, 2 runs each, the same sds, one time step."""
    d = draw(8, 2, SD_8, seed=12)
    return d, {g: 2 for g in d}


def example_c():
    """(c) 8 ligands, 3 runs each: four at 2 fs (true sds 0.10 to 0.20) and four at 4 fs (0.40 to 0.60)."""
    d = draw(8, 3, [0.10, 0.13, 0.16, 0.20, 0.40, 0.48, 0.55, 0.60], seed=21)
    return d, {g: (2 if i < 4 else 4) for i, g in enumerate(d)}


PROTO = 'protocol = "ts"\n'


def test_example_a_all_three_criteria_computed_and_passing(tmp_path):
    d, proto = example_a()
    r = one(tmp_path, d, rel("c", rng=[0.0, 0.5], extra=PROTO), protocol=proto)
    assert r["pool_justified"] is True and r["pool_unchecked"] == [] and r["pool_failed"] == []
    assert {n: c["result"] for n, c in r["pool_criteria"].items()} == {
        "fmax": "pass",
        "bf": "pass",
        "protocol": "pass",
    }
    assert r["estimate"] == pytest.approx(0.144906, abs=1e-6) and r["df"] == 16 and r["interval"] == "chi2"
    assert (r["ci_chi2_lo"], r["ci_chi2_hi"]) == (pytest.approx(0.107921, abs=2e-6), pytest.approx(0.220536, abs=2e-6))
    assert (r["ci_bootstrap_lo"], r["ci_bootstrap_hi"]) == (
        pytest.approx(0.081612, abs=2e-6),
        pytest.approx(0.201484, abs=2e-6),
    )
    assert r["brown_forsythe"]["p_value"] == pytest.approx(0.698, abs=0.001)
    fm = r["pool_criteria"]["fmax"]
    assert fm["variance_ratio"] == pytest.approx(36.43, abs=0.01) and fm["threshold"] == pytest.approx(
        403.08, rel=1e-3
    )
    # With 3 runs the measured sds differ sixfold, although the true ones differ only threefold.
    assert r["sd_ratio_max_min"] == pytest.approx(6.04, abs=0.01)
    assert r["verdict"] == AGREES


def test_example_b_two_runs_brown_forsythe_not_computable(tmp_path):
    d, proto = example_b()
    r = one(tmp_path, d, rel("c", rng=[0.0, 1.0], extra=PROTO), protocol=proto)
    assert (
        r["pool_criteria"]["bf"]["result"] == "not_computed"
        and "within-group spread" in r["pool_criteria"]["bf"]["reason"]
    )
    assert r["pool_criteria"]["fmax"]["result"] == "pass" and r["pool_criteria"]["fmax"]["informative"] is False
    assert r["pool_criteria"]["protocol"]["result"] == "pass"
    # True means here that nothing failed, and not that everything could be tested.
    assert r["pool_justified"] is True and r["pool_unchecked"] == ["bf"]
    # For 8 groups of two runs even sds that differ 215 times are within the bound.
    assert r["pool_criteria"]["fmax"]["threshold"] == pytest.approx(46271.1, rel=1e-3)
    assert r["df"] == 8 and r["estimate"] == pytest.approx(0.12621, abs=1e-5)
    assert (r["ci_chi2_lo"], r["ci_chi2_hi"]) == (pytest.approx(0.085249, abs=2e-6), pytest.approx(0.241789, abs=2e-6))


def test_example_c_mixed_time_steps_fail_the_protocol_criterion_and_pool_within_each(tmp_path):
    d, proto = example_c()
    r = one(tmp_path, d, rel("c", rng=[0.0, 0.5], extra=PROTO), protocol=proto)
    assert r["pool_justified"] is False and r["pool_failed"] == ["protocol"]
    assert r["pool_criteria"]["protocol"]["distinct_values"] == ["2", "4"]
    # The numbers alone do not show that two time steps are mixed.
    assert r["pool_criteria"]["fmax"]["result"] == "pass" and r["pool_criteria"]["bf"]["result"] == "pass"
    assert r["estimate"] == pytest.approx(0.464595, abs=1e-6) and r["df"] == 16
    # The ligands of each time step can be pooled among themselves.
    names = list(d)
    for steps, sub, est, lo, hi in (
        (2, names[:4], 0.110064, 0.074344, 0.210858),
        (4, names[4:], 0.647752, 0.437529, 1.240944),
    ):
        s = one(
            fresh(tmp_path, f"fs{steps}"),
            {g: d[g] for g in sub},
            rel("c", rng=[0.0, 2.0], extra=PROTO),
            protocol={g: proto[g] for g in sub},
        )
        assert s["pool_justified"] is True and s["df"] == 8
        assert s["estimate"] == pytest.approx(est, abs=1e-6)
        assert (s["ci_chi2_lo"], s["ci_chi2_hi"]) == (pytest.approx(lo, abs=2e-6), pytest.approx(hi, abs=2e-6))


def test_brown_forsythe_does_not_take_a_rounding_error_for_scatter():
    """In each group all four values lie equally far from the median, but as floats some of these distances differ in
    the last digit. Taken for scatter, that would give a p of practically 0."""
    bf = brown_forsythe([[0.1, 0.1, 0.4, 0.4], [1.1, 1.1, 2.3, 2.3], [0.3, 0.3, 0.9, 0.9]])
    assert bf["n_groups"] == 3 and "p_value" not in bf and "all equal in each group" in bf["not_computed"]


# ---------------------------------------- pool_check: "pooling is justified" as a claim


def check_rel(rid="PC", claimed=1, extra="", **kw) -> str:
    return rel(rid, "pool_check", claimed=claimed, extra=extra, **kw)


def test_pool_check_agrees_for_a_known_good_case(tmp_path):
    d, proto = example_a()
    r = one(tmp_path, d, check_rel(extra=PROTO), rid="PC", protocol=proto)
    assert r["verdict"] == AGREES and r["estimate"] == 1.0 and r["claimed"] == 1.0
    assert "confirmed by fmax, bf" in r["why"] and r["pool_justified"] is True and r["pool_unchecked"] == []
    assert "ci_lo" not in r and r["p_value"] is None and r["r_squared"] is None and r["n_units"] == 8
    for _n, c in r["pool_criteria"].items():  # each test passes and says where its threshold comes from
        assert c["result"] == "pass" and c["source"]
    assert r["pool_criteria"]["fmax"]["threshold"] > r["pool_criteria"]["fmax"]["variance_ratio"]
    assert r["pool_criteria"]["bf"]["threshold"] == 0.10 and "our choice" in r["pool_criteria"]["bf"]["source"]


def test_pool_check_is_refuted_by_a_mixed_protocol_naming_the_values(tmp_path):
    d, proto = example_c()
    r = one(tmp_path, d, check_rel(extra=PROTO), protocol=proto)
    assert r["verdict"] == REFUTED and r["estimate"] == 0.0 and r["pool_failed"] == ["protocol"]
    assert "protocol: 2 distinct values ['2', '4']" in r["why"] and "NOT justified" in r["why"]


def test_pool_check_is_refuted_by_wildly_unequal_variances_naming_both_numbers(tmp_path):
    d = draw(6, 6, [0.2, 0.4, 1.0, 2.0, 4.0, 8.0], seed=1)
    r = one(tmp_path, d, check_rel())
    assert r["verdict"] == REFUTED and r["estimate"] == 0.0 and set(r["pool_failed"]) == {"fmax", "bf"}
    assert (
        "fmax: variance ratio" in r["why"]
        and "exceeds the F-max bound" in r["why"]
        and "bf: Brown-Forsythe p = " in r["why"]
    )
    assert (
        r["brown_forsythe"]["p_value"] < 0.05
        and r["pool_criteria"]["fmax"]["variance_ratio"] > r["pool_criteria"]["fmax"]["threshold"]
    )


def test_pool_check_with_two_runs_per_group_cannot_be_confirmed_only_refuted(tmp_path):
    d, proto = example_b()
    r = one(tmp_path, d, check_rel(extra=PROTO), protocol=proto)
    assert r["verdict"] == UNVERIFIABLE and r["estimate"] == 1.0
    assert "refuted here but not confirmed" in r["why"] and "bf" in r["pool_unchecked"]
    # With two time steps the same groups are refuted.
    mixed = one(
        fresh(tmp_path, "m"), d, check_rel(extra=PROTO), protocol={g: (2 if i < 4 else 4) for i, g in enumerate(d)}
    )
    assert mixed["verdict"] == REFUTED and mixed["pool_failed"] == ["protocol"]
    # Sds that differ 30 times are nothing unusual with two runs each, so the claim stays undecided.
    mild = {f"L{i}": [0.0, s] for i, s in enumerate([0.1, 0.2, 0.5, 1.0, 2.0, 3.0])}
    w = one(fresh(tmp_path, "w"), mild, check_rel())
    assert (
        w["verdict"] == UNVERIFIABLE
        and w["pool_criteria"]["fmax"]["informative"] is False
        and w["pool_criteria"]["fmax"]["result"] == "pass"
    )
    # Sds that differ 500 times are too much even then.
    wild = {f"L{i}": [0.0, s] for i, s in enumerate([0.01, 0.02, 0.05, 0.1, 1.0, 5.0])}
    x = one(fresh(tmp_path, "x"), wild, check_rel())
    assert x["verdict"] == REFUTED and x["pool_failed"] == ["fmax"]


def test_pool_check_without_a_protocol_column_confirms_and_lists_it_unchecked(tmp_path):
    d, _ = example_a()
    r = one(tmp_path, d, check_rel())
    assert r["verdict"] == AGREES and r["pool_unchecked"] == ["protocol"] and "not computed: protocol" in r["why"]


def test_pool_check_with_nothing_computable_is_unverifiable_and_has_no_estimate(tmp_path):
    r = one(tmp_path, {f"L{i}": [1.5, 1.5, 1.5] for i in range(4)}, check_rel())
    assert r["verdict"] == UNVERIFIABLE and "estimate" not in r and "no criterion could be computed" in r["why"]


def test_pool_check_refusals(tmp_path):
    """The claim is that the groups may be pooled, so the only value it can have is `claimed = 1`."""
    d, _ = example_a()
    assert "claimed = 0" in one(tmp_path, d, check_rel(claimed=0))["why"]
    assert one(tmp_path, d, check_rel(claimed=0))["verdict"] == UNVERIFIABLE
    rr = rel("PC", "pool_check", rng=[0, 1])
    assert one(tmp_path, d, rr)["verdict"] == UNVERIFIABLE and "claimed_range" in one(tmp_path, d, rr)["why"]
    assert one(tmp_path, d, check_rel(group=None, unit="ligand"))["verdict"] == UNVERIFIABLE
    assert one(tmp_path, d, check_rel(group="batch", unit="batch"))["verdict"] == UNVERIFIABLE
    one_group = one(tmp_path, {"A": [1.0, 2.0, 4.0], "B": [3.0]}, check_rel())
    assert one_group["verdict"] == UNVERIFIABLE and "fewer than 2" in one_group["why"]


def test_pool_check_outcome_function_both_ways():
    ok = {
        "fmax": {"result": "pass", "informative": True},
        "bf": {"result": "not_computed"},
        "protocol": {"result": "not_computed"},
    }
    assert pool_check_outcome(ok)[:2] == (AGREES, 1.0)
    weak = {
        "fmax": {"result": "pass", "informative": False},
        "bf": {"result": "not_computed"},
        "protocol": {"result": "pass"},
    }
    assert pool_check_outcome(weak)[:2] == (UNVERIFIABLE, 1.0)
    bad = {
        "fmax": {"result": "fail", "variance_ratio": None, "threshold": 5.0, "k": 4, "df_used": 2},
        "bf": {"result": "not_computed"},
        "protocol": {"result": "not_computed"},
    }
    v, est, why = pool_check_outcome(bad)
    assert (v, est) == (REFUTED, 0.0) and "infinite (smallest group sd is 0)" in why
    assert pool_check_outcome({n: {"result": "not_computed"} for n in ("fmax", "bf", "protocol")}) == (
        UNVERIFIABLE,
        None,
        "no criterion could be computed (not computed: fmax, bf, protocol)",
    )


def test_a_pooled_claim_shows_its_linked_check_and_keeps_its_own_verdict(tmp_path):
    """The verdict of the check stands beside the estimate and does not change it."""
    d, proto = example_c()
    # The pooled claim stands before its check in the file, and still finds it.
    both = rel("SD", "pooled_sd", rng=[0.0, 1.0], extra=PROTO + 'pool_check = "PC"\n') + check_rel(extra=PROTO)
    project(tmp_path, d, both, protocol=proto)
    rows = {r["id"]: r for r in check(tmp_path)["relationships"]}
    sd, pc = rows["SD"], rows["PC"]
    assert sd["verdict"] == AGREES and pc["verdict"] == REFUTED  # both verdicts, side by side
    assert sd["pool_check_verdict"] == REFUTED and sd["pool_check_same_data"] is True and sd["pool_check"] == "PC"
    assert "Pooling check 'PC': REFUTED" in sd["why"] and "does not change its verdict" in sd["why"]
    assert sd["pool_justified"] is False  # and the row says so by itself too
    alone = one(
        fresh(tmp_path, "alone"), d, rel("SD", "pooled_sd", rng=[0.0, 1.0], extra=PROTO), rid="SD", protocol=proto
    )
    assert (
        alone["verdict"] == sd["verdict"]
        and (alone["ci_lo"], alone["ci_hi"]) == (sd["ci_lo"], sd["ci_hi"])
        and "pool_check_verdict" not in alone
    )


def test_a_link_to_a_missing_or_wrong_claim_is_said_not_silently_dropped(tmp_path):
    d, _proto = example_a()
    miss = one(tmp_path, d, rel("SD", "pooled_sd", rng=[0.0, 1.0], extra='pool_check = "NOPE"\n'), rid="SD")
    assert (
        miss["verdict"] == AGREES
        and miss["pool_check_verdict"] is None
        and "no pool_check claim with that id" in miss["why"]
    )
    wrong = one(
        fresh(tmp_path, "w"),
        d,
        rel("SD", "pooled_sd", rng=[0.0, 1.0], extra='pool_check = "OTHER"\n') + rel("OTHER", "pooled_se", rng=[0, 1]),
        rid="SD",
    )
    assert wrong["pool_check_verdict"] is None and "not pool_check" in wrong["why"]
    other_col = one(
        fresh(tmp_path, "o"),
        d,
        rel("SD", "pooled_sd", rng=[0.0, 1.0], extra='pool_check = "PC"\n') + check_rel(y="ts"),
        rid="SD",
    )
    assert other_col["pool_check_same_data"] is False and "reads a different column or group" in other_col["why"]
    mistaken = one(
        fresh(tmp_path, "m"),
        d,
        rel("SD", "pooled_sd", rng=[0.0, 1.0], extra='pool_check = "PC"\n') + check_rel(claimed=0),
        rid="SD",
    )
    assert mistaken["pool_check_same_data"] is None and "a different column" not in mistaken["why"]


def test_default_figures_draw_a_pool_check_claim(tmp_path):
    pytest.importorskip("matplotlib")
    from claimcheck import figures
    from claimcheck.relate import main

    d, proto = example_c()
    root = project(
        tmp_path,
        d,
        check_rel(extra=PROTO) + rel("SD", "pooled_sd", rng=[0.0, 1.0], extra=PROTO + 'pool_check = "PC"\n'),
        protocol=proto,
    )
    assert main([str(root)]) == 0
    index = figures.build(root, root / "figures" / "claims")
    assert (
        sorted(i["id"] for i in index) == ["PC", "SD"]
        and (root / "figures" / "claims" / "PC.png").stat().st_size > 5000
    )


# ---------------------------------------- which of the two intervals is right more often


def _coverage(n_groups: int, n_rep: int, n_draw: int, seed: int, tails: str) -> tuple[float, float]:
    """How often the chi-square interval and the bootstrap interval contain the true sd of 1.7.

    With `tails` "normal" the runs are normally distributed. With "t5" they follow Student's t with 5 degrees of
    freedom, which has more outliers, scaled to the same sd.
    """
    rng = random.Random(seed)
    scale = 1.7 / math.sqrt(5.0 / 3.0)

    def draw_one() -> float:
        if tails == "normal":
            return rng.gauss(0.0, 1.7)
        return scale * rng.gauss(0.0, 1.0) / math.sqrt(rng.gammavariate(2.5, 2.0) / 5.0)  # t5 = z / sqrt(chi2_5 / 5)

    hit_c = hit_b = 0
    for _ in range(n_draw):
        pairs = []
        for _g in range(n_groups):
            v = [draw_one() for _ in range(n_rep)]
            m = sum(v) / n_rep
            pairs.append((float(n_rep - 1), sum((x - m) ** 2 for x in v)))
        sd = _pooled_sd([p[0] for p in pairs], [p[1] for p in pairs])
        lo, hi = pooled_chi2_interval(sd, int(sum(p[0] for p in pairs)))
        hit_c += lo <= 1.7 <= hi
        ci = bootstrap_ci(pairs, None, estimate=_pooled_sd)
        hit_b += ci is not None and ci[0] <= 1.7 <= ci[1]
    return hit_c / n_draw, hit_b / n_draw


def test_interval_coverage_with_normal_and_heavy_tailed_replicates_is_recorded():
    """Student's t stands for run-to-run noise with outliers. `docs/pooled_sd.md` quotes the numbers that
    `pytest -s` prints here."""
    out = {}
    for tails in ("normal", "t5"):
        for ng in (8, 40):
            out[(tails, ng)] = _coverage(ng, 3, 300 if ng == 8 else 150, seed=31, tails=tails)
            print(
                f"coverage of the true pooled sd, {ng} groups of 3, {tails} replicates: chi-square {out[(tails, ng)][0]:.3f}, bootstrap {out[(tails, ng)][1]:.3f}"
            )
    for v in out.values():
        assert all(0.5 < c <= 1.0 for c in v)
    # With 8 groups the chi-square interval comes closer to 95% than the bootstrap, so it is the default there.
    assert abs(out[("normal", 8)][0] - 0.95) < abs(out[("normal", 8)][1] - 0.95)
    # With outliers it is still right more often.
    assert out[("t5", 8)][0] > out[("t5", 8)][1]


def test_methods_are_registered():
    assert (
        ESTIMATORS["pooled_sd"][1] == "value"
        and ESTIMATORS["pooled_se"][1] == "value"
        and ESTIMATORS["pool_check"][1] == "value"
    )


def test_default_figures_draw_a_pooled_claim(tmp_path):
    """Every claim gets a figure, so a pooled claim must not stop that step."""
    pytest.importorskip("matplotlib")
    import json

    from claimcheck import figures
    from claimcheck.relate import main

    root = project(tmp_path, draw(6, 3, 1.0, seed=9), rel("c", claimed=1.0))
    assert main([str(root)]) == 0
    index = figures.build(root, root / "figures" / "claims")
    assert [i["id"] for i in index] == ["c"] and (root / "figures" / "claims" / "c.png").stat().st_size > 5000
    assert json.loads((root / "results" / "claims.json").read_text())["relationships"][0]["pool_justified"] in (
        True,
        False,
    )
