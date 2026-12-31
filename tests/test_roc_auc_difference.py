"""Does one score find the actives better than another? The difference of two ROC AUCs on the same rows.

The ROC AUC is the chance that a random active scores higher than a random decoy. A score against its own copy
has to give 0 with an interval of width 0. This shows that a resample takes a row with both of its scores: if
the two were resampled separately, the interval would be wide. The p value asks whether the two scores could
trade places, and not whether either of them finds the actives.
"""

import itertools
import math
import random
from pathlib import Path

import pytest

from claimcheck.relate import (
    ESTIMATORS,
    bootstrap_ci,
    check,
    mid_ranks,
    paired_swap_p,
    roc_auc,
    roc_auc_difference,
)
from claimcheck.scrutiny import METHOD_RANGE

LABELS = [1, 1, 1, 0, 0, 0]
PERFECT = [9.0, 8.0, 7.0, 3.0, 2.0, 1.0]
INVERTED = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0]


def packed(a: list[float], b: list[float]) -> list[tuple[float, float]]:
    return list(zip(a, b, strict=True))


# --- the difference itself ----------------------------------------------------------------------


def test_a_column_against_itself_is_exactly_zero():
    """This is 0 to the last digit, because the two AUCs are the same number."""
    assert roc_auc_difference(LABELS, packed(PERFECT, PERFECT)) == 0.0
    noisy = [0.3, 0.9, 0.1, 0.9, 0.4, 0.2]
    assert roc_auc_difference(LABELS, packed(noisy, noisy)) == 0.0


def test_a_perfect_ranking_against_an_inverted_one_is_the_maximum():
    assert roc_auc_difference(LABELS, packed(PERFECT, INVERTED)) == pytest.approx(1.0)
    assert roc_auc_difference(LABELS, packed(INVERTED, PERFECT)) == pytest.approx(-1.0)


def test_a_mirror_is_exactly_two_auc_minus_one():
    """AUC(-y) = 1 - AUC(y), so the difference against a negated column is 2 * AUC - 1 whatever the column is."""
    rng = random.Random(3)
    labels = [1] * 20 + [0] * 80
    for _ in range(5):
        y = [rng.random() + (0.4 if lab else 0.0) for lab in labels]
        auc = roc_auc(labels, y)
        assert roc_auc_difference(labels, packed(y, [-v for v in y])) == pytest.approx(2 * auc - 1, abs=1e-12)


def test_it_is_antisymmetric_exactly():
    rng = random.Random(5)
    labels = [1] * 10 + [0] * 40
    a = [rng.random() + (0.3 if lab else 0.0) for lab in labels]
    b = [rng.random() for _ in labels]
    assert roc_auc_difference(labels, packed(a, b)) == -roc_auc_difference(labels, packed(b, a))


def test_a_perfect_ranking_against_a_random_one_is_near_a_half():
    """A perfect score has an AUC of 1.0, and a random one has about 0.5."""
    rng = random.Random(7)
    labels = [1] * 30 + [0] * 270
    perfect = [1.0 if lab else 0.0 for lab in labels]
    noise = [rng.random() for _ in labels]
    d = roc_auc_difference(labels, packed(perfect, noise))
    assert 0.38 < d < 0.62
    assert roc_auc(labels, perfect) == pytest.approx(1.0)


def test_one_discordant_pair_moves_it_by_one_pair():
    """3 actives and 3 decoys make 9 pairs, and one of them is in the wrong order."""
    one_swap = [9.0, 8.0, 2.5, 3.0, 2.0, 1.0]
    assert roc_auc_difference(LABELS, packed(PERFECT, one_swap)) == pytest.approx(1 / 9)


def test_degenerate_inputs_return_none_not_zero():
    """A table that lost all its actives must not look like two scores that are equally good."""
    assert roc_auc_difference([1, 1, 1], packed([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])) is None  # no negatives
    assert roc_auc_difference([0, 0, 0], packed([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])) is None  # no positives
    assert roc_auc_difference([], []) is None
    assert roc_auc_difference([1, 0], [(1.0, 2.0)]) is None  # ragged
    assert roc_auc_difference(LABELS, PERFECT) is None  # one score where there should be two


def test_it_is_registered_as_a_correlation_method_and_scrutiny_knows_its_range():
    fn, kind = ESTIMATORS["roc_auc_difference"]
    assert fn is roc_auc_difference and kind == "correlation"
    assert METHOD_RANGE["roc_auc_difference"] == (-1.0, 1.0)


# --- both scores of a row stay together ---------------------------------------------------------


def test_the_bootstrap_interval_on_identical_columns_has_zero_width():
    """If the two scores were resampled separately, this interval would be wide."""
    rng = random.Random(13)
    labels = [1 if i % 10 == 0 else 0 for i in range(200)]
    y = [rng.random() + (0.5 if lab else 0.0) for lab in labels]
    units = [f"u{i // 4}" for i in range(200)]
    lo, hi, n = bootstrap_ci(packed(labels, packed(y, y)), units, estimate=roc_auc_difference)
    assert (lo, hi) == (0.0, 0.0) and n == 50


def test_the_paired_interval_is_narrower_than_either_separate_one():
    """The two scores rank the compounds nearly alike. Most of the uncertainty of each AUC comes from the choice of
    the compounds, which both share, and it cancels in the difference."""
    rng = random.Random(17)
    labels = [1 if i % 8 == 0 else 0 for i in range(240)]
    a = [rng.random() + (0.6 if lab else 0.0) for lab in labels]
    b = [v + 0.02 * rng.random() for v in a]  # nearly the same order
    units = [f"u{i // 3}" for i in range(240)]
    wa = next(hi - lo for lo, hi, _ in [bootstrap_ci(packed(labels, a), units, estimate=roc_auc)])
    wb = next(hi - lo for lo, hi, _ in [bootstrap_ci(packed(labels, b), units, estimate=roc_auc)])
    lo, hi, _ = bootstrap_ci(packed(labels, packed(a, b)), units, estimate=roc_auc_difference)
    assert 0.0 < (hi - lo) < min(wa, wb) / 10
    assert lo <= 0.0 <= hi


def test_mid_ranks_do_not_change_an_auc():
    """`paired_swap_p` swaps the scores of two columns, so it puts both on one scale first, which is their ranks. This
    must not change an AUC, with ties or without."""
    rng = random.Random(19)
    labels = [1 if i % 5 == 0 else 0 for i in range(100)]
    for scores in (
        [rng.random() for _ in labels],
        [float(rng.randint(0, 4)) for _ in labels],  # heavily tied
        [7.0] * 100,
    ):
        assert roc_auc(labels, mid_ranks(scores)) == roc_auc(labels, scores)
    assert mid_ranks([5.0, 1.0, 5.0, 3.0]) == [3.5, 1.0, 3.5, 2.0]


# --- the p value --------------------------------------------------------------------------------


def test_two_identical_columns_give_the_largest_possible_p():
    """Two equal scores cannot be told apart, however good they are. The p asks whether they differ, and not
    whether they find the actives."""
    rng = random.Random(23)
    labels = [1 if i % 6 == 0 else 0 for i in range(120)]
    y = [rng.random() + (0.9 if lab else 0.0) for lab in labels]  # a strong scorer
    units = [f"u{i // 2}" for i in range(120)]
    assert roc_auc(labels, y) > 0.8
    p, floor = paired_swap_p(packed(labels, packed(y, y)), units, n_perm=200)
    assert p == 1.0 and floor == pytest.approx(1 / 201)


def test_a_perfect_column_against_its_mirror_sits_at_the_floor():
    rng = random.Random(29)
    labels = [1 if i % 6 == 0 else 0 for i in range(120)]
    y = [1.0 if lab else 0.0 for lab in labels]
    y = [v + 0.001 * rng.random() for v in y]
    units = [f"u{i // 2}" for i in range(120)]
    p, floor = paired_swap_p(packed(labels, packed(y, [-v for v in y])), units, n_perm=200)
    assert p == pytest.approx(floor)


def test_the_swap_null_is_symmetric_about_zero():
    """If the two scores trade places in every unit, only the sign of the difference changes. So the p measures how
    far a difference is from 0, on both sides."""
    rng = random.Random(31)
    labels = [1 if i % 4 == 0 else 0 for i in range(60)]
    a = [rng.random() + (0.4 if lab else 0.0) for lab in labels]
    b = [rng.random() for _ in labels]
    assert roc_auc_difference(labels, packed(mid_ranks(a), mid_ranks(b))) == pytest.approx(
        -roc_auc_difference(labels, packed(mid_ranks(b), mid_ranks(a))), abs=1e-12
    )


def test_the_p_is_undefined_below_three_units():
    labels = [1, 1, 0, 0, 0, 0]
    pairs = packed(labels, packed(PERFECT, INVERTED))
    assert paired_swap_p(pairs, ["u1", "u1", "u1", "u2", "u2", "u2"], n_perm=50) is None
    assert paired_swap_p(packed([1, 1, 1], [(1.0, 2.0)] * 3), None, n_perm=50) is None  # no negatives


def test_the_p_is_calibrated_under_exchangeable_columns():
    """Two scores that find the actives equally well. A p of 0.05 or less should come up in about 5% of such tables.
    With 120 tables the standard error is 2%, so the limit of 18% is generous. A p that is always 1 never gets to
    0.05, so at least one table has to get there."""
    rng = random.Random(37)
    rejected = 0
    n_sets = 120
    for _ in range(n_sets):
        labels = [1 if i % 5 == 0 else 0 for i in range(80)]
        units = [f"u{i // 2}" for i in range(80)]
        a = [rng.random() + (0.5 if lab else 0.0) for lab in labels]
        b = [rng.random() + (0.5 if lab else 0.0) for lab in labels]
        p, _ = paired_swap_p(packed(labels, packed(a, b)), units, n_perm=200)
        rejected += p <= 0.05
    assert 0 < rejected / n_sets < 0.18


# --- whole claims -------------------------------------------------------------------------------


HEAD = '[project]\nname = "t"\nlicence = "CC0-1.0"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n'
OTHER = '\n[[datasets]]\nid = "e"\norigin = "computed"\nfiles = ["e.csv"]\n'
COLS = ("is_active", "score", "mirror", "copy", "noise", "flat")


def table(n: int = 240, seed: int = 41) -> str:
    """Compounds in units of three, and every sixth one is active. `mirror` is the score with its sign changed,
    `copy` is the same score again, `noise` says nothing about the actives and `flat` is constant."""
    rng = random.Random(seed)
    lines = ["compound,unit," + ",".join(COLS)]
    for i in range(n):
        lab = 1 if i % 6 == 0 else 0
        s = round(rng.random() + (0.7 if lab else 0.0), 6)
        lines.append(f"c{i},u{i // 3},{lab},{s},{-s},{s},{round(rng.random(), 6)},1.0")
    return "\n".join(lines) + "\n"


def project(tmp_path: Path, rels: str, extra_vars: str = "", second_file: bool = False) -> dict:
    (tmp_path / "d.csv").write_text(table())
    if second_file:
        (tmp_path / "e.csv").write_text("compound,other\n" + "\n".join(f"c{i},{i}" for i in range(240)) + "\n")
    vars_ = "".join(f'\n[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n' for c in COLS)
    if second_file:
        vars_ += '\n[[variables]]\ndataset = "e"\nname = "other"\nunit = "1"\n'
    (tmp_path / "context.toml").write_text(HEAD + (OTHER if second_file else "") + vars_ + extra_vars + "\n" + rels)
    return {r["id"]: r for r in check(tmp_path)["relationships"]}


def rel(rid: str, body: str) -> str:
    return (
        f'\n[[relationships]]\nid = "{rid}"\nkind = "correlation"\nmethod = "roc_auc_difference"\n'
        f'resampling_unit = "unit"\n{body}\n'
    )


def test_the_known_answer_agrees_with_a_zero_width_interval(tmp_path):
    row = project(tmp_path, rel("KA", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.copy"\nclaimed = 0.0'))["KA"]
    assert row["verdict"] == "agrees"
    assert (row["estimate"], row["ci_lo"], row["ci_hi"]) == (0.0, 0.0, 0.0)
    assert row["auc_y"] == row["auc_baseline"] > 0.5
    assert row["baseline"] == "d.copy" and row["baseline_unit"] == "1"
    assert row["r_squared"] is None and "not a share of anything" in row["r_squared_note"]
    assert "INTERCHANGEABLE" in row["p_method"] and row["p_value"] == 1.0
    assert "recomputes BOTH AUROCs" in row["interval_source"]
    assert row["n_rows"] == 240 and row["dropped"] == 0 and row["n_units"] == 80 and row["n_actives"] == 40


def test_the_mirror_is_refuted_against_a_claim_of_zero(tmp_path):
    """A score and its negative rank the compounds in opposite order, so they are not equally good."""
    row = project(tmp_path, rel("M", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.mirror"\nclaimed = 0.0'))["M"]
    assert row["verdict"] == "refuted" and row["estimate"] > 0.3
    assert row["estimate"] == pytest.approx(2 * row["auc_y"] - 1, abs=1e-6)


def test_a_claimed_range_straddling_zero_is_unverifiable_and_one_above_it_agrees(tmp_path):
    """`score` is better than `noise`, and the interval of the difference lies above 0. `noise` is as good as a
    constant, and there the interval lies on both sides of 0."""
    out = project(
        tmp_path,
        rel("real", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.noise"\nclaimed_range = [0.0, 1.0]')
        + rel("null", 'x = "d.is_active"\ny = "d.noise"\nbaseline = "d.flat"\nclaimed_range = [0.0, 1.0]'),
    )
    assert out["real"]["verdict"] == "agrees" and out["real"]["ci_lo"] > 0.0
    assert out["null"]["verdict"] == "unverifiable" and out["null"]["ci_lo"] < 0.0 < out["null"]["ci_hi"]
    assert "straddles a bound" in out["null"]["why"]


def test_every_refusal_names_what_is_wrong(tmp_path):
    out = project(
        tmp_path,
        rel("no_baseline", 'x = "d.is_active"\ny = "d.score"\nclaimed = 0.0')
        + rel("absent", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.nonesuch"\nclaimed = 0.0')
        + rel("label_as_score", 'x = "d.is_active"\ny = "d.is_active"\nbaseline = "d.score"\nclaimed = 0.0')
        + rel("other_dataset", 'x = "d.is_active"\ny = "d.score"\nbaseline = "e.other"\nclaimed = 0.0')
        + rel("no_unit", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.compound"\nclaimed = 0.0')
        + (
            '\n[[relationships]]\nid = "wrong_method"\nx = "d.score"\ny = "d.noise"\nkind = "correlation"\n'
            'method = "spearman"\nbaseline = "d.copy"\nclaimed = 0.0\nresampling_unit = "unit"\n'
        ),
        second_file=True,
    )
    assert all(r["verdict"] == "unverifiable" for r in out.values())
    assert "needs `baseline =" in out["no_baseline"]["why"]
    assert "has no column nonesuch" in out["absent"]["why"]
    assert "oracle" in out["label_as_score"]["why"]
    assert "columns of ONE table" in out["other_dataset"]["why"]
    assert "no unit declared for compound" in out["no_unit"]["why"]  # in the file, and not in `context.toml`
    # The message lists the methods that read `baseline`.
    assert "bedroc_difference, roc_auc_difference only" in out["wrong_method"]["why"]
    assert "roc_auc_difference" in out["wrong_method"]["why"]


def test_a_table_with_one_class_is_unverifiable_and_says_so(tmp_path):
    (tmp_path / "d.csv").write_text(
        "compound,unit,is_active,score,copy\n"
        + "\n".join(f"c{i},u{i // 3},0,{i * 0.1},{i * 0.1}" for i in range(30))
        + "\n"
    )
    vars_ = "".join(
        f'\n[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n' for c in ("is_active", "score", "copy")
    )
    (tmp_path / "context.toml").write_text(
        HEAD + vars_ + rel("one_class", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.copy"\nclaimed = 0.0')
    )
    row = {r["id"]: r for r in check(tmp_path)["relationships"]}["one_class"]
    assert (
        row["verdict"] == "unverifiable"
        and "undefined" in row["why"]
        and "every row is labelled the same way" in row["why"]
    )


def test_a_row_missing_the_baseline_is_dropped_from_the_claim_not_from_one_column(tmp_path):
    rows = table().splitlines()
    rows[1] = rows[1].rsplit(",", 3)[0] + ",,0.5,1.0"  # one row with an empty `copy`
    (tmp_path / "d.csv").write_text("\n".join(rows) + "\n")
    vars_ = "".join(f'\n[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n' for c in COLS)
    (tmp_path / "context.toml").write_text(
        HEAD + vars_ + rel("KA", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.copy"\nclaimed = 0.0')
    )
    row = {r["id"]: r for r in check(tmp_path)["relationships"]}["KA"]
    assert (row["n_rows"], row["dropped"]) == (239, 1) and row["estimate"] == 0.0


# --- the figure ---------------------------------------------------------------------------------


def test_the_figure_is_two_roc_curves_and_the_caption_names_every_mark(tmp_path):
    pytest.importorskip("matplotlib")
    from claimcheck import figures

    (tmp_path / "d.csv").write_text(table())
    vars_ = "".join(f'\n[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n' for c in COLS)
    (tmp_path / "context.toml").write_text(
        HEAD + vars_ + rel("G", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.noise"\nclaimed_range = [0.0, 1.0]')
    )
    (tmp_path / "results").mkdir()
    out = check(tmp_path)
    (tmp_path / "results" / "claims.json").write_text(__import__("json").dumps(out))
    index = figures.build(tmp_path, tmp_path / "figures" / "claims")
    assert index[0]["n_points"] == 240 and (tmp_path / index[0]["figure"]).is_file()
    note = (tmp_path / index[0]["commentary"]).read_text()
    assert "false positive rate (1)" in note and "true positive rate (1)" in note
    assert "solid dark line is score" in note and "dashed grey line is noise" in note
    assert "dotted diagonal is chance" in note and "signed area between the two curves" in note
    assert "No error bars are drawn" in note


def test_the_published_metadata_carries_the_third_column(tmp_path):
    """Two claims can compare one score with two different columns. They have the same x and the same y, so without
    the third column a reader would find two numbers with one description. Other claims get no such key."""
    import json as _json

    from claimcheck import croissant

    (tmp_path / "d.csv").write_text(table())
    vars_ = "".join(f'\n[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n' for c in COLS)
    (tmp_path / "context.toml").write_text(
        HEAD
        + vars_
        + rel("vs_noise", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.noise"\nclaimed_range = [0.0, 1.0]')
        + rel("vs_flat", 'x = "d.is_active"\ny = "d.score"\nbaseline = "d.flat"\nclaimed_range = [0.0, 1.0]')
        + (
            '\n[[relationships]]\nid = "plain"\nx = "d.score"\ny = "d.noise"\nkind = "correlation"\n'
            'method = "spearman"\nclaimed_range = [-1.0, 1.0]\nresampling_unit = "unit"\n'
        )
    )
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "claims.json").write_text(_json.dumps(check(tmp_path)))
    emitted = _json.loads(croissant.render(tmp_path))
    claims = [c for c in next(v for k, v in emitted.items() if k.endswith("claims"))]
    diffs = [c for c in claims if c["method"] == "roc_auc_difference"]
    assert sorted(c["baseline"] for c in diffs) == ["d.flat", "d.noise"]
    assert all(c["baselineUnit"] == "1" for c in diffs)
    assert {c["estimate"] for c in diffs} != {diffs[0]["estimate"]} or len(diffs) == 1  # two different numbers
    assert "baseline" not in next(c for c in claims if c["method"] == "spearman")

    rdflib = pytest.importorskip("rdflib")
    from claimcheck import graph as graph_mod

    (tmp_path / "results" / "croissant.json").write_text(_json.dumps(emitted))  # the graph is built from it
    g = graph_mod.build(tmp_path)
    from claimcheck.namespace import NS

    q = f"PREFIX tl: <{NS}> SELECT ?cid ?b WHERE {{ ?rel tl:claimId ?cid ; tl:baseline ?b . }}"
    rows = {str(cid): str(b) for cid, b in g.query(q)}
    assert set(rows) == {"vs_noise", "vs_flat"} and len({*rows.values()}) == 2
    assert isinstance(g, rdflib.Graph)


def test_the_roc_curve_runs_corner_to_corner_and_ties_are_one_step():
    from claimcheck.figures import roc_points

    fx, fy = roc_points(LABELS, PERFECT)
    assert (fx[0], fy[0]) == (0.0, 0.0) and (fx[-1], fy[-1]) == (1.0, 1.0)
    assert fy[1:4] == [1 / 3, 2 / 3, 1.0] and fx[1:4] == [0.0, 0.0, 0.0]  # every active first
    assert all(b >= a for a, b in itertools.pairwise(fx))  # neither rate goes back
    assert all(b >= a for a, b in itertools.pairwise(fy))
    tied = roc_points(LABELS, [1.0] * 6)
    assert tied == ([0.0, 1.0], [0.0, 1.0])  # all tied: one step, the chance diagonal
    assert roc_points([1, 1], [1.0, 2.0]) == ([], [])  # one class: no curve

    # The area under the drawn curve is the ROC AUC, with ties too.
    rng = random.Random(43)
    labels = [1 if i % 7 == 0 else 0 for i in range(140)]
    for scores in ([rng.random() for _ in labels], [float(rng.randint(0, 3)) for _ in labels]):
        fx, fy = roc_points(labels, scores)
        area = math.fsum((fx[i + 1] - fx[i]) * (fy[i] + fy[i + 1]) / 2 for i in range(len(fx) - 1))
        assert area == pytest.approx(roc_auc(labels, scores), abs=1e-12)
