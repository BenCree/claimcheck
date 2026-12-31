"""Every claim gets a figure with the points that its verdict was computed from.

On the canvas are only the data, reference lines, the axis labels, the numbers on the axes and a key. The claim, its
result and the caption are in a text file beside the figure, `<id>.commentary.md`.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from _figproject import text_artists

from claimcheck import figures, relate

REPO = Path(__file__).resolve().parents[1]
TOY = REPO / "examples" / "toy"


def test_commentary_states_the_claim_the_interval_and_the_verdict():
    c = {
        "id": "A1_x",
        "x": "d.a",
        "y": "d.b",
        "method": "spearman",
        "estimate": 0.51,
        "ci_lo": 0.2,
        "ci_hi": 0.7,
        "n_units": 13,
        "resampling_unit": "target",
        "p_value": 0.0018,
        "r_squared": 0.26,
        "claimed": 0.0,
        "verdict": "refuted",
        "ci_level": 0.95,
        "evidence": {"source": "Heavy atoms rank the ligands. A second sentence. A third one that is left out."},
        "n_rows": 350,
        "x_dataset": "d",
        "y_dataset": "d",
        "level": "reference",
    }
    cap = figures.commentary(c, {"d": ["data/d.csv"]}, 350, ["t1"] * 350)
    assert cap.splitlines()[0] == "# A1_x"
    assert "Heavy atoms rank the ligands. A second sentence." in cap and "third" not in cap
    assert "[+0.200, +0.700] over 13 target(s)" in cap and "REFUTED" in cap and "claimed +0.00" in cap
    assert "350 rows" in cap and "data/d.csv" in cap


def test_an_estimate_without_an_interval_gives_the_reason():
    c = {
        "id": "C",
        "x": "d.a",
        "y": "d.b",
        "method": "spearman",
        "estimate": 1.0,
        "ci_lo": None,
        "ci_hi": None,
        "claimed": 1.0,
        "verdict": "unverifiable",
        "why": "one ligand cannot be resampled",
    }
    line = figures.result_line(c)
    assert "no interval" in line and "one ligand cannot be resampled" in line and "n/a, n/a" not in line


def test_an_unmeasured_claim_says_why():
    c = {"id": "B", "x": "d.a", "y": "d.b", "verdict": "unverifiable", "why": "the data has no column b"}
    assert "UNVERIFIABLE: the data has no column b" in figures.commentary(c, {})
    assert "No points could be drawn, so the axes are empty and labelled: the data has no column b." in figures.marks(
        c, {}
    )


@pytest.mark.skipif(not (TOY / "results" / "claims.json").exists(), reason="the toy project has no verdicts")
def test_every_claim_of_the_toy_project_gets_a_figure_with_relates_points(tmp_path):
    proj = tmp_path / "toy"
    shutil.copytree(TOY, proj)
    index = figures.build(proj, proj / "figures" / "claims")
    verdicts = json.loads((proj / "results" / "claims.json").read_text())["relationships"]
    assert [r["id"] for r in index] == [v["id"] for v in verdicts]
    for r, v in zip(index, verdicts, strict=True):
        assert (proj / r["figure"]).stat().st_size > 5000
        if v.get("n_rows") is not None and v.get("estimate") is not None:
            assert r["n_points"] == v["n_rows"], (r, v["n_rows"])


def test_a_refutation_by_a_hair_prints_the_hair():
    """The interval ends at 0.99999, a little below the claim of 1. Rounded, both would read as 1, so the small
    difference is printed."""
    c = {
        "id": "D",
        "method": "pearson",
        "estimate": 0.99995,
        "ci_lo": 0.9999,
        "ci_hi": 0.99999,
        "n_units": 8,
        "claimed": 1.0,
        "verdict": "refuted",
        "why": "claimed 1.0 lies outside the 95% CI",
    }
    line = figures.result_line(c)
    assert "r - claimed = -5.00e-05" in line and "claimed 1.0 lies outside" in line


# ── the layout: the points, two axis lines, the labels, and a key where there is more than one series ──
#
# docs/REFERENCE.md gives the rules under `figures`. Their source, the figure guide of Nature, is quoted in
# claimcheck/figures.py.


def _claim(**extra) -> dict:
    return {
        "id": "L1_look",
        "x": "d.a",
        "y": "d.b",
        "x_unit": "kcal/mol",
        "y_unit": "kcal/mol",
        "method": "pearson",
        "estimate": 0.9,
        "ci_lo": 0.8,
        "ci_hi": 0.95,
        "n_units": 6,
        "resampling_unit": "ligand",
        "claimed": 0.9,
        "verdict": "agrees",
        "n_rows": 12,
        "x_dataset": "d",
        "y_dataset": "d",
        "evidence": {"source": "A long statement that used to be drawn on the canvas."},
    } | extra


PAIRS = [(float(i), float(i) + 0.3 * (-1) ** i) for i in range(12)]
BY_UNIT = [f"L{i // 2}" for i in range(12)]
MANY_PAIRS = [
    (float(i), float(i) + 0.5) for i in range(25)
]  # too many units for a colour each, so there is one colour and no key
FILES = {"d": ["data/d.csv"]}
#: Claims that give different figures. For each: the claim, its points, and the resampling unit of each point.
CASES = {
    "one series": (_claim(), PAIRS, None),
    "coloured by unit": (_claim(), PAIRS, BY_UNIT),
    "many units": (_claim(resampling_unit="row"), MANY_PAIRS, [f"r{i}" for i in range(len(MANY_PAIRS))]),
    "value claim": (_claim(kind="value", method="mean", y="d.a", y_unit="kcal/mol"), PAIRS, BY_UNIT),
    "no points": (_claim(verdict="unverifiable", why="the data has no column b", estimate=None), [], None),
}


def _drawn(claim, pairs, clusters):
    """The figure of one claim, already drawn, because its tick labels do not exist before. The caller closes it."""
    fig = figures.figure(claim, pairs, clusters, "a", "b", FILES)
    fig.canvas.draw()
    return fig


def _look(claim, pairs, clusters) -> dict:
    """What is on the canvas: all text, the lines and their widths, and the sizes."""
    import matplotlib.pyplot as plt

    fig = _drawn(claim, pairs, clusters)
    ax = fig.axes[0]
    drawn_lines = [ln for ln in ax.lines if ln.get_linestyle() not in ("None", "none", "")]
    look = {
        "texts": text_artists(fig),
        "suptitle": fig._suptitle,
        "titles": [ax.get_title(loc=loc) for loc in ("left", "center", "right")],
        "axes_texts": [t.get_text() for t in ax.texts],
        "fig_texts": [t.get_text() for t in fig.texts],
        "n_axes": len(fig.axes),
        "grid": any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines()),
        "legend": ax.get_legend(),
        "xlabel": ax.get_xlabel(),
        "ylabel": ax.get_ylabel(),
        "n_series": len(ax.lines) - len(drawn_lines),
        "n_reference_lines": len(drawn_lines),
        "spines": {s: ax.spines[s].get_visible() for s in ("left", "bottom", "top", "right")},
        "n_minor_ticks": len(ax.xaxis.get_minor_ticks()) + len(ax.yaxis.get_minor_ticks()),
        "line_widths": sorted(
            {ln.get_linewidth() for ln in drawn_lines} | {ax.spines[s].get_linewidth() for s in ("left", "bottom")}
        ),
        "label_pt": ax.xaxis.label.get_fontsize(),
        "tick_pt": {t.get_fontsize() for t in ax.get_xticklabels() if t.get_text()},
        "size_mm": tuple(round(v * 25.4) for v in fig.get_size_inches()),
    }
    plt.close(fig)
    return look


# ── no other words on the canvas ──


@pytest.mark.parametrize("case", list(CASES))
def test_the_only_words_on_a_claim_figure_are_the_axis_labels_the_tick_labels_and_the_key(case):
    """`text_artists` lists any other text. The next test shows that it finds each kind."""
    look = _look(*CASES[case])
    assert look["texts"]["extra"] == [], f"{case}: words on the canvas that the contract does not allow"
    assert look["texts"]["allowed"], f"{case}: the auditor sees no text at all, so the empty list above proves nothing"
    assert look["suptitle"] is None and look["titles"] == ["", "", ""]
    assert look["axes_texts"] == [] and look["fig_texts"] == []  # no annotation, and no caption beneath the axes
    assert look["n_axes"] == 1 and not look["grid"]
    if figures.value_scatter(*CASES[case][:2]):
        # A claim about one column has the values on y and the resampling units on x, here the ligands. The name of a
        # ligand is no quantity, so there is nothing like (kcal/mol) on that axis.
        assert look["xlabel"] == "ligand" and look["ylabel"].endswith("(kcal/mol)")
    else:
        assert look["xlabel"] == "d.a (kcal/mol)" and look["ylabel"].endswith("(kcal/mol)")


@pytest.mark.parametrize("plant", ["caption beneath the axes", "suptitle", "title", "text in the axes", "annotation"])
def test_a_word_put_back_on_the_canvas_is_caught(plant):
    """One text of each kind is put on a figure that is otherwise right."""
    import matplotlib.pyplot as plt

    fig = _drawn(*CASES["coloured by unit"])
    ax = fig.axes[0]
    word = f"a {plant} that must not be on the canvas"
    if plant == "caption beneath the axes":
        fig.text(0.02, 0.01, word)
    elif plant == "suptitle":
        fig.suptitle(word)
    elif plant == "title":
        ax.set_title(word)
    elif plant == "text in the axes":
        ax.text(1.0, 1.0, word)
    else:
        ax.annotate(word, (1.0, 1.0), xytext=(2.0, 2.0), arrowprops={"width": 0.5})
    fig.canvas.draw()
    assert text_artists(fig)["extra"] == [word], f"a {plant} is not reported"
    plt.close(fig)


# ── the caption is in the text beside the figure ──


def test_the_caption_is_in_the_commentary_and_names_the_system_the_cohort_the_point_and_the_error_bars():
    note = figures.commentary(_claim(), FILES, 12, BY_UNIT, True, project="figure_tests")
    assert "System figure_tests" in note and "data/d.csv" in note and "60 rows" not in note
    assert "12 points from data/d.csv; one point is one row." in note
    assert "6 ligand(s), one colour per ligand, each named in the key" in note
    assert "The straight line is y = x; both" in note
    assert "No error bars are drawn, because the interval belongs to the claim and not to a point." in note
    assert "The canvas: x axis d.a (kcal/mol), y axis d.b (kcal/mol)." in note
    assert "AGREES" in note and "claimed +0.90" in note  # the canvas does not show the verdict
    assert not _look(*CASES["coloured by unit"])["fig_texts"]  # and none of this is on the canvas


def test_the_commentary_does_not_promise_an_interval_a_claim_does_not_have():
    """A claim without an estimate has no interval. Where there is one, it need not come from a bootstrap, that is from
    resampling the data, so the caption does not say how it was made."""
    note = figures.commentary(_claim(ci_lo=None, ci_hi=None, estimate=None, n_units=None), FILES, 12, BY_UNIT, True)
    assert "No error bars are drawn, and the claim has no interval." in note
    assert "bootstrap" not in note and "?" not in note


def test_the_commentary_states_a_missing_unit_the_way_the_axis_label_does():
    note = figures.commentary(_claim(y_unit=None), FILES, 12, None, False)
    assert "y axis d.b (unit not declared)" in note and "No reference line is drawn." in note
    assert _look(_claim(y_unit=None), PAIRS, None)["ylabel"] == "d.b (unit not declared)"


# ── the axis lines and the key ──


def test_the_axis_lines_and_their_major_ticks_stay_and_the_box_frame_and_minor_ticks_go():
    look = _look(*CASES["one series"])
    assert look["spines"] == {"left": True, "bottom": True, "top": False, "right": False}
    assert look["n_minor_ticks"] == 0
    # These numbers are from the figure guide of Nature: text of 7 points, 183 mm for two columns, and lines of 0.25 to
    # 1 point. The height of 120 mm is our choice.
    assert look["tick_pt"] and look["label_pt"] == 7.0 and look["tick_pt"] == {7.0}
    assert look["size_mm"] == (183, 120)
    assert all(0.25 <= w <= 1.0 for w in look["line_widths"]), look["line_widths"]


def test_a_key_only_where_there_is_more_than_one_series_and_it_has_no_frame():
    one, several = _look(*CASES["one series"]), _look(*CASES["coloured by unit"])
    assert one["legend"] is None and several["legend"] is not None
    assert sorted(t.get_text() for t in several["legend"].get_texts()) == [f"L{i}" for i in range(6)]
    assert several["legend"].get_title().get_text() == "ligand" and not several["legend"].get_frame_on()
    assert _look(*CASES["many units"])["legend"] is None  # too many units for a colour each


def test_the_commentary_names_the_axes_and_the_lines_that_are_drawn():
    for case, (claim, pairs, clusters) in CASES.items():
        look = _look(claim, pairs, clusters)
        identity = figures.identity_drawn(claim, pairs)
        # A figure of one value has a line for every number of the claim and one for the estimate. The text beside it
        # has to name each of them.
        spread = figures.value_scatter(claim, pairs)
        note = figures.marks(claim, FILES, len(pairs), clusters, identity)
        assert f"The canvas: x axis {look['xlabel']}, y axis {look['ylabel']}." in note, case
        expect = 1 if identity else (len(figures.value_lines(claim)) if spread else 0)
        assert look["n_reference_lines"] == expect, case
        if pairs:
            assert ("The straight line is y = x" in note) is identity, case
            assert ("No reference line is drawn." in note) is (not identity and not spread), case
            for value, name in figures.value_lines(claim) if spread else []:
                assert f"{name} at {value:g}" in note, (case, name)
        else:
            assert "No points could be drawn" in note and "y = x" not in note, case


def test_a_value_claim_gets_no_y_equals_x_line_through_points_that_all_lie_on_it():
    """A claim about one column names it as `x` and as `y`. A line y = x would go through every point and say nothing,
    so every line on this figure is horizontal."""
    import matplotlib.pyplot as plt

    claim, pairs, clusters = CASES["value claim"]
    assert not figures.identity_drawn(claim, pairs)
    fig = _drawn(claim, pairs, clusters)
    drawn = [ln for ln in fig.axes[0].lines if ln.get_linestyle() not in ("None", "none", "")]
    assert len(drawn) == len(figures.value_lines(claim))
    for ln in drawn:
        assert len(set(ln.get_ydata())) == 1, "a line on a value figure must be horizontal"
    plt.close(fig)
    assert figures.identity_drawn(_claim(), pairs), (
        "two columns in one unit still get the line, so the test above means something"
    )


def test_a_claim_with_no_points_gets_its_labelled_axes_and_no_words_and_the_reason_is_in_the_commentary():
    claim, pairs, clusters = CASES["no points"]
    look = _look(claim, pairs, clusters)
    assert (
        look["n_series"] == 0
        and look["n_reference_lines"] == 0
        and look["legend"] is None
        and look["texts"]["extra"] == []
    )
    assert look["xlabel"] == "d.a (kcal/mol)" and look["spines"]["left"]
    note = figures.commentary(claim, {}, 0, None, False)
    assert "No points could be drawn, so the axes are empty and labelled: the data has no column b." in note
    assert "No points could be drawn" in note and "UNVERIFIABLE" in note


def test_build_writes_the_commentary_beside_each_figure_and_indexes_it(tmp_path):
    proj = tmp_path / "toy"
    shutil.copytree(TOY, proj, ignore=shutil.ignore_patterns("figures"))
    if not (proj / "results" / "claims.json").exists():
        from claimcheck.relate import main as relate_main

        assert relate_main([str(proj), str(proj / "results" / "claims.json")]) == 0
    verdicts = json.loads((proj / "results" / "claims.json").read_text())
    del verdicts["relationships"][0]["id"]  # a claim need not have an `id`
    (proj / "results" / "claims.json").write_text(json.dumps(verdicts))
    index = figures.build(proj, proj / "figures" / "claims")
    assert index[0]["id"] == "claim_1" and (proj / "figures" / "claims" / "claim_1.png").is_file()
    for r in index:
        text = (proj / r["commentary"]).read_text()
        assert r["commentary"] == f"figures/claims/{r['id']}.commentary.md" and text.startswith(f"# {r['id']}\n")
        assert str(r["verdict"]).upper() in text
        assert "The canvas: x axis " in text and "System " in text  # the caption
        assert ("points from" in text) is (r["n_points"] > 0)
        assert ("No error bars are drawn" in text) is (r["n_points"] > 0)


def test_a_claim_without_an_id_gets_the_points_of_its_join_and_the_plot_it_asks_for(tmp_path):
    datasets = "".join(
        f'[[datasets]]\nid = "{d}"\nfiles = ["{d}.csv"]\norigin = "computed"\nlevel = "toy"\n' for d in ("calc", "exp")
    )
    claims = (
        '[[relationships]]\nx = "calc.a"\ny = "exp.b"\njoin = "k"\n'
        'kind = "correlation"\nmethod = "pearson"\nclaimed = 1.0\n'
        '[[relationships]]\nx = "calc.a"\ny = "calc.a"\nplot = "histogram"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 5.0\n'
    )
    (tmp_path / "context.toml").write_text(f'[project]\nname = "p"\n{datasets}{claims}')
    for d, column in (("calc", "a"), ("exp", "b")):
        (tmp_path / f"{d}.csv").write_text(f"k,{column}\n" + "".join(f"r{i},{i}\n" for i in range(10)))
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "claims.json").write_text(json.dumps(relate.check(tmp_path)))
    index = figures.build(tmp_path, tmp_path / "f")
    assert [(r["id"], r["n_points"]) for r in index] == [("claim_1", 10), ("claim_2", 10)]
    assert "Histogram over 10 observations" in (tmp_path / "f" / "claim_2.commentary.md").read_text()


@pytest.mark.parametrize(
    "plot, x_values", [("roc_single", 2), ("bedroc_single", 2), ("topn_recovery", 2), ("group_summary", 3)]
)
def test_a_plot_that_the_claim_has_no_data_for_is_ignored(plot, x_values):
    """The first two show an estimate, and this claim has none. The third is for claims of the method `topn_recovery`,
    and the last one compares two groups, so with three it would hide one."""
    estimate = None if plot in ("roc_single", "bedroc_single") else 0.5
    claim = _claim(plot=plot, estimate=estimate, verdict="unverifiable", why="no such unit")
    pairs = [(float(i % x_values), float(i)) for i in range(12)]
    assert figures.plot_mode(claim, pairs) == "scatter"
    assert _look(claim, pairs, None)["n_series"] == 1


def test_a_claim_without_a_resampling_unit_counts_its_rows():
    claim = _claim(resampling_unit=None)
    for mode in ("histogram", "group_summary", "difference_summary"):
        assert "12 row(s)" in figures.marks(claim, FILES, 12, None, mode=mode)


def test_a_curve_for_a_claim_of_another_method_does_not_show_its_estimate_as_auc_or_bedroc():
    pairs = [(float(i % 2), float(i)) for i in range(12)]
    for plot, method in (("roc_single", "pearson"), ("bedroc_single", "roc_auc")):
        claim = _claim(plot=plot, method=method)
        assert "b" in [t.get_text() for t in _look(claim, pairs, None)["legend"].get_texts()]
    # This claim has no alpha, so the caption has to name the one that the curve was drawn with.
    assert "BEDROC alpha = 20.0" in figures.marks(claim, FILES, len(pairs), None, mode="bedroc_single")


def test_with_a_single_unit_the_points_follow_the_rows_and_the_words_say_so():
    claim, pairs, _ = CASES["value claim"]
    one = ["L0"] * len(pairs)
    assert _look(claim, pairs, one)["xlabel"] == "row (file order)"
    assert _look(claim, pairs, BY_UNIT)["xlabel"] == "ligand"
    note = figures.marks(claim, FILES, len(pairs), one)
    assert "There is only one ligand, so all points have one colour." in note and "more than 20" not in note
    assert "the points follow the order of the rows" in note and "spread over the ligand" not in note


def test_discrete_value_group_diff_and_explicit_plot_modes_render_cleanly():
    import matplotlib.pyplot as plt

    # 1. One column with few different values, such as the rolls of a die: a histogram and a running mean.
    dice_pairs = [(float((i % 6) + 1), float((i % 6) + 1)) for i in range(120)]
    dice_claim = {
        **_claim(
            kind="value",
            method="mean",
            x="d.face",
            y="d.face",
            x_unit="pips",
            y_unit="pips",
            claimed=3.5,
            estimate=3.5,
            ci_lo=3.2,
            ci_hi=3.8,
        ),
    }
    assert figures.plot_mode(dice_claim, dice_pairs) == "value_summary"
    fig = figures.figure(dice_claim, dice_pairs, [f"s{i // 10}" for i in range(120)], "d.face", "d.face", {})
    assert len(fig.axes) == 2
    assert "running mean" in fig.axes[1].get_ylabel()
    plt.close(fig)

    # 2. Two groups: the same two panels, with a histogram and a running mean for each group.
    grp_pairs = [(float(i % 2), float((i % 6) + 1)) for i in range(120)]
    grp_claim = _claim(
        kind="correlation",
        method="mean_diff",
        x="d.is_target",
        y="d.face",
        x_unit="1",
        y_unit="pips",
        claimed=0.0,
        estimate=0.5,
        ci_lo=0.2,
        ci_hi=0.8,
    )
    assert figures.plot_mode(grp_claim, grp_pairs) == "group_summary"
    fig = figures.figure(grp_claim, grp_pairs, None, "d.is_target", "d.face", {})
    assert len(fig.axes) == 2
    assert "number of observations per group" in fig.axes[1].get_xlabel()
    plt.close(fig)

    # 3. With `plot` a claim asks for one kind of figure.
    for explicit in ("cumulative_sum", "histogram", "running_mean"):
        c = {**dice_claim, "plot": explicit}
        assert figures.plot_mode(c, dice_pairs) == explicit
        fig = figures.figure(c, dice_pairs, None, "d.face", "d.face", {})
        assert len(fig.axes) == 1
        plt.close(fig)


@pytest.mark.parametrize(
    "mode", ["value_summary", "histogram", "running_mean", "cumulative_sum", "difference_summary"]
)
@pytest.mark.parametrize("measured", [True, False])
@pytest.mark.parametrize("target", [{"claimed": 3.5}, {"claimed": None, "claimed_range": [3.0, math.inf]}])
def test_the_caption_names_the_lines_and_the_band_that_are_drawn(mode, measured, target):
    """A claim about a column without a unit has no estimate and no interval, and then nothing shows them."""
    import matplotlib.pyplot as plt

    two = {"x": "d.a", "method": "mean_difference"} if mode == "difference_summary" else {"x": "d.b", "method": "mean"}
    claim = _claim(kind="value", plot=mode, **two, **target)
    if not measured:
        claim |= {"estimate": None, "ci_lo": None, "ci_hi": None}
    pairs = [(0.0, float(i % 6 + 1)) for i in range(60)]
    assert figures.plot_mode(claim, pairs) == mode
    fig = figures.figure(claim, pairs, None, "a", "b", FILES)
    keys = {label.split(" (")[0] for ax in fig.axes for label in ax.get_legend_handles_labels()[1]}
    plt.close(fig)
    caption = figures.marks(claim, FILES, len(pairs), None, False, "a", "b", mode)
    if mode == "cumulative_sum":
        assert ("expected" in keys) == ("claimed x n" in caption)
    else:
        drawn = [name for name in ("claimed", "claimed lower bound", "estimate", "95% CI") if name in keys]
        assert f" with {', '.join(drawn)}." in caption


def test_estimate_label_keeps_three_decimal_places_instead_of_rounding_3_497_to_3_5():
    """An estimate of 3.497 must not read as 3.5, which is the claimed number. A very small one must not read as
    0.000."""
    import matplotlib.pyplot as plt

    dice_pairs = [(float((i % 6) + 1), float((i % 6) + 1)) for i in range(120)]
    near_claim = _claim(
        kind="value",
        method="mean",
        x="d.face",
        y="d.face",
        x_unit="pips",
        y_unit="pips",
        claimed=3.5,
        estimate=3.497,
        ci_lo=3.3,
        ci_hi=3.7,
    )
    for mode_cfg, ax_idx in (({}, 1), ({"plot": "histogram"}, 0), ({"plot": "running_mean"}, 0)):
        fig = figures.figure({**near_claim, **mode_cfg}, dice_pairs, None, "d.face", "d.face", {})
        labels = fig.axes[ax_idx].get_legend_handles_labels()[1]
        assert "estimate (3.497)" in labels and "estimate (3.5)" not in labels
        plt.close(fig)

    tiny_claim = {**near_claim, "plot": "histogram", "claimed": 0.0, "estimate": 4.2e-5, "ci_lo": 1e-5, "ci_hi": 9e-5}
    fig_tiny = figures.figure(tiny_claim, dice_pairs, None, "d.face", "d.face", {})
    tiny_labels = fig_tiny.axes[0].get_legend_handles_labels()[1]
    assert "estimate (4.2e-05)" in tiny_labels and "estimate (0.000)" not in tiny_labels
    plt.close(fig_tiny)


def test_pooled_methods_do_not_route_to_value_summary_on_discrete_series():
    """`pooled_sd`, `pooled_se` and `pool_check` do not give a mean, so a running mean would be no picture of their
    result. They keep the figure with one point for each row."""
    import matplotlib.pyplot as plt

    dice_pairs = [(float((i % 6) + 1), float((i % 6) + 1)) for i in range(120)]
    clusters = [f"g{i // 10}" for i in range(120)]
    mean_claim = _claim(
        kind="value",
        method="mean",
        x="d.face",
        y="d.face",
        x_unit="pips",
        y_unit="pips",
        claimed=3.5,
        estimate=3.5,
        ci_lo=3.2,
        ci_hi=3.8,
        resampling_unit="group",
    )
    assert figures.plot_mode(mean_claim, dice_pairs) == "value_summary"

    for method, est in (("pooled_sd", 1.71), ("pooled_se", 0.54), ("pool_check", 1.0)):
        c = {**mean_claim, "method": method, "claimed": est, "estimate": est}
        assert figures.plot_mode(c, dice_pairs) == "value_scatter", method
        fig = figures.figure(c, dice_pairs, clusters, "d.face", "d.face", {})
        assert len(fig.axes) == 1
        plt.close(fig)


def test_single_screening_methods_render_dedicated_curves_and_clean_claimed_range_result_line():
    """Three methods that judge a ranking of compounds. Each has a figure of its own."""
    import matplotlib.pyplot as plt

    screen_pairs = [(1.0 if i < 4 else 0.0, float(10 - i)) for i in range(10)]
    roc_c = _claim(
        kind="correlation",
        method="roc_auc",
        x="s.is_hit",
        y="s.score",
        x_unit="1",
        y_unit="1",
        claimed=None,
        claimed_range=[0.7, 1.0],
        estimate=0.95,
        ci_lo=0.80,
        ci_hi=1.0,
        r_squared=None,
    )
    assert not figures.identity_drawn(roc_c, screen_pairs)
    assert figures.plot_mode(roc_c, screen_pairs) == "roc_single"
    rline = figures.result_line(roc_c)
    assert "roc_auc = +0.950" in rline and "claimed range [0.7, 1]" in rline and "n/a" not in rline
    fig_r = figures.figure(roc_c, screen_pairs, None, "s.is_hit", "s.score", {})
    assert fig_r.axes[0].get_xlabel() == "false positive rate (1)"
    plt.close(fig_r)

    bed_c = {**roc_c, "method": "bedroc", "alpha": 20.0, "estimate": 0.88}
    assert figures.plot_mode(bed_c, screen_pairs) == "bedroc_single"
    fig_b = figures.figure(bed_c, screen_pairs, None, "s.is_hit", "s.score", {})
    assert fig_b.axes[0].get_xlabel() == "fraction of the ranked list screened (1)"
    plt.close(fig_b)

    top_c = _claim(
        kind="value",
        method="topn_recovery",
        x="s.is_hit",
        y="s.in_top",
        x_unit="1",
        y_unit="1",
        claimed=None,
        claimed_range=[0.1, 1.0],
        estimate=0.5,
        ci_lo=0.3,
        ci_hi=0.7,
        p_null=0.1,
    )
    assert figures.plot_mode(top_c, screen_pairs) == "topn_recovery"
    fig_t = figures.figure(top_c, screen_pairs, None, "s.is_hit", "s.in_top", {})
    assert len(fig_t.axes[0].patches) >= 2
    plt.close(fig_t)
