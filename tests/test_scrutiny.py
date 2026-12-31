"""`scrutiny`: warnings about verdicts that are computed correctly and still need a second look.

`relate` only asks whether the claimed value lies in the interval. It does not see that no data could
have refuted a claim, that a control came back refuted, or that the notes quote another interval than
the result file has. For each warning there is a row that has to raise it and a similar row that must
not, because nobody reads a list that is always full.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

from claimcheck import relate, scrutiny
from claimcheck.scrutiny import (
    CANNOT_FAIL,
    PROSE_CONFLICT,
    REFUTED_CONTROL,
    audit,
    is_control,
    prose_conflicts,
    scrutinise,
)


def row(**kw) -> dict:
    """A verdict row with the fields every check reads, overridden by `kw`."""
    base = {
        "id": "X1_a_claim",
        "x": "d.c",
        "y": "d.c",
        "kind": "value",
        "method": "fraction",
        "estimate": 0.5,
        "ci_lo": 0.4,
        "ci_hi": 0.6,
        "claimed": None,
        "claimed_range": None,
        "verdict": "agrees",
        "why": "",
        "n_units": 100,
        "n_rows": 100,
        "dropped": 0,
        "resampling_unit": "pose",
        "evidence": {},
    }
    return base | kw


def codes(rows: list[dict]) -> list[str]:
    return [w["code"] for w in scrutinise(rows)]


# ---------------------------------------------------------------------------
# 1. A claim that could not have failed
# ---------------------------------------------------------------------------


def test_a_shortlist_claim_fires_and_names_what_the_drops_could_have_done():
    """The claim "every pose touches the pocket" gives 1.0 over 40 poses, after 80 rows without a value
    were dropped. Those 80 may be the very poses that do not touch it."""
    bad = row(
        id="I1_every_pose_touches_the_pocket",
        estimate=1.0,
        ci_lo=1.0,
        ci_hi=1.0,
        claimed_range=[0.9, 1.0],
        n_units=40,
        n_rows=40,
        dropped=80,
        n_success=40,
    )
    found = scrutinise([bad])
    assert [w["code"] for w in found] == [CANNOT_FAIL]
    w = found[0]
    assert w["dropped"] == 80 and w["rows_in"] == 120
    assert abs(w["dropped_share"] - 2 / 3) < 1e-6 and w["material"] is True
    # The claim reads one column, so a dropped row had no value for the very thing that is measured.
    assert w["dropped_for_the_measured_property"] is True
    # If all 80 had failed, the share would be 40 of 120. That is 0.333 and outside [0.9, 1.0].
    assert abs(w["worst_case_share"] - 1 / 3) < 1e-6
    assert w["drops_alone_decided_it"] is True
    assert "80 of the 120" in w["why"] and "0.3333" in w["why"]


def test_the_same_claim_with_nothing_dropped_is_silent():
    """A result at the very end of the scale is no fault in itself. A known answer that comes out
    perfect belongs there."""
    good = row(
        id="I1_every_pose_touches_the_pocket",
        estimate=1.0,
        ci_lo=1.0,
        ci_hi=1.0,
        claimed_range=[0.9, 1.0],
        n_units=120,
        n_rows=120,
        dropped=0,
        n_success=120,
    )
    assert codes([good]) == []


def test_drops_under_an_estimate_that_is_not_at_a_bound_are_silent():
    """The warning looks only at an estimate that sits at the end of its scale or of the claimed range. One in
    the middle could have come out higher or lower, so it is not a claim that cannot fail."""
    good = row(estimate=0.62, ci_lo=0.55, ci_hi=0.70, claimed_range=[0.5, 0.8], n_units=40, dropped=80)
    assert codes([good]) == []


def test_an_integrity_claim_fires_on_four_missing_artifacts_and_says_the_verdict_would_have_held():
    """65 of 65 files match their checksum, and 4 more are missing. Those 4 could not have changed the
    verdict, but they are missing from a claim about all files. The warning says both."""
    bad = row(
        id="A1_checksums_match_the_list",
        method="binomial_count",
        estimate=1.0,
        ci_lo=0.945,
        ci_hi=1.0,
        claimed_range=[0.5, 1.0],
        n_units=65,
        n_rows=65,
        dropped=4,
        n_success=65,
        resampling_unit="artifact",
    )
    found = scrutinise([bad])
    assert [w["code"] for w in found] == [CANNOT_FAIL]
    w = found[0]
    assert w["material"] is True  # 4 of 69 is 5.8%, and the warning calls 5% or more material
    assert abs(w["worst_case_share"] - 65 / 69) < 1e-6
    assert w["drops_alone_decided_it"] is False
    assert "could not have changed the verdict" in w["why"]


def test_a_two_column_claim_says_it_cannot_tell_which_column_the_drops_came_from():
    bad = row(
        id="K1_two_columns",
        x="d.a",
        y="d.b",
        kind="correlation",
        method="spearman",
        estimate=1.0,
        ci_lo=1.0,
        ci_hi=1.0,
        claimed=1.0,
        n_units=40,
        dropped=12,
    )
    w = scrutinise([bad])[0]
    assert w["dropped_for_the_measured_property"] is False
    assert "does not say which of them" in w["why"]


def test_a_refuted_claim_at_a_bound_with_drops_is_not_this_warning():
    """The warning is about a pass that could not have failed. This claim did fail."""
    good = row(estimate=1.0, ci_lo=1.0, ci_hi=1.0, claimed=0.0, verdict="refuted", n_units=40, dropped=80)
    assert CANNOT_FAIL not in codes([good])


def test_an_estimate_at_the_low_bound_counts_the_drops_the_other_way():
    """Here the claim is that next to nothing passes, so the worst case is that every dropped row
    would have passed."""
    bad = row(
        estimate=0.0, ci_lo=0.0, ci_hi=0.09, claimed_range=[0.0, 0.1], n_rows=20, n_units=20, dropped=20, n_success=0
    )
    w = scrutinise([bad])[0]
    assert abs(w["worst_case_share"] - 0.5) < 1e-9 and w["drops_alone_decided_it"] is True


def test_the_share_is_taken_over_rows_because_that_is_what_dropped_counts():
    """`dropped` counts rows and `n_units` counts independent units. Of 1,080 rows in 40 units 80 were
    dropped, which is 7.4%. Taking 80 of 120 would mix the two and give 67%."""
    bad = row(estimate=1.0, ci_lo=0.99, ci_hi=1.0, claimed_range=[0.9, 1.0], n_rows=1000, n_units=40, dropped=80)
    w = scrutinise([bad])[0]
    assert w["rows_in"] == 1080 and abs(w["dropped_share"] - 80 / 1080) < 1e-6
    assert w["n_units"] == 40 and "over 40 pose(s)" in w["why"]
    # If all 80 had failed, the share would be 1,000 of 1,080. That is 0.926 and still inside [0.9, 1.0].
    assert abs(w["worst_case_share"] - 1000 / 1080) < 1e-6


def test_a_point_claim_is_told_that_the_worst_case_cannot_be_judged():
    """A claim of a single value has no range, so nobody can say whether the worst case would still lie
    inside it. The warning must not claim that the dropped rows did not matter."""
    bad = row(estimate=1.0, ci_lo=0.9, ci_hi=1.0, claimed=1.0, claimed_range=None, n_rows=40, n_units=40, dropped=20)
    w = scrutinise([bad])[0]
    assert w["drops_alone_decided_it"] is None
    assert "could not have changed the verdict" not in w["why"]
    assert "an interval nobody has" in w["why"]


def test_a_sign_test_gets_the_warning_and_no_counterfactual():
    """A sign test counts units, each by the majority of its rows, while `dropped` counts rows. A worst
    case that mixes the two would mean nothing, so the warning leaves it out."""
    bad = row(
        method="sign_test",
        estimate=1.0,
        ci_lo=0.9,
        ci_hi=1.0,
        claimed_range=[0.75, 1.0],
        n_rows=120,
        n_units=15,
        dropped=30,
        n_success=15,
    )
    w = scrutinise([bad])[0]
    assert w["code"] == CANNOT_FAIL and w["worst_case_share"] is None
    assert w["drops_alone_decided_it"] is None and "would be" not in w["why"]


def test_pool_check_is_never_called_a_claim_that_cannot_fail():
    """`pool_check` answers yes or no, and 1 is its yes: the groups may be pooled. That is an answer
    and not the end of a scale."""
    good = row(method="pool_check", estimate=1.0, ci_lo=None, ci_hi=None, claimed=1.0, n_units=8, dropped=3)
    assert codes([good]) == []


@pytest.mark.parametrize(
    "method, low, high, fires",
    [
        ("pearson", -1.0, 1.0, True),
        ("pearson", -math.inf, math.inf, True),
        ("pearson", -0.99, 1.0, False),
        ("sd", 0.0, math.inf, True),
        ("sd", 0.1, math.inf, False),
        ("mean", -math.inf, math.inf, True),
        ("mean", 0.0, math.inf, False),
        ("roc_auc_difference", 0.0, 1.0, False),
    ],
)
def test_a_range_that_holds_everything_the_method_can_give_is_not_a_claim(method, low, high, fires):
    """Every correlation lies in [-1, 1], so no data could refute a claim of that range."""
    assert codes([row(method=method, claimed_range=[low, high])]) == ([CANNOT_FAIL] if fires else [])
    assert codes([row(method=method, claimed_range=[low, high], verdict="unverifiable")]) == []


def test_a_claim_that_names_no_independent_unit_is_told_how_many_rows_it_counted():
    """Without a `resampling_unit` every row counts as independent. If several rows come from one
    sample, the interval is then too narrow."""
    decided = {"claimed_range": [0.3, 0.7], "resampling_unit": None}
    (w,) = scrutinise([row(**decided)])
    assert w["code"] == "no_resampling_unit" and "each of the 100 rows counted as independent" in w["why"]
    assert codes([row(**decided, verdict="refuted")]) == ["no_resampling_unit"]
    # No warning if nothing was decided, if the claim names a unit, or if the interval has no width,
    # because then no choice of unit could widen it.
    assert codes([row(**decided, verdict="unverifiable")]) == []
    assert codes([row(**decided | {"resampling_unit": "pose"})]) == []
    assert codes([row(**decided, method="pearson", estimate=1.0, ci_lo=1.0, ci_hi=1.0)]) == []
    # A result file without the key does not say whether the claim had a unit.
    old = row(**decided)
    del old["resampling_unit"]
    assert codes([old]) == []
    # stratified_dF reads two tables, and the second one has a unit of its own.
    (w,) = scrutinise([row(method="stratified_dF", claimed_range=[0.3, 0.7], y_resampling_unit=None, n_units_y=12)])
    assert "names no `y_resampling_unit`, so each of the 12 rows" in w["why"]


# ---------------------------------------------------------------------------
# 2. A control or a known answer that was refuted
# ---------------------------------------------------------------------------


def test_a_degenerate_control_that_was_refuted_fires():
    """A cut above the highest value keeps nothing, so 0.0 is the right answer here. The claim said
    1.0, the wrong way round, and so the control came back refuted."""
    bad = row(
        id="W2_a_limit_above_all_values_keeps_nothing_DEGENERATE",
        estimate=0.0,
        ci_lo=0.0,
        ci_hi=0.0,
        claimed=1.0,
        verdict="refuted",
        why="claimed 1.0 lies OUTSIDE the 95% CI [0, 0]",
    )
    found = scrutinise([bad])
    assert [w["code"] for w in found] == [REFUTED_CONTROL]
    assert "claimed value is right" in found[0]["why"] and "OUTSIDE" in found[0]["why"]


def test_every_label_in_use_is_recognised_and_an_ordinary_claim_is_not():
    for ident in (
        "A1_target_a_new_score_is_deterministic_KNOWN_ANSWER",
        "P2_shifted_poses_fail_CONTROL",
        "A3_target_a_random_label_control",
        "W2_a_cut_keeps_nothing_DEGENERATE",
        "V6_target_a_degenerate_control",
    ):
        assert is_control(row(id=ident)), ident
    for ident in (
        "D4_target_a_repacking_does_not_degrade_recovery",
        "G1_water_sampling_does_not_reorder",
        # This one is measured against a control and is none itself, so `_control` counts only at the end of an id.
        "T1_most_of_the_set_beats_its_control_on_both_receptors",
        "T1_new_score_costs_well_under_a_second_a_pose",
    ):
        assert not is_control(row(id=ident)), ident


def test_an_evidence_note_that_opens_with_the_label_counts():
    bad = row(
        id="Q7_plain_name",
        verdict="refuted",
        claimed=1.0,
        evidence={"source": "KNOWN ANSWER. The same poses scored twice must agree."},
    )
    assert codes([bad]) == [REFUTED_CONTROL]


def test_the_word_control_inside_an_evidence_note_does_not_count():
    """Many notes mention the controls that stand beside a claim. The claim itself is a control only if
    its note begins with that label."""
    good = row(
        id="A2_target_b_new_score_does_not_reorder_old_score",
        verdict="refuted",
        claimed=1.0,
        evidence={
            "source": "A refutation means the score reorders. The random "
            "control A3 says whether the design can resolve anything."
        },
    )
    assert codes([good]) == []


def test_a_control_that_agrees_is_silent():
    good = row(
        id="P2_shifted_poses_fail_CONTROL",
        estimate=0.0,
        ci_lo=0.0,
        ci_hi=0.168,
        claimed_range=[0.0, 0.2],
        verdict="agrees",
    )
    assert codes([good]) == []


# ---------------------------------------------------------------------------
# 3. Numbers in the notes that contradict the result file
# ---------------------------------------------------------------------------

# Two made-up results, with more decimals than the texts below quote.
TARGET_A = {
    "id": "D4_target_a_repacking_does_not_degrade_recovery",
    "x": "d.a",
    "y": "d.b",
    "method": "mean",
    "estimate": 0.4004,
    "ci_lo": 0.3456,
    "ci_hi": 0.4567,
    "verdict": "agrees",
    "dropped": 0,
    "n_units": 50,
}
TARGET_B = {
    "id": "D4_target_b_repacking_does_not_degrade_recovery",
    "x": "d.a",
    "y": "d.b",
    "method": "mean",
    "estimate": 0.7006,
    "ci_lo": 0.6012,
    "ci_hi": 0.7998,
    "verdict": "agrees",
    "dropped": 0,
    "n_units": 150,
}


def test_a_log_line_fires_on_the_wrong_interval_and_stays_silent_on_the_right_one(tmp_path):
    """One sentence quotes both results. Its interval for target_a is more than three times as wide as the one
    in the result file, and its interval for target_b is the right one."""
    (tmp_path / "LOG.md").write_text(
        "The paired difference is +0.400 [+0.200, +0.600] at target_a and +0.701 [+0.601, +0.800] at target_b.\n"
    )
    found = prose_conflicts(tmp_path, [TARGET_A, TARGET_B])
    assert [w["code"] for w in found] == [PROSE_CONFLICT]
    assert found[0]["claim"] == TARGET_A["id"] and found[0]["line"] == 1
    assert found[0]["prose"] == "+0.400 [+0.200, +0.600]"
    assert "0.3456" in found[0]["why"]


def test_a_triple_broken_across_a_hard_wrapped_line_is_still_found(tmp_path):
    """Notes are wrapped at some width, so an estimate can end one line and its interval begin the
    next. A search line by line would find neither half and say nothing."""
    (tmp_path / "LOG.md").write_text(
        "The paired difference (repacked minus rigid, per ligand) is +0.400\n"
        "[+0.200, +0.600] at target_a and +0.701 [+0.601, +0.800] at target_b.\n"
    )
    found = prose_conflicts(tmp_path, [TARGET_A, TARGET_B])
    assert [w["code"] for w in found] == [PROSE_CONFLICT]
    assert found[0]["claim"] == TARGET_A["id"] and found[0]["line"] == 1


def test_an_integer_triple_is_not_read_as_a_quoted_result(tmp_path):
    """Rounded to a whole number, most correlations are 0 or 1, so a number without a decimal point
    would fit almost any result. `(2, 3)` is more likely the shape of an array."""
    (tmp_path / "LOG.md").write_text("the block is 0 [1, 2] in shape, and 1 (2, 3) deep\n")
    assert prose_conflicts(tmp_path, [TARGET_A, TARGET_B]) == []


def test_a_triple_matching_no_adjudicated_estimate_is_silent(tmp_path):
    """Notes also quote papers and other projects. A number is compared only if its estimate is one of
    this project's results."""
    (tmp_path / "LOG.md").write_text("The paper gives -0.600 [-0.700, -0.500] for its own set.\n")
    assert prose_conflicts(tmp_path, [TARGET_A, TARGET_B]) == []


def test_the_declaration_is_prose_too_and_results_are_not(tmp_path):
    """People write notes in `context.toml` as well, so it is read. The files in `results/` are written
    by a program and are not."""
    (tmp_path / "context.toml").write_text('evidence.source = "measured at +0.400 [+0.200, +0.600]"\n')
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "notes.md").write_text("+0.400 [+0.200, +0.600]\n")
    found = prose_conflicts(tmp_path, [TARGET_A])
    assert len(found) == 1 and found[0]["file"].endswith("context.toml")


def test_an_interval_quoted_to_fewer_decimals_than_the_row_still_matches(tmp_path):
    """The text gives the target_a result with two decimals, and rounding is no contradiction."""
    (tmp_path / "LOG.md").write_text("+0.40 [+0.35, +0.46]\n")
    assert prose_conflicts(tmp_path, [TARGET_A]) == []


def test_a_bound_truncated_or_rounded_the_wrong_way_is_not_a_conflict(tmp_path):
    """People cut digits off or round the wrong way, such as 0.46 for 0.4512. A difference of one in
    the last digit is let through, because the contradictions that matter are far larger."""
    rows = [
        {
            "id": "H1_halves_agree",
            "x": "d.a",
            "y": "d.b",
            "method": "pearson",
            "estimate": -0.3021,
            "ci_lo": -0.6987,
            "ci_hi": 0.4512,
            "verdict": "agrees",
            "dropped": 0,
            "n_units": 8,
        }
    ]
    (tmp_path / "LOG.md").write_text("the halves agree at -0.30 [-0.69, 0.46]\n")
    assert prose_conflicts(tmp_path, rows) == []
    # 0.200 for 0.3456 is no rounding, so this one is still reported.
    (tmp_path / "LOG.md").write_text("target_a +0.400 [+0.200, +0.600]\n")
    assert len(prose_conflicts(tmp_path, [TARGET_A])) == 1


def test_the_sweep_says_how_much_of_the_prose_it_could_read(tmp_path, capsys):
    """Numbers in a table are not read. So the command says how many results it found in the text, and
    nobody takes "0 warnings" for "all of them are right"."""
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "claims.json").write_text(json.dumps({"relationships": [TARGET_A]}))
    for prose, said in (
        ("| target_a | 0.400 | [0.200, 0.600] |\n", "0 result(s) in the prose"),
        (
            "0.400 [0.346, 0.457], then 0.400 [0.200, 0.600], then 0.9 [0.8, 1.0] and 0.7 [0.6, 0.8].\n",
            "4 result(s) in the prose are written as `estimate [low, high]`: 1 match a claim, 1 contradict one, 2 match none",
        ),
    ):
        (tmp_path / "LOG.md").write_text(prose)
        scrutiny.main([str(tmp_path)])
        assert said in capsys.readouterr().out


def test_an_estimate_matching_several_rows_is_left_alone(tmp_path):
    """With two decimals, 0.00 fits all four of these results, so nobody can say which one the
    sentence means."""
    near_zero = [
        {
            "id": f"Z{i}",
            "x": "d.a",
            "y": "d.b",
            "method": "spearman",
            "estimate": 0.0005 * i,
            "ci_lo": -0.2,
            "ci_hi": 0.2,
            "verdict": "agrees",
            "dropped": 0,
            "n_units": 20,
        }
        for i in range(4)
    ]
    (tmp_path / "LOG.md").write_text("the themes sit at 0.00 [-0.12, 0.19] throughout\n")
    assert prose_conflicts(tmp_path, near_zero) == []
    # Up to three results may fit before the check gives up. That limit is our own choice.
    assert len(prose_conflicts(tmp_path, near_zero[:3])) == 1


# ---------------------------------------------------------------------------
# 4. The same warnings from `relate`, and from the command on a finished project
# ---------------------------------------------------------------------------


def _project(tmp_path: Path, rows: str, claim: str) -> Path:
    """A project with one table and the claim given."""
    (tmp_path / "d.csv").write_text(rows)
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\n'
        'files = ["d.csv"]\n\n'
        '[[variables]]\ndataset = "d"\nname = "touches"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "a"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "d"\nname = "b"\nunit = "1"\n\n' + claim
    )
    return tmp_path


def test_relate_puts_the_warnings_in_the_verdict_file_without_changing_a_verdict(tmp_path):
    """Two thirds of the rows have no value. The claim still agrees, and the warning stands beside the
    verdict in the result."""
    body = "g,touches,a,b\n"
    for i in range(40):  # 40 poses that touch the pocket
        body += f"u{i},1,{i},{i}\n"
    for i in range(80):  # 80 poses without a value
        body += f"v{i},,{i},{i}\n"
    proj = _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "I1_every_pose_touches_the_pocket"\n'
        'x = "d.touches"\ny = "d.touches"\nkind = "value"\nmethod = "fraction"\n'
        'claimed_range = [0.9, 1.0]\nresampling_unit = "g"\n',
    )
    d = relate.check(proj)
    assert d["relationships"][0]["verdict"] == "agrees"
    assert [w["code"] for w in d["warnings"]] == [CANNOT_FAIL]
    assert d["warnings"][0]["dropped"] == 80
    assert d["warnings"][0]["drops_alone_decided_it"] is True


def test_a_clean_project_carries_an_empty_warning_list(tmp_path):
    body = "g,touches,a,b\n" + "".join(f"u{i},1,{i},{i}\n" for i in range(40))
    proj = _project(
        tmp_path,
        body,
        '[[relationships]]\nid = "I1_every_pose_touches_the_pocket"\n'
        'x = "d.touches"\ny = "d.touches"\nkind = "value"\nmethod = "fraction"\n'
        'claimed_range = [0.9, 1.0]\nresampling_unit = "g"\n',
    )
    assert relate.check(proj)["warnings"] == []


def test_the_sweep_reads_an_adjudicated_directory_and_its_prose(tmp_path):
    """`audit` reads the verdicts that are on disk and computes nothing again, so it also works on a
    project that is finished."""
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "claims.json").write_text(
        json.dumps(
            {
                "relationships": [
                    TARGET_A,
                    row(
                        id="P2_shifted_poses_fail_CONTROL",
                        verdict="refuted",
                        claimed=1.0,
                        estimate=0.0,
                        ci_lo=0.0,
                        ci_hi=0.0,
                    ),
                ]
            }
        )
    )
    (tmp_path / "LOG.md").write_text("target_a is +0.400 [+0.200, +0.600].\n")
    rep = audit(tmp_path)
    assert rep["counts"][REFUTED_CONTROL] == 1 and rep["counts"][PROSE_CONFLICT] == 1
    assert rep["total"] == 2 and rep["claims_read"] == 2


def test_the_shared_check_claims_rule_scrutinises_every_adjudication_and_cannot_fail_on_it():
    """The Snakemake rule that checks the claims also runs `scrutiny`, so nobody has to remember it. It
    comes after the verdicts are written, and if it fails it prints a warning and the verdicts stay."""
    text = (Path(__file__).resolve().parents[1] / "claimcheck" / "workflow" / "claims.smk").read_text()
    rule = text[text.index("rule check_claims:") : text.index("rule belief:")]
    assert "claimcheck.scrutiny ." in rule
    scan = rule[rule.index("claimcheck.scrutiny .") :]
    assert "||" in scan and "WARNING" in scan
    # The steps are joined by `&&`. After a `;` the rule would end with the exit status of `scrutiny`,
    # and a `relate` that failed would look like a success.
    shell = rule[rule.index("shell:") :]
    assert ">&2) && " in shell[: shell.index("claimcheck.scrutiny .")]
    assert ">&2); " not in shell and ">&2) ; " not in shell


def test_a_new_experiment_citing_another_ones_rows_is_checked_against_those_rows(tmp_path):
    """A new project can quote the results of an older one before it has any of its own. `--claims`
    names the result file that the numbers came from. claimcheck does not search for it, because it
    cannot know where somebody keeps other projects."""
    source = tmp_path / "source_project"
    (source / "results").mkdir(parents=True)
    (source / "results" / "claims.json").write_text(json.dumps({"relationships": [TARGET_A, TARGET_B]}))
    citing = tmp_path / "new_project"
    citing.mkdir()
    (citing / "context.toml").write_text(
        'evidence.source = "the older project has target_a at +0.400 [+0.200, +0.600]"\n'
        'evidence.other = "and target_b at +0.701 [+0.601, +0.800]"\n'
    )
    rep = audit(citing, source / "results" / "claims.json")
    assert rep["counts"][PROSE_CONFLICT] == 1
    assert rep["warnings"][0]["claim"] == TARGET_A["id"] and rep["warnings"][0]["line"] == 1


# ---------------------------------------------------------------------------
# 5. What the exit status is for
# ---------------------------------------------------------------------------

#: For each warning a row that raises this one and no other. Two of the warnings need files beside the row, and the
#: test writes them: a sentence in the notes for `prose_conflict`, and a claim taken out for `changed_claim`.
RAISES = {
    "cannot_fail": row(estimate=1.0, ci_lo=1.0, ci_hi=1.0, claimed_range=[0.9, 1.0], dropped=80),
    "refuted_control": row(id="P2_shifted_poses_fail_CONTROL", verdict="refuted", claimed_range=[0.9, 1.0]),
    "prose_conflict": TARGET_A,
    "unvalidated_distance": row(method="mean", y_unit="angstrom", claimed_range=[0.3, 0.7]),
    "fixed_by_construction": row(method="mean", estimate=2.0, ci_lo=2.0, ci_hi=2.0, claimed=2.0),
    "no_width_limit": row(method="mean", claimed=0.5, max_ci_width=None),
    "unanimous_share": row(estimate=1.0, ci_lo=1.0, ci_hi=1.0, claimed_range=[0.9, 1.0], n_units=3, n_rows=3),
    "no_resampling_unit": row(claimed_range=[0.3, 0.7], resampling_unit=None),
    "changed_claim": row(method="mean", claimed_range=[0.3, 0.7]),
}


@pytest.mark.parametrize("code", scrutiny.CODES)
def test_check_fails_on_a_likely_defect_and_not_on_advice(tmp_path, capsys, code):
    """Advice asks for something that has to be chosen before the data exist, such as how wide an
    interval may be. A finished project cannot follow it any more, so `--check` does not fail on it."""
    advice = code in ("no_width_limit", "unanimous_share", "no_resampling_unit")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "claims.json").write_text(json.dumps({"relationships": [RAISES[code]]}))
    if code == "prose_conflict":
        (tmp_path / "LOG.md").write_text("target_a is +0.400 [+0.200, +0.600].\n")
    if code == "changed_claim":
        (tmp_path / "context.toml").write_text("[project]\nname = 'the claim was taken out'\n")
        (tmp_path / "verdicts.jsonl").write_text(
            json.dumps(
                {"claim": "C", "on": "2026-12-30", "said": {"claimed": 5.0}, "verdict": "refuted", "estimate": 3.5}
            )
            + "\n"
        )
    rep = audit(tmp_path)
    assert [w["code"] for w in rep["warnings"]] == [code] and rep["total"] == 1
    assert scrutiny.main([str(tmp_path)]) == 0
    assert scrutiny.main([str(tmp_path), "--check"]) == (0 if advice else 1)
    # Both runs name the warning, whatever their exit status.
    said = capsys.readouterr().out
    assert said.count(code.upper()) == 2 and ("are advice" in said) == advice


def test_one_defect_among_advice_still_fails_the_check(tmp_path, capsys):
    (tmp_path / "results").mkdir()
    rows = [RAISES["no_width_limit"], RAISES["refuted_control"], RAISES["unanimous_share"]]
    (tmp_path / "results" / "claims.json").write_text(json.dumps({"relationships": rows}))
    assert scrutiny.main([str(tmp_path), "--check"]) == 1
    said = capsys.readouterr().out
    assert "3 warning(s)" in said and "2 of them are advice (no_width_limit, unanimous_share)" in said


def test_the_documented_steps_run_to_the_end_on_the_shipped_toy(tmp_path):
    """`relate` and then `scrutiny --check` on the toy example. Both have to exit with 0, or a chain of commands
    joined by `&&` would stop there."""
    toy = tmp_path / "toy"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "toy", toy)
    assert relate.main([str(toy), str(toy / "results" / "claims.json")]) == 0
    assert scrutiny.main([str(toy), "--check"]) == 0
