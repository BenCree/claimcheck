"""`fixed_by_construction`: a result that no resample changes, although the statistic could have been another number.

An example is a relative free-energy calculation that turns a ligand into an identical copy of itself.
Both ends are the same molecule, so the energy does not change along the way and the answer is exactly
0, whatever was sampled. Three repeats agree perfectly and have tested nothing. The warning has to see
that, and it has to stay quiet where an interval without a width is what one wants.
"""

from __future__ import annotations

from claimcheck.scrutiny import FIXED_BY_CONSTRUCTION, scrutinise


def row(**kw) -> dict:
    r = dict(
        id="K1_a_ligand_against_itself_gives_zero",
        method="mean",
        verdict="agrees",
        estimate=0.0,
        ci_lo=0.0,
        ci_hi=0.0,
        n_units=3,
        resampling_unit="repeat",
        why="",
    )
    r.update(kw)
    return r


def codes(rows: list) -> list[str]:
    return [w["code"] for w in scrutinise(rows) if w["code"] == FIXED_BY_CONSTRUCTION]


def test_the_self_edge_shape_fires():
    """The example from the top of this file: a mean of exactly 0.0 in all three repeats."""
    assert codes([row()]) == [FIXED_BY_CONSTRUCTION]


def test_a_real_interval_is_quiet():
    """The same claim, with repeats that differ from each other."""
    assert codes([row(estimate=0.05, ci_lo=-0.25, ci_hi=0.35)]) == []


def test_one_unit_is_quiet_because_one_unit_cannot_produce_a_width():
    """`relate` already says that one unit is too few for a verdict, so there is no second warning."""
    assert codes([row(n_units=1)]) == []
    assert codes([row(n_units=None)]) == []


def test_an_estimate_at_an_estimator_bound_is_left_to_cannot_fail():
    """A fraction of 1.0 is the end of its scale, and that is what the warning `cannot_fail` looks at.
    What to do about it is another matter there, so no row gets both."""
    at_bound = row(
        id="I1_every_pose_touches_the_pocket", method="fraction", estimate=1.0, ci_lo=1.0, ci_hi=1.0, n_units=40
    )
    assert codes([at_bound]) == []


def test_it_fires_on_a_refuted_row_too():
    """A refuted claim whose result nothing could move says as little as one that agrees."""
    assert codes([row(verdict="refuted", estimate=0.0, ci_lo=0.0, ci_hi=0.0)]) == [FIXED_BY_CONSTRUCTION]


def test_the_paired_self_comparison_known_answer_is_quiet():
    """A column compared with a copy of itself has to give exactly 0 with an interval of exactly [0, 0].
    That shows that every resample takes a row with both of its columns: two columns drawn apart would
    give a wide interval around 0. The key `baseline` marks such a claim."""
    paired = row(
        id="P1_a_column_against_a_copy_of_itself_KNOWN_ANSWER",
        method="roc_auc_difference",
        baseline="panel.copy_of_the_score",
        estimate=0.0,
        ci_lo=0.0,
        ci_hi=0.0,
        n_units=1000,
    )
    assert codes([paired]) == []


def test_a_paired_difference_without_a_baseline_key_still_fires():
    """The key `baseline` is what counts, and not the name of the method."""
    assert codes([row(method="roc_auc_difference", n_units=1000)]) == [FIXED_BY_CONSTRUCTION]


def test_a_missing_or_null_interval_is_quiet():
    assert codes([row(ci_lo=None, ci_hi=None)]) == []
    assert codes([row(estimate=None)]) == []
    assert codes([{"id": "no_interval_at_all", "method": "mean", "verdict": "unverifiable"}]) == []


def test_the_warning_carries_the_two_keys_relate_prints():
    """`relate` prints the claim and the reason of every warning. Without one of them the command would
    end with an error."""
    for w in scrutinise([row()]):
        assert "claim" in w and "why" in w and w["claim"] and w["why"]


def test_the_warning_names_the_unit_and_the_count():
    w = next(x for x in scrutinise([row()]) if x["code"] == FIXED_BY_CONSTRUCTION)
    assert w["n_units"] == 3 and w["resampling_unit"] == "repeat"
    assert "repeat(s)" in w["why"] and "zero width" in w["why"]


def test_a_non_dict_row_does_not_raise():
    assert codes([row(), None, "not a row", 7]) == [FIXED_BY_CONSTRUCTION]


def test_junk_alone_warns_about_nothing():
    assert codes([None, "not a row", 7]) == []
