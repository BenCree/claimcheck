"""`unvalidated_distance`: a claim about a distance, and nothing beside it that shows that the measure works.

A distance can go wrong by coming out as zero, and zero passes every upper limit. RDKit's `GetBestRMS`
lays one molecule on the other before it measures, so a ligand 25 angstrom out of place reads 0.0. To
show that a measure works, move a copy by a known amount, measure it the same way and get that amount
back. The warning is raised where no claim does that.
"""

from __future__ import annotations

import re

import pytest

from claimcheck.scrutiny import (
    FIXED_BY_CONSTRUCTION,
    UNVALIDATED_DISTANCE,
    is_distance,
    scrutinise,
    validates_a_distance,
)


def distance_row(**kw) -> dict:
    row = dict(id="P1_the_pose_is_close_to_the_crystal", y_unit="angstrom", estimate=0.42, verdict="agrees", why="")
    row.update(kw)
    return row


def validator_row(**kw) -> dict:
    row = dict(
        id="K1_a_translated_copy_reads_the_translation_KNOWN_ANSWER",
        y_unit="angstrom",
        estimate=25.0,
        verdict="agrees",
        evidence={"source": "a copy translated 25 angstrom must read 25 angstrom in place"},
    )
    row.update(kw)
    return row


def codes(rows):
    return [w["code"] for w in scrutinise(rows)]


# --------------------------------------------------------------------- is_distance


def test_a_distance_unit_is_recognised():
    for unit in ("angstrom", "Angstrom", " Å ", "nm", "A", "rmsd"):
        assert is_distance(distance_row(y_unit=unit)), unit


def test_a_non_distance_unit_is_not():
    for unit in ("kcal/mol", "kJ/mol", "fraction", "dimensionless", "compounds", "", None):
        assert not is_distance(distance_row(y_unit=unit)), unit


# --------------------------------------------------------------------- validates_a_distance


def test_a_translation_known_answer_validates():
    """The words can stand in the text about the evidence, or in the id alone, where a `_` is between them."""
    assert validates_a_distance(validator_row())
    assert validates_a_distance(validator_row(evidence=None))
    assert validates_a_distance(validator_row(id="copy_moved5A_KNOWN_ANSWER", evidence=None))
    assert validates_a_distance(validator_row(id="K1_KNOWN_ANSWER", evidence={"source": "data/moved_by_25A.csv"}))


@pytest.mark.parametrize(
    "words",
    [
        {"id": "chemical_shift_agrees_with_experiment"},
        {"id": "ligand-displacement-is-small"},
        {"id": "ligand_moved_less_than_2A", "evidence": {"locator": "context.toml#ligand_moved_less_than_2A"}},
        {"id": "P2", "evidence": {"source": "The ligand displaces two waters, which shifts the affinity."}},
    ],
)
def test_an_ordinary_claim_that_uses_such_a_word_is_no_test_of_the_measurement(words):
    assert codes([distance_row(), distance_row(**words)]) == [UNVALIDATED_DISTANCE] * 2


def test_the_advice_of_the_warning_leads_out_of_it():
    """Somebody adds a claim with the id that the warning gives as an example. A copy that was moved by 5 angstrom reads
    5 for every pose, so the interval has no width, and that must not be the next warning."""
    (warning,) = scrutinise([distance_row()])
    name = re.search(r"as in `(\w+)`", warning["why"])[1]
    added = distance_row(id=name, method="mean", estimate=5.0, ci_lo=5.0, ci_hi=5.0, n_units=20)
    assert codes([distance_row(), added]) == []
    # Alike values are still reported for a claim that is no such test, and for a control about something else.
    assert FIXED_BY_CONSTRUCTION in codes([added | {"id": "P2"}])
    assert codes([added | {"id": "chemical_shift_KNOWN_ANSWER", "y_unit": "ppm"}]) == [FIXED_BY_CONSTRUCTION]


def test_a_validator_that_reads_zero_does_not_validate():
    """A moved copy that reads 0.0 shows the fault itself, even where the claim said 0.0 and agrees."""
    assert not validates_a_distance(validator_row(estimate=0.0, verdict="agrees"))
    # The same zero with the rounding error of a computer.
    assert not validates_a_distance(validator_row(estimate=1.3e-15, verdict="agrees"))


def test_a_validator_that_was_refuted_does_not_validate():
    assert not validates_a_distance(validator_row(verdict="refuted"))


def test_a_claim_that_says_nothing_about_displacement_does_not_validate():
    assert not validates_a_distance(
        validator_row(id="K2_one_pose_twice_KNOWN_ANSWER", evidence={"source": "one pose, measured twice"})
    )


def test_the_words_of_relate_do_not_make_a_claim_a_validator():
    """`relate` writes "shift 0.1" into the reason of every `stratified_dF`, whatever the claim is about."""
    other = validator_row(id="F1_KNOWN_ANSWER", y_unit="kcal/mol", evidence=None, why="kT 0.59; shift 0.1")
    assert codes([distance_row(), other]) == [UNVALIDATED_DISTANCE]


# --------------------------------------------------------------------- the code firing, and staying quiet


def test_it_fires_when_a_distance_has_no_validator():
    assert codes([distance_row()]) == [UNVALIDATED_DISTANCE]


def test_it_stays_quiet_when_a_validator_is_present():
    assert UNVALIDATED_DISTANCE not in codes([distance_row(), validator_row()])


def test_it_stays_quiet_when_nothing_reports_a_distance():
    rows = [distance_row(y_unit="kcal/mol"), distance_row(id="P2", y_unit="fraction", estimate=0.5)]
    assert UNVALIDATED_DISTANCE not in codes(rows)


def test_it_fires_on_every_distance_claim_not_just_the_first():
    rows = [distance_row(id="P1"), distance_row(id="P2"), distance_row(id="P3")]
    fired = [w for w in scrutinise(rows) if w["code"] == UNVALIDATED_DISTANCE]
    assert [w["id"] for w in fired] == ["P1", "P2", "P3"]
    assert all(w["n_distance_claims"] == 3 for w in fired)


def test_a_zero_reading_validator_does_not_silence_the_code():
    """There is a claim about a moved copy and it agrees, but it reads zero, so the warning stays."""
    rows = [distance_row(), validator_row(estimate=0.0)]
    assert UNVALIDATED_DISTANCE in codes(rows)


def test_the_warning_carries_the_unit_and_the_estimate_it_is_about():
    w = next(
        x for x in scrutinise([distance_row(estimate=0.42, y_unit="angstrom")]) if x["code"] == UNVALIDATED_DISTANCE
    )
    assert w["unit"] == "angstrom" and w["estimate"] == 0.42 and w["id"] == "P1_the_pose_is_close_to_the_crystal"


def test_a_non_dict_row_does_not_raise():
    """Entries that are no rows are skipped, and the real row is still judged."""
    fired = codes([distance_row(), None, "not a row", 7])
    assert fired == [UNVALIDATED_DISTANCE]


def test_junk_alone_warns_about_nothing():
    assert codes([None, "not a row", 7]) == []


def test_every_warning_carries_the_two_keys_relate_prints():
    """`relate` prints the claim and the reason of every warning. Without one of them the command would
    end with an error."""
    for w in scrutinise([distance_row()]):
        assert "claim" in w and "why" in w, f"{w['code']} omits a key relate.main prints"
        assert w["claim"] and w["why"]


def test_the_unvalidated_distance_warning_names_the_claim_in_both_keys():
    """The claim also stands under `id` and the reason under `detail`, for programs that read those."""
    w = next(x for x in scrutinise([distance_row()]) if x["code"] == UNVALIDATED_DISTANCE)
    assert w["claim"] == w["id"] == "P1_the_pose_is_close_to_the_crystal"
    assert w["why"] == w["detail"]


def test_a_claim_without_an_id_is_called_by_its_columns():
    (w,) = scrutinise([distance_row(id="", x="d.rmsd", y="d.rmsd")])
    assert w["claim"] == "d.rmsd ~ d.rmsd"
