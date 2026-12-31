"""Units of measurement, and the rule that says what makes a row a hit (`claimcheck.units`, `claimcheck.labels`).

kcal/mol and kJ/mol are one quantity with a factor between them, kcal/mol and nm are not. And a hit
rate means little without its rule: a pKD of 6 from SPR and a pIC50 of 6 from a cell assay are two
different statements. What cannot be converted or compared is refused, and never passed through.
"""

from __future__ import annotations

import pytest

from claimcheck.labels import LabelRule, UnusableLabelRule, rate
from claimcheck.units import UNITS, UnknownUnit, compatible, convert

# --------------------------------------------------------------------- units


def test_a_checked_conversion_converts():
    assert convert(1.0, "kcal/mol", "kJ/mol") == pytest.approx(4.184)
    assert convert(4.184, "kJ/mol", "kcal/mol") == pytest.approx(1.0)
    assert convert(1.0, "nm", "0.1 nm") == pytest.approx(10.0)
    assert convert(2.5, "ns", "ps") == pytest.approx(2500.0)


def test_the_same_unit_is_the_identity():
    assert convert(7.0, "kcal/mol", "kcal/mol") == 7.0


def test_an_unknown_unit_raises_rather_than_passing_the_value_through():
    """A conversion that returned its input unchanged would turn a mistake in the units into a number
    that looks right."""
    with pytest.raises(UnknownUnit):
        convert(1.0, "furlong", "nm")
    with pytest.raises(UnknownUnit):
        convert(1.0, "nm", "furlong")


def test_a_change_of_quantity_is_refused_by_name():
    """An energy in eV is per particle and one in kcal/mol is per mole. Going from one to the other
    takes Avogadro's number and is more than a change of unit, and the message has to say so."""
    with pytest.raises(UnknownUnit) as e:
        convert(1.0, "eV", "kcal/mol")
    assert "change of quantity" in str(e.value)


def test_a_declared_pair_with_no_checked_factor_is_refused():
    """Both are lengths and both are in the table, but nobody has written down a factor for the pair."""
    UNITS["fm"] = UNITS["nm"].__class__("fm", "length")
    try:
        with pytest.raises(UnknownUnit) as e:
            convert(1.0, "nm", "fm")
        assert "no checked factor" in str(e.value)
    finally:
        del UNITS["fm"]


def test_compatible_distinguishes_the_three_cases():
    ok, why = compatible("kcal/mol", "kJ/mol")
    assert ok and "factor" in why
    ok, why = compatible("kcal/mol", "0.1 nm")
    # Correlating an energy with a length is fine. The reader only has to be told that they are two quantities.
    assert ok and "different quantities" in why
    ok, why = compatible(None, "kcal/mol")
    assert not ok and "no unit declared" in why


# -------------------------------------------------------------------- labels


def test_a_rule_missing_its_assay_is_refused():
    """`assay` says how the value was measured. People leave it out, and it decides whether two hit
    rates may be compared."""
    with pytest.raises(UnusableLabelRule) as e:
        LabelRule(name="hit", assay="", endpoint="pKD", statement="pKD >= 6")
    assert "assay" in str(e.value)


def test_a_complete_rule_describes_itself():
    r = LabelRule(name="hit", assay="biophysical_binding", endpoint="pKD", statement="pKD >= 6.0 by SPR at 25 C")
    assert r.describe() == "hit (biophysical_binding, pKD)"


def test_rules_from_different_assays_are_not_comparable():
    """The same threshold on a pKD, once measured by SPR and once in a high-throughput screen."""
    spr = LabelRule(name="a", assay="biophysical_binding", endpoint="pKD", statement="pKD >= 6")
    hts = LabelRule(name="b", assay="hts_dose_response", endpoint="pKD", statement="pKD >= 6")
    ok, why = spr.comparable_to(hts)
    assert not ok and "different assays" in why


def test_rules_thresholding_different_endpoints_are_not_comparable():
    a = LabelRule(name="a", assay="cell_viability", endpoint="pIC50", statement="pIC50 >= 6")
    b = LabelRule(name="b", assay="cell_viability", endpoint="pKD", statement="pKD >= 6")
    ok, why = a.comparable_to(b)
    assert not ok and "thresholds" in why


def test_matching_rules_are_comparable():
    a = LabelRule(name="a", assay="biophysical_binding", endpoint="pKD", statement="pKD >= 6")
    b = LabelRule(name="b", assay="biophysical_binding", endpoint="pKD", statement="pKD >= 6.5")
    ok, why = a.comparable_to(b)
    assert ok and "biophysical_binding" in why


def test_a_rate_cannot_be_produced_without_its_rule():
    """`rate` returns the number together with its rule. A bare number would lose the rule in the next
    line of code."""
    r = LabelRule(name="hit", assay="biophysical_binding", endpoint="pKD", statement="pKD >= 6.0")
    out = rate(113, 621, r)
    assert out["rate"] == pytest.approx(113 / 621)
    assert out["label_rule"] == "hit (biophysical_binding, pKD)"
    assert out["label_assay"] == "biophysical_binding"
    assert out["label_statement"]


def test_a_rate_over_nothing_is_refused():
    r = LabelRule(name="hit", assay="a", endpoint="b", statement="c")
    with pytest.raises(ValueError):
        rate(0, 0, r)
    with pytest.raises(ValueError):
        rate(5, 3, r)
