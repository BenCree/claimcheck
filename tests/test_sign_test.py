"""`sign_test`: claims such as "the correction lowers the error on most targets".

Every unit (here a target) counts once, as a yes or a no. The estimate is the share of yes, and its
interval comes from drawing the units again and again. The p says how often a fair coin would give a
split at least as uneven. It is a sum of whole numbers over 2**n, so the tests compare it exactly.
"""

from __future__ import annotations

from pathlib import Path

from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE, check, sign_test_p

VARS = (
    '[[variables]]\ndataset = "d"\nname = "unit"\nunit = "1"\n\n[[variables]]\ndataset = "d"\nname = "v"\nunit = "1"\n'
)


def project(tmp_path: Path, values: list, rels: str, units: list | None = None) -> Path:
    units = units or [f"u{i}" for i in range(len(values))]
    lines = ["unit,v"] + [f"{u},{v}" for u, v in zip(units, values, strict=True)]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "s"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + VARS
        + "\n"
        + rels
    )
    return tmp_path


def rel(rid: str, claimed=None, rng=None, extra: str = "", unit: str = "unit") -> str:
    s = f'[[relationships]]\nid = "{rid}"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "sign_test"\n'
    if unit:
        s += f'resampling_unit = "{unit}"\n'
    if claimed is not None:
        s += f"claimed = {claimed}\n"
    if rng is not None:
        s += f"claimed_range = [{rng[0]}, {rng[1]}]\n"
    return s + extra + "\n"


def verdicts(tmp_path: Path, values: list, rels: str, units: list | None = None) -> dict:
    return {r["id"]: r for r in check(project(tmp_path, values, rels, units))["relationships"]}


def ones_and_zeros(k: int, n: int) -> list[int]:
    return [1] * k + [0] * (n - k)


# ── the exact p ───────────────────────────────────────────────────────────────


def test_the_exact_p_is_integer_arithmetic():
    assert sign_test_p(9, 10) == 22 / 1024  # 2 * (C(10,9) + C(10,10)) / 2**10 = 0.021484375
    assert sign_test_p(1, 10) == 22 / 1024  # two-sided: the other tail is the same number
    assert sign_test_p(5, 10) == 1.0  # the doubled tail exceeds 1 and is capped
    assert sign_test_p(14, 15) == 32 / 32768  # 2 * (C(15,14) + C(15,15)) / 2**15 = 0.0009765625
    assert sign_test_p(10, 10) == 2 / 1024
    assert sign_test_p(0, 0) is None and sign_test_p(3, 2) is None


# ── 9 of 10 ──────────────────────────────────────────────────────────────────


def test_nine_of_ten(tmp_path):
    """Ten units give 0.9 with an interval of [0.7, 1.0]. For ten draws at 0.9 the chance of six or
    fewer is 0.013 and that of seven or fewer is 0.070, so the lower 2.5% end at 0.7.

    "At least three quarters" cannot be decided, because 0.75 lies inside the interval. "Most" means
    more than half, and that agrees. A claim of 0.5 is refuted, which fits the p of 0.0215.
    """
    v = verdicts(
        tmp_path,
        ones_and_zeros(9, 10),
        rel("quarter", rng=[0.75, 1.0]) + rel("most", rng=[0.5, 1.0]) + rel("half", claimed=0.5),
    )
    for r in v.values():
        assert r["estimate"] == 0.9 and r["n_success"] == 9 and r["n_units"] == 10 and r["n_ties_dropped"] == 0
        assert r["p_value"] == 22 / 1024 and "exact two-sided binomial" in r["p_method"]
        assert r["ci_lo"] == 0.7 and r["ci_hi"] == 1.0
        assert r["event"] == "true" and r["event_source"] == "detected"
        assert r["r_squared"] is None
    assert v["quarter"]["verdict"] == UNVERIFIABLE and "straddles" in v["quarter"]["why"]
    assert v["most"]["verdict"] == AGREES
    assert v["half"]["verdict"] == REFUTED
    assert "(9 of 10 unit(s) count as yes, exact two-sided binomial p = 0.0215 against 0.5)" in v["most"]["why"]


# ── 5 of 10 ──────────────────────────────────────────────────────────────────


def test_five_of_ten(tmp_path):
    """Five of ten is what a fair coin gives, so p is 1. The interval is [0.2, 0.8], the 2.5% and the
    97.5% point of ten fair tosses.

    "At least three quarters" is not refuted, because the interval reaches above 0.75. A claim of 0.5
    lies inside and does not agree either: the interval is 0.6 wide, and for a share more than 0.5 is
    too wide unless the claim allows it. The third claim does.
    """
    v = verdicts(
        tmp_path,
        ones_and_zeros(5, 10),
        rel("quarter", rng=[0.75, 1.0])
        + rel("half", claimed=0.5)
        + rel("wide", claimed=0.5, extra="max_ci_width = 0.6\n"),
    )
    for r in v.values():
        assert r["estimate"] == 0.5 and r["p_value"] == 1.0 and r["n_success"] == 5 and r["n_units"] == 10
        assert r["ci_lo"] == 0.2 and r["ci_hi"] == 0.8
    assert v["quarter"]["verdict"] == UNVERIFIABLE and "straddles" in v["quarter"]["why"]
    assert v["half"]["verdict"] == UNVERIFIABLE and "0.6 wide, over the 0.5" in v["half"]["why"]
    assert v["wide"]["verdict"] == AGREES


# ── 14 of 15 ─────────────────────────────────────────────────────────────────


def test_fourteen_of_fifteen_agrees_with_most(tmp_path):
    """With 15 units the interval is [0.8, 1.0], which lies inside "at least three quarters". A claim
    that the correction helps on at most half of the targets is refuted. p = 32/32768 = 0.00098."""
    v = verdicts(
        tmp_path, ones_and_zeros(14, 15), rel("quarter", rng=[0.75, 1.0]) + rel("at_most_half", rng=[0.0, 0.5])
    )
    r = v["quarter"]
    assert (
        r["estimate"] == round(14 / 15, 6)
        and r["p_value"] == 32 / 32768
        and r["n_success"] == 14
        and r["n_units"] == 15
    )
    assert r["ci_lo"] == 0.8 and r["ci_hi"] == 1.0
    assert r["verdict"] == AGREES
    assert v["at_most_half"]["verdict"] == REFUTED


def test_the_other_direction_is_the_same_test(tmp_path):
    """1 of 15 (the correction raises the error on 14 of 15): the same p, the mirrored estimate and interval."""
    v = verdicts(tmp_path, ones_and_zeros(1, 15), rel("few", rng=[0.0, 0.25]))
    r = v["few"]
    assert r["estimate"] == round(1 / 15, 6) and r["p_value"] == 32 / 32768 and r["n_success"] == 1
    assert r["ci_lo"] == 0.0 and r["ci_hi"] == 0.2
    assert r["verdict"] == AGREES


# ── signed columns, ties and units ────────────────────────────────────────────


def test_a_signed_column_counts_its_sign_and_drops_zeros_as_ties(tmp_path):
    """12 values are positive, 2 are negative and 3 are exactly zero. A zero is neither yes nor no, so
    it is left out and counted, and 14 units remain."""
    values = [0.4] * 12 + [-1.5] * 2 + [0.0] * 3
    v = verdicts(tmp_path, values, rel("pos", rng=[0.5, 1.0]))
    r = v["pos"]
    assert r["event"] == "positive" and r["event_source"] == "detected"
    assert r["n_ties_dropped"] == 3 and r["n_units"] == 14 and r["n_success"] == 12 and r["n_rows"] == 17
    assert r["estimate"] == round(12 / 14, 6) and r["p_value"] == sign_test_p(12, 14)
    assert r["verdict"] == AGREES


def test_several_rows_per_unit_resolve_to_the_majority_sign(tmp_path):
    """Ten units have two pluses and a minus, two units have two minuses and a plus. That is 10 of 12
    units, and not 22 of 36 rows. A thirteenth unit has one of each. It is a tie and is left out, and it
    is counted apart from rows that are zero."""
    values, units = [], []
    for u in range(12):
        signs = (1.0, 1.0, -1.0) if u < 10 else (-1.0, -1.0, 1.0)
        values += list(signs)
        units += [f"t{u}"] * 3
    values += [2.0, -2.0]
    units += ["t12", "t12"]
    v = verdicts(tmp_path, values, rel("maj", rng=[0.5, 1.0]), units)
    r = v["maj"]
    assert r["n_rows"] == 38 and r["n_units"] == 12 and r["n_success"] == 10
    assert r["n_unit_ties_dropped"] == 1 and r["n_ties_dropped"] == 0
    assert r["estimate"] == round(10 / 12, 6) and r["p_value"] == sign_test_p(10, 12)
    assert "majority sign" in r["unit_value"] and "up to 3 rows per unit" in r["unit_value"]
    assert r["verdict"] == AGREES


def test_all_ties_is_unverifiable_with_zero_units(tmp_path):
    """Every unit has as many rows for as against, so nothing is left to count. The claim gets a row
    that says why, and no error that would stop the other claims."""
    values = [1.0, -1.0] * 6
    units = [f"t{i // 2}" for i in range(12)]
    v = verdicts(tmp_path, values, rel("tied", rng=[0.5, 1.0]), units)
    r = v["tied"]
    assert r["verdict"] == UNVERIFIABLE and "n_units is 0" in r["why"]
    assert r["n_units"] == 0 and r["n_unit_ties_dropped"] == 6 and r["n_success"] == 0
    assert r.get("p_value") is None and r.get("estimate") is None


def test_all_zeros_declared_signed_is_all_ties(tmp_path):
    """A column of zeros is read as "no" in every row. With `event = "positive"` the zeros are ties, and
    no unit is left."""
    v = verdicts(
        tmp_path,
        [0] * 8,
        rel("as_bool", rng=[0.0, 0.5]) + rel("as_sign", rng=[0.0, 0.5], extra='event = "positive"\n'),
    )
    assert v["as_bool"]["event"] == "true" and v["as_bool"]["n_units"] == 8 and v["as_bool"]["n_success"] == 0
    assert v["as_bool"]["verdict"] == AGREES
    assert v["as_sign"]["event"] == "positive" and v["as_sign"]["event_source"] == "declared"
    assert (
        v["as_sign"]["n_units"] == 0
        and v["as_sign"]["n_ties_dropped"] == 8
        and v["as_sign"]["verdict"] == UNVERIFIABLE
    )


def test_boolean_words_are_read_and_missing_values_are_dropped(tmp_path):
    v = verdicts(tmp_path, ["True"] * 9 + ["false"] + ["", "NA"], rel("words", rng=[0.5, 1.0]))
    r = v["words"]
    assert r["event"] == "true" and r["n_units"] == 10 and r["n_success"] == 9 and r["dropped"] == 2
    assert r["p_value"] == 22 / 1024


def test_a_column_that_is_neither_boolean_nor_numeric_is_refused(tmp_path):
    v = verdicts(tmp_path, [1, 1, "cat", 0, 1], rel("text", rng=[0.5, 1.0]))
    r = v["text"]
    assert r["verdict"] == UNVERIFIABLE
    assert "neither boolean nor numeric" in r["why"] and "'cat'" in r["why"] and "row 3" in r["why"]
    assert r.get("estimate") is None


def test_an_unknown_event_is_refused(tmp_path):
    v = verdicts(tmp_path, ones_and_zeros(9, 10), rel("bad", rng=[0.5, 1.0], extra='event = "negative"\n'))
    assert v["bad"]["verdict"] == UNVERIFIABLE and "event = 'negative'" in v["bad"]["why"]


def test_two_units_have_no_interval(tmp_path):
    v = verdicts(tmp_path, [1, 1], rel("two", rng=[0.5, 1.0]))
    assert v["two"]["verdict"] == UNVERIFIABLE and "fewer than 3 independent units" in v["two"]["why"]
    assert v["two"]["n_units"] == 2


def test_without_a_resampling_unit_each_row_is_a_unit(tmp_path):
    v = verdicts(tmp_path, ones_and_zeros(9, 10), rel("rows", rng=[0.5, 1.0], unit=""))
    r = v["rows"]
    assert r["resampling_unit"] is None and r["n_units"] == 10 and r["p_value"] == 22 / 1024
    assert "over 10 row(s)" in r["p_method"]


def test_kind_must_be_value(tmp_path):
    rels = (
        '[[relationships]]\nid = "mismatch"\nx = "d.v"\ny = "d.v"\nkind = "correlation"\nmethod = "sign_test"\n'
        'claimed = 0.9\nresampling_unit = "unit"\n'
    )
    v = verdicts(tmp_path, ones_and_zeros(9, 10), rels)
    assert v["mismatch"]["verdict"] == UNVERIFIABLE and "computes a value" in v["mismatch"]["why"]


# ── a share of exactly 1 ─────────────────────────────────────────────────────


def test_a_fraction_of_all_true_agrees_with_a_range_of_exactly_one(tmp_path):
    """If every value is true, every resample gives 1.0 and the interval is [1.0, 1.0]. That is the
    narrowest interval there is and not a missing one, so it agrees with a claimed [1.0, 1.0]."""
    rels = (
        '[[relationships]]\nid = "all"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "fraction"\n'
        'resampling_unit = "unit"\nclaimed_range = [1.0, 1.0]\n\n'
        '[[relationships]]\nid = "all_sign"\nx = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "sign_test"\n'
        'resampling_unit = "unit"\nclaimed_range = [1.0, 1.0]\n'
    )
    v = verdicts(tmp_path, [1] * 12, rels)
    assert v["all"]["ci_lo"] == 1.0 and v["all"]["ci_hi"] == 1.0 and v["all"]["verdict"] == AGREES
    assert v["all_sign"]["verdict"] == AGREES and v["all_sign"]["p_value"] == 2 / 4096
