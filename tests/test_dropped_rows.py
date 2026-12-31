"""Tests of rows that cannot be used as they are: rows that name no unit, and rows without a usable value.

A row with a value and no unit refuses the claim, because dropping it could hide what it shows. A row without a usable
value is dropped, and the line with the verdict says how many there were.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path

import pytest

from claimcheck import relate
from claimcheck.datasets import load
from claimcheck.figures import pairs_for
from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE

VALUE = 'x = "d.v"\ny = "d.v"\nkind = "value"\n'
MEAN = VALUE + 'method = "mean"\nclaimed_range = [-inf, inf]\n'
SIGN = VALUE + 'method = "sign_test"\nevent = "positive"\nclaimed_range = [0.0, 1.0]\n'
CORR = 'x = "d.w"\ny = "d.v"\nkind = "correlation"\nmethod = "pearson"\nclaimed_range = [-1.0, 1.0]\n'
COUNT = VALUE + 'method = "binomial_count"\nclaimed_range = [0.0, 1.0]\n'
TOPN = 'x = "d.v"\ny = "d.w"\nkind = "value"\nmethod = "topn_recovery"\nclaimed_range = [0.0, 1.0]\n'
POOLED = VALUE + 'method = "pooled_sd"\ngroup = "g"\nclaimed_range = [0.0, 9.0]\n'


def project(tmp_path: Path, rows: list[tuple], body: str) -> Path:
    """A project with one claim about a table. A row is given as (label, v, w). In the file the label comes last, and
    None gives a line that ends before it."""
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "d.csv").write_text(
        "v,w,g\n" + "".join(",".join(str(c) for c in (v, w, g) if c is not None) + "\n" for g, v, w in rows)
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n\n'
        + "".join(f'[[variables]]\ndataset = "d"\nname = "{c}"\nunit = "1"\n\n' for c in "vw")
        + '[[relationships]]\nid = "C1"\n'
        + ("" if "group =" in body else 'resampling_unit = "g"\n')
        + body
    )
    return tmp_path


def one(tmp_path: Path, rows: list[tuple], body: str) -> dict:
    (r,) = relate.check(project(tmp_path, rows, body))["relationships"]
    return r


def clustered(n_units: int, rows_each: int, seed: int, label=lambda k, i: f"g{k}") -> list[tuple]:
    rng = random.Random(seed)
    out = []
    for k in range(n_units):
        centre = rng.gauss(0.5, 1)
        out += [
            (label(k, i), round(centre + rng.gauss(0, 0.2), 6), round(rng.gauss(0, 1), 6)) for i in range(rows_each)
        ]
    return out


NUMBERS = ("estimate", "ci_lo", "ci_hi", "n_units", "verdict")
GROUPS = clustered(10, 4, seed=1)
FLAGS = [(f"g{i}", int(i % 3 > 0), i % 2) for i in range(40)]  # an exact count takes one row per unit
#: For every function that reads the rows of one table: a claim, the table, and a (v, w) that the claim cannot use.
READERS = {
    "mean": (MEAN, GROUPS, ("n/a", 0)),
    "pearson": (CORR, GROUPS, (1, "n/a")),
    "sign_test": (SIGN, GROUPS, (0, 0)),
    "binomial_count": (COUNT, FLAGS, ("", 0)),
    "topn_recovery": (TOPN, FLAGS, (1, "")),
    "pooled_sd": (POOLED, GROUPS, None),
}


# ---------------------------------------------------------------------------------------- rows that name no unit


@pytest.mark.parametrize("reader", READERS)
def test_a_usable_row_without_a_label_refuses_the_claim(tmp_path, reader):
    body, labelled, _ = READERS[reader]
    assert one(tmp_path / "labelled", labelled, body)["verdict"] == AGREES
    # Three rows without a label: an empty cell, a cell with spaces, and a line that ends too early.
    r = one(tmp_path / "some", [*labelled, ("", 1, 1), ("  ", 1, 1), (None, 1, 1)], body)
    assert (
        r["verdict"] == UNVERIFIABLE and r["status"] == "untested" and not {"estimate", "ci_lo", "p_value"} & r.keys()
    )
    assert f"3 of {len(labelled) + 3} usable row(s) have no 'g' label" in r["why"], r["why"]
    assert (
        "a case that belongs to no group is a group of its own" in r["why"]
        and "leave them out of the file on purpose" in r["why"]
    )
    # No row has a label.
    r = one(tmp_path / "none", [("", v, w) for _, v, w in labelled], body)
    assert r["verdict"] == UNVERIFIABLE and f"is EMPTY in all {len(labelled)} usable row(s)" in r["why"], r["why"]


@pytest.mark.parametrize("claim", ["claimed_range = [0.9, 1.0]", "claimed = 1.0"])
@pytest.mark.parametrize("method", ["fraction", "sign_test", "binomial_count"])
def test_failures_without_a_label_are_not_hidden(tmp_path, method, claim):
    """40 passes support the claim. When 10 failures without a label are added it is refused, because dropping them
    would hide that 10 of 50 failed."""
    body, passes = f'{VALUE}method = "{method}"\n{claim}\n', [(f"g{i}", 1, 0) for i in range(40)]
    assert one(tmp_path / "passes", passes, body)["verdict"] == AGREES
    r = one(tmp_path / "both", passes + [("", 0, 0)] * 10, body)
    assert r["verdict"] == UNVERIFIABLE and "10 of 50 usable row(s)" in r["why"], r["why"]


@pytest.mark.parametrize("reader", [r for r, (_, _, unusable) in READERS.items() if unusable])
def test_a_label_is_not_missed_on_a_row_the_claim_cannot_use(tmp_path, reader):
    """The row has no value, or an exact zero, which a sign test leaves out. Such a row is dropped anyway, so it needs
    no label. `pooled_sd` is not tested here, because it refuses a table with a value that it cannot use."""
    body, labelled, unusable = READERS[reader]
    got, want = one(tmp_path / "with", [*labelled, ("", *unusable)], body), one(tmp_path / "without", labelled, body)
    assert [got[k] for k in NUMBERS] == [want[k] for k in NUMBERS] and got["verdict"] == AGREES, got["why"]


@pytest.mark.parametrize("body", [MEAN, SIGN, CORR], ids=["mean", "sign_test", "pearson"])
def test_a_label_with_a_stray_space_is_the_same_unit(tmp_path, body):
    """Half of the rows are typed with a space after the label. Taken for ten units and not five, they would give an
    interval that is too narrow."""
    clean = clustered(5, 6, seed=2)
    spaced = clustered(5, 6, seed=2, label=lambda k, i: f"g{k}" + " " * (i % 2))
    got, want = one(tmp_path / "spaced", spaced, body), one(tmp_path / "clean", clean, body)
    assert got["n_units"] == 5 and {k: got[k] for k in NUMBERS} == {k: want[k] for k in NUMBERS}


def stratified(p: Path, fr: list, de: list) -> dict:
    """The verdict on a claim that reads two tables: the frames of a simulation (replica, well) and energy differences
    (increment, value)."""
    p.mkdir()
    (p / "f.csv").write_text("rep,well\n" + "".join(f"{a},{b}\n" for a, b in fr))
    (p / "e.csv").write_text("inc,ddg\n" + "".join(f"{a},{b}\n" for a, b in de))
    (p / "context.toml").write_text(
        '[project]\nname = "t"\n\n[[datasets]]\nid = "f"\norigin = "computed"\nfiles = ["f.csv"]\n\n'
        '[[datasets]]\nid = "e"\norigin = "computed"\nfiles = ["e.csv"]\n\n'
        '[[variables]]\ndataset = "f"\nname = "well"\nunit = "1"\n\n[[variables]]\ndataset = "e"\nname = "ddg"\nunit = "kcal/mol"\n\n'
        '[[relationships]]\nid = "S1"\nx = "f.well"\ny = "e.ddg"\nkind = "value"\nmethod = "stratified_dF"\nkT = 0.593\n'
        'resampling_unit = "rep"\ny_resampling_unit = "inc"\nclaimed_range = [-inf, inf]\n'
    )
    (r,) = relate.check(p)["relationships"]
    return r


def test_stratified_units_follow_the_same_rules_on_both_tables(tmp_path):
    """`stratified_dF` reads two tables and resamples each over its own unit. A frame in neither of the two wells has
    no part in the estimate, so it needs no label."""
    rng = random.Random(3)
    frames = [(f"r{k}", int(rng.random() < 0.3)) for k in range(6) for _ in range(20)]
    deltas = [(f"i{k}", round(1.0 + rng.gauss(0, 0.3), 5)) for k in range(6) for _ in range(3)]
    want = stratified(tmp_path / "clean", frames, deltas)
    # Spaces beside the labels change nothing, and neither do five frames in another well without a label.
    got = stratified(
        tmp_path / "same",
        [(a + " " * (i % 2), b) for i, (a, b) in enumerate(frames)] + [("", 2)] * 5,
        [(" " * (i % 2) + a, b) for i, (a, b) in enumerate(deltas)],
    )
    assert {k: got[k] for k in (*NUMBERS, "n_units_y")} == {k: want[k] for k in (*NUMBERS, "n_units_y")} and got[
        "n_units"
    ] == 6
    assert (got["n_rows"], got["n_other"]) == (125, 5)
    # A frame in one of the two wells needs a label, and so does every energy.
    for name, more, more_y, said in (
        ("x", [("", 1)] * 4, [], "4 of 124 usable row(s) have no 'rep' label"),
        ("y", [], [(" ", 9.0)] * 5, "5 of 23 usable row(s) have no 'inc' label"),
    ):
        r = stratified(tmp_path / name, frames + more, deltas + more_y)
        assert r["verdict"] == UNVERIFIABLE and "ci_lo" not in r and said in r["why"], r["why"]


def test_the_figure_of_a_refused_claim_has_its_points_and_no_unit_nobody_declared(tmp_path):
    root = project(tmp_path, clustered(6, 4, seed=4) + [("", 9.0, 9.0)] * 2, CORR)
    ctx = tomllib.loads((root / "context.toml").read_text())
    (claim,) = relate.check(root)["relationships"]
    pairs, clusters, *_ = pairs_for(root, ctx, claim, {"d": load(root, ctx["datasets"][0])})
    assert claim["verdict"] == UNVERIFIABLE and len(pairs) == 26 and clusters is None


# -------------------------------------------------------------------- dropped rows are counted beside the verdict


def potencies(n: int, censored: int, seed: int = 5) -> list[tuple]:
    """`n` compounds. The `censored` weakest of them are written as "<6.7", as an assay does with a value below its
    limit."""
    rng = random.Random(seed)
    vals = sorted((round(rng.gauss(5.5, 1.1), 4) for _ in range(n)), reverse=True)
    return [(f"c{i}", v if i < n - censored else "<6.7", 0) for i, v in enumerate(vals)]


def test_a_heavily_censored_column_says_so_in_the_verdict_line(tmp_path):
    """The mean of all 300 values is about 5.5. Only the 36 largest are numbers, and their mean is 7.5, so a reader has
    to see how many are missing."""
    r = one(
        tmp_path, potencies(300, 264), MEAN.replace("claimed_range = [-inf, inf]", "claimed = 7.4\nmax_ci_width = 1.0")
    )
    assert r["verdict"] == AGREES and (r["n_rows"], r["dropped"]) == (36, 264)
    assert r["why"].endswith(". 264 of 300 rows dropped: no usable value, for example v = '<6.7'"), r["why"]


def test_the_command_line_prints_the_drop(tmp_path, capsys):
    root = project(tmp_path, potencies(300, 264), MEAN)
    assert relate.main([str(root), str(tmp_path / "out.json")]) == 0
    assert "264 of 300 rows dropped" in capsys.readouterr().out


def test_undefined_on_what_is_left_also_says_what_was_dropped(tmp_path):
    rows = [(f"g{i}", 1.5 if i < 4 else "nd", i) for i in range(30)]
    r = one(tmp_path, rows, CORR)
    assert (
        r["verdict"] == UNVERIFIABLE
        and "undefined on 4 usable pair(s)" in r["why"]
        and "26 of 30 rows dropped" in r["why"]
    ), r["why"]


def test_a_drop_is_said_after_a_reason_that_is_a_sentence_already(tmp_path):
    """The reason ends in a full stop already, and no second one is added."""
    rows = [(f"g{i}", 1, 0) for i in range(40)] + [("g0", "n/a", 0)]
    r = one(tmp_path, rows, MEAN.replace("claimed_range = [-inf, inf]", "claimed = 1.0000001"))
    assert r["verdict"] == REFUTED and r["why"].endswith(
        "at full precision. 1 of 41 rows dropped: no usable value, for example v = 'n/a'"
    ), r["why"]


def test_a_dropped_row_is_said_with_its_column_and_a_value_that_is_no_number(tmp_path):
    """A decimal comma in quotes loses the whole column, and the reader has to see it. An empty cell is the example
    only if there is no other."""
    rows = [(f"g{i}", "", i) if i == 0 else (f"g{i}", f'"-7,9{i}"', i) for i in range(9)]
    r = one(tmp_path / "comma", rows, CORR)
    assert r["why"].endswith("9 of 9 rows dropped: no usable value, for example v = '-7,91'"), r["why"]
    r = one(tmp_path / "empty", [*GROUPS, ("g1", 1, "")], CORR)
    assert r["why"].endswith("1 of 41 rows dropped: no usable value, for example w is empty"), r["why"]
    assert not [k for k in r if k.startswith("_")]


def test_an_exact_count_says_it_once(tmp_path):
    """The sentence for an exact count names the dropped rows already, so they are not named again."""
    missing = [(f"m{i}", "", "") for i in range(3)]
    for name, body in (("count", COUNT), ("topn", TOPN)):
        r = one(tmp_path / name, FLAGS + missing, body)
        assert r["dropped"] == 3 and "3 dropped as missing" in r["why"] and "rows dropped" not in r["why"], r["why"]
    # Every compound is on the shortlist here, so there is no such sentence, and the number is added.
    r = one(tmp_path / "every", [(g, v, 1) for g, v, _ in FLAGS] + missing, TOPN)
    assert "the table cannot show recovery" in r["why"] and "3 of 43 rows dropped" in r["why"], r["why"]
