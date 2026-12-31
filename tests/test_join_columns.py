"""A claim over two tables has to read each column from the table that it names.

A row that is joined from two tables keeps one value for each column name. If calc.csv and exp.csv both
have a column `dG`, the claim `calc.dG ~ exp.dG` would compare calc.dG with itself and find a perfect
correlation. So such a claim is refused, and the reason names the column to rename.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path

import pytest

from claimcheck import relate, validate
from claimcheck.datasets import load
from claimcheck.figures import pairs_for
from claimcheck.relate import AGREES, UNVERIFIABLE


def two_tables(
    tmp_path: Path, claim: str, exp_name: str = "dG", calc_extra: dict[str, str] | None = None, unit_in: str = "calc"
) -> Path:
    """A project with one claim over a calculated and a measured table of the same 80 ligands.

    calc.csv has lig, x and dG, and exp.csv has lig, `exp_name` and old. The two free energies correlate
    at about 0.74. The family `fam`, four ligands each, stands in the table that `unit_in` names, and
    `calc_extra` adds copies of calc's columns under new names.
    """
    tmp_path.mkdir(exist_ok=True)
    rng = random.Random(2)
    truth = [rng.gauss(-8, 1.5) for _ in range(80)]
    calc = {
        "lig": [f"L{i}" for i in range(80)],
        "x": [round(v + rng.gauss(0, 1), 4) for v in truth],
        "dG": [round(v + rng.gauss(0, 1.5), 4) for v in truth],
    }
    exp = {
        "lig": calc["lig"],
        exp_name: [round(v + rng.gauss(0, 0.8), 4) for v in truth],
        "old": [round(v + rng.gauss(0, 3), 4) for v in truth],
    }
    (calc if unit_in == "calc" else exp)["fam"] = [f"F{i // 4}" for i in range(80)]
    for new, src in (calc_extra or {}).items():
        calc[new] = calc[src]
    for name, cols in (("calc", calc), ("exp", exp)):
        (tmp_path / f"{name}.csv").write_text(
            "\n".join([",".join(cols)] + [",".join(str(c[i]) for c in cols.values()) for i in range(80)]) + "\n"
        )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "j"\n\n'
        + "".join(f'[[datasets]]\nid = "{n}"\norigin = "computed"\nfiles = ["{n}.csv"]\n\n' for n in ("calc", "exp"))
        + "".join(
            f'[[variables]]\ndataset = "{d}"\nname = "{c}"\nunit = "kcal/mol"\n\n'
            for d, c in {("calc", "x"), ("calc", "dG"), ("exp", exp_name), ("exp", "old"), ("calc", "old")}
        )
        + f'[[relationships]]\nid = "C1"\njoin = "lig"\nresampling_unit = "fam"\n{claim}\n'
    )
    return tmp_path


def adjudicate(root: Path) -> dict:
    (r,) = relate.check(root)["relationships"]
    return r


def errors(root: Path) -> list[tuple[str, str]]:
    """What `validate` finds, as pairs of the key and the kind of mistake."""
    return [(p["key"], p["category"]) for p in validate.validate(root)["problems"] if p["code"] == "error"]


CORR = 'x = "calc.{x}"\ny = "exp.{y}"\nkind = "correlation"\nmethod = "pearson"\nclaimed = {c}'


@pytest.mark.parametrize("x", ["dG", "x"], ids=["x-and-y-share-a-name", "x-does-not"])
def test_a_y_that_is_in_both_tables_is_refused_and_named(tmp_path, x):
    root = two_tables(tmp_path, CORR.format(x=x, y="dG", c=1.0))
    r = adjudicate(root)
    assert r["verdict"] == UNVERIFIABLE and r["spec_error"] and r["spec_error_key"] == "y", r["why"]
    assert "'dG' is a column of calc as well as of exp" in r["why"] and "Rename" in r["why"] and "estimate" not in r
    assert errors(root) == [("y", "join_collision")]
    assert relate.main([str(root), str(tmp_path / "o.json")]) == 1 and validate.main([str(root), "--check"]) == 1


@pytest.mark.parametrize("unit_in", ["calc", "exp"])
def test_the_same_data_under_two_names_is_adjudicated(tmp_path, unit_in):
    """This is what the refusal asks for. The resampling unit may stand in either table."""
    root = two_tables(tmp_path, CORR.format(x="dG", y="dG_exp", c=0.74), exp_name="dG_exp", unit_in=unit_in)
    r = adjudicate(root)
    assert r["verdict"] == AGREES and 0.6 < r["estimate"] < 0.85 and r["n_units"] == 20 and errors(root) == [], r[
        "why"
    ]


def test_a_shared_column_the_claim_does_not_read_from_the_right_is_no_reason_to_refuse(tmp_path):
    """Both tables have `dG`, but this claim reads it from calc alone, so there is nothing to confuse."""
    root = two_tables(tmp_path, CORR.format(x="dG", y="old", c=0.3))
    r = adjudicate(root)
    assert r["verdict"] != UNVERIFIABLE and errors(root) == []
    assert r["estimate"] == pytest.approx(relate.pearson(*zip(*joined(root, "dG", "old"), strict=True)), abs=1e-6)


def joined(root: Path, x: str, y: str) -> list[tuple[float, float]]:
    """A column of calc and a column of exp, put together here and not by `relate`."""
    ctx = tomllib.loads((root / "context.toml").read_text())
    left, right = (load(root, d)["rows"] for d in ctx["datasets"])
    by = {r["lig"]: r for r in right}
    return [(float(r[x]), float(by[r["lig"]][y])) for r in left]


def test_a_baseline_that_is_in_both_tables_is_refused_as_well(tmp_path):
    claim = 'x = "calc.x"\ny = "exp.dG_exp"\nbaseline = "exp.old"\nkind = "correlation"\nmethod = "pearson_difference"\nclaimed_range = [-2.0, 2.0]'
    clean = two_tables(tmp_path / "clean", claim, exp_name="dG_exp")
    shadowed = two_tables(tmp_path / "shadowed", claim, exp_name="dG_exp", calc_extra={"old": "x"})
    assert adjudicate(clean)["verdict"] == AGREES and errors(clean) == []
    r = adjudicate(shadowed)
    assert (
        r["verdict"] == UNVERIFIABLE
        and r["spec_error_key"] == "baseline"
        and "'old' is a column of calc as well as of exp" in r["why"]
    )
    assert errors(shadowed) == [("baseline", "join_collision")]


@pytest.mark.parametrize("x, y, missing", [("old", "dG_exp", "calc.old"), ("x", "dG", "exp.dG")])
def test_a_column_is_not_borrowed_from_the_other_table(tmp_path, x, y, missing):
    """calc has no `old` and exp has no `dG`, but in both cases the other table has one."""
    r = adjudicate(two_tables(tmp_path, CORR.format(x=x, y=y, c=0.5), exp_name="dG_exp"))
    assert r["verdict"] == UNVERIFIABLE and r["spec_error"] and missing in r["why"], r["why"]


def test_no_figure_is_drawn_of_the_wrong_column(tmp_path):
    for name, exp_name, n in (("shadowed", "dG", 0), ("clean", "dG_exp", 80)):
        root = two_tables(tmp_path / name, CORR.format(x="dG", y=exp_name, c=0.6), exp_name=exp_name)
        ctx = tomllib.loads((root / "context.toml").read_text())
        pairs, *_ = pairs_for(root, ctx, adjudicate(root), {d["id"]: load(root, d) for d in ctx["datasets"]})
        assert len(pairs) == n


# ------------------------------------------------------------------------------------- a dataset of several files


def in_two_files(root: Path, table: str, without: str, first: bool, n: int = 5) -> Path:
    """Split a table into two files. The one with the first `n` rows has no column `without`, and `first`
    says whether it is listed first."""
    head, *body = (root / f"{table}.csv").read_text().splitlines()
    gone = head.split(",").index(without)
    short = [",".join(c for i, c in enumerate(line.split(",")) if i != gone) for line in [head, *body[:n]]]
    (root / "short.csv").write_text("\n".join(short) + "\n")
    (root / "long.csv").write_text("\n".join([head, *body[n:]]) + "\n")
    files = '"short.csv", "long.csv"' if first else '"long.csv", "short.csv"'
    toml = root / "context.toml"
    toml.write_text(toml.read_text().replace(f'files = ["{table}.csv"]', f"files = [{files}]"))
    return root


def points(root: Path) -> int:
    """How many points a figure of the claim would show."""
    ctx = tomllib.loads((root / "context.toml").read_text())
    return len(pairs_for(root, ctx, adjudicate(root), {d["id"]: load(root, d) for d in ctx["datasets"]})[0])


BASELINE = 'x = "calc.x"\ny = "exp.dG_exp"\nbaseline = "exp.old"\nkind = "correlation"\nmethod = "pearson_difference"\nclaimed_range = [-2.0, 2.0]'


@pytest.mark.parametrize("first", [True, False], ids=["short-header-first", "short-header-last"])
@pytest.mark.parametrize("key", ["y", "baseline"])
def test_a_shared_name_is_found_in_whichever_file_has_it(tmp_path, key, first):
    """Only one of calc's two files has the column. Looking at the first row alone could miss it."""
    if key == "y":
        root, column = two_tables(tmp_path, CORR.format(x="x", y="dG", c=1.0)), "dG"
    else:
        root, column = two_tables(tmp_path, BASELINE, exp_name="dG_exp", calc_extra={"old": "x"}), "old"
    in_two_files(root, "calc", column, first)
    r = adjudicate(root)
    assert r["verdict"] == UNVERIFIABLE and r["spec_error_key"] == key, r["why"]
    assert f"'{column}' is a column of calc as well as of exp" in r["why"]
    assert errors(root) == [(key, "join_collision")] and points(root) == 0


@pytest.mark.parametrize(
    "claim, table, column",
    [
        (
            'x = "calc.x"\ny = "calc.dG"\nkind = "correlation"\nmethod = "pearson"\nclaimed_range = [-1.0, 1.0]',
            "calc",
            "dG",
        ),
        (
            CORR.format(x="x", y="dG_exp", c=0.7).replace("claimed = 0.7", "claimed_range = [-1.0, 1.0]"),
            "exp",
            "dG_exp",
        ),
    ],
    ids=["one-table", "joined"],
)
def test_a_column_that_only_a_later_file_has_is_read_in_either_order(tmp_path, claim, table, column):
    """The five rows of the file without the column are left out, whichever file is listed first."""
    got = []
    for first in (True, False):
        root = in_two_files(two_tables(tmp_path / str(first), claim, exp_name="dG_exp"), table, column, first)
        r = adjudicate(root)
        assert (
            (r["verdict"], r["n_rows"], r["dropped"]) == (AGREES, 75, 5) and errors(root) == [] and points(root) == 75
        ), r["why"]
        got.append(r["estimate"])
    assert got[0] == got[1]


def test_no_figure_is_drawn_against_a_baseline_from_the_wrong_table(tmp_path):
    clean = two_tables(tmp_path / "clean", BASELINE, exp_name="dG_exp")
    shadowed = two_tables(tmp_path / "shadowed", BASELINE, exp_name="dG_exp", calc_extra={"old": "x"})
    assert (points(clean), points(shadowed)) == (80, 0)


def test_the_join_key_itself_may_be_the_y_of_a_claim(tmp_path):
    """The key stands in both tables too, but with the same value, so there is nothing to confuse."""
    root = two_tables(
        tmp_path, CORR.format(x="x", y="lig", c=0.0).replace("claimed = 0.0", "claimed_range = [-1.0, 1.0]")
    )
    for name in ("calc.csv", "exp.csv"):
        head, *body = (root / name).read_text().splitlines()
        # L17 becomes 17, because a claim needs a column of numbers.
        (root / name).write_text("\n".join([head, *(line[1:] for line in body)]) + "\n")
    (root / "context.toml").write_text(
        (root / "context.toml").read_text() + '\n[[variables]]\ndataset = "exp"\nname = "lig"\nunit = "1"\n'
    )
    r = adjudicate(root)
    assert r["verdict"] == AGREES and r["n_rows"] == 80 and errors(root) == [], r["why"]


# ------------------------------------------------------------------------------------- the unit label of a joined row


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_unit_label_missing_on_the_left_is_taken_from_the_right(tmp_path, blank):
    """Both tables have `fam`, and for half of the rows only exp has it filled in. The blank cell in calc
    must not hide the label in exp."""
    claim = CORR.format(x="x", y="dG_exp", c=0.7)
    whole = two_tables(tmp_path / "whole", claim, exp_name="dG_exp")
    patchy = two_tables(tmp_path / "patchy", claim, exp_name="dG_exp")
    fam = [line.split(",")[-1] for line in (patchy / "calc.csv").read_text().splitlines()]
    calc, exp = (patchy / "calc.csv").read_text().splitlines(), (patchy / "exp.csv").read_text().splitlines()
    (patchy / "exp.csv").write_text("\n".join(f"{line},{f}" for line, f in zip(exp, fam, strict=True)) + "\n")
    (patchy / "calc.csv").write_text(
        "\n".join(line.rpartition(",")[0] + f",{blank}" if 0 < i <= 40 else line for i, line in enumerate(calc)) + "\n"
    )
    got, want = adjudicate(patchy), adjudicate(whole)
    assert [got[k] for k in ("n_units", "n_rows", "dropped", "ci_lo", "ci_hi")] == [
        want[k] for k in ("n_units", "n_rows", "dropped", "ci_lo", "ci_hi")
    ]
    assert got["n_units"] == 20 and points(patchy) == 80


def test_a_row_labelled_in_neither_table_refuses_the_claim(tmp_path):
    root = two_tables(tmp_path, CORR.format(x="x", y="dG_exp", c=0.7), exp_name="dG_exp")
    lines = (root / "calc.csv").read_text().splitlines()
    (root / "calc.csv").write_text(
        "\n".join(line.rpartition(",")[0] + "," if 0 < i <= 8 else line for i, line in enumerate(lines)) + "\n"
    )
    r = adjudicate(root)
    assert r["verdict"] == UNVERIFIABLE and "8 of 80 usable row(s) have no 'fam' label" in r["why"], r["why"]
