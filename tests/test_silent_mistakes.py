"""Slips in a table or in `context.toml` that would give a verdict about something other than what was meant.

Each of them is refused, or the reason beside the verdict says what was done about it.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from claimcheck import figures, relate, validate
from claimcheck.datasets import DatasetError
from claimcheck.relate import AGREES, REFUTED, UNVERIFIABLE

ONE = '[[relationships]]\nid = "C1"\n'
MEAN = 'x = "d.v"\ny = "d.v"\nkind = "value"\nmethod = "mean"\n'
CORR = 'x = "calc.dG"\ny = "exp.pK"\nkind = "correlation"\nmethod = "pearson"\njoin = "mol"\n'


def project(
    root: Path,
    tables: dict[str, list[str]],
    claim: str,
    units: dict[str, str] | None = None,
    on_last_dataset: str = "",
) -> Path:
    """One claim over CSV files, which are given as their texts. Every column is declared, with the unit
    "1" unless `units` has another one for it."""
    root.mkdir(exist_ok=True)
    doc = '[project]\nname = "p"\n'
    for name, texts in tables.items():
        files = [f"{name}{i}.csv" for i in range(len(texts))]
        for file, text in zip(files, texts, strict=True):
            (root / file).write_text(text)
        doc += f'\n[[datasets]]\nid = "{name}"\norigin = "computed"\nfiles = {files}\n'
    doc += on_last_dataset
    for name, texts in tables.items():
        for column in {c.strip() for text in texts for c in text.split("\n")[0].split(",")}:
            doc += (
                f'\n[[variables]]\ndataset = "{name}"\nname = "{column}"\nunit = "{(units or {}).get(column, "1")}"\n'
            )
    (root / "context.toml").write_text(doc + "\n" + ONE + claim)
    return root


def one(*args, **kw) -> dict:
    (r,) = relate.check(project(*args, **kw))["relationships"]
    return r


def csv(header: str, rows) -> str:
    return "\n".join([header, *(",".join(map(str, r)) for r in rows)]) + "\n"


def gauss(seed: int, n: int) -> list[float]:
    rng = random.Random(seed)
    return [round(rng.gauss(0, 1), 4) for _ in range(n)]


# ------------------------------------------------------------------------------------------------- the rows of a file


def test_a_row_with_more_cells_than_the_header_is_refused(tmp_path):
    """With a decimal comma 0,4 is two cells. Reading only the first would give thirty zeros, and their
    mean lies in [0, 0.1]."""
    text = "mol,v\n" + "".join(f"m{i},0,{4 + i % 6}\n" for i in range(30))
    with pytest.raises(DatasetError, match=r"line 2 of d0\.csv has more cells than the header"):
        one(tmp_path, {"d": [text]}, MEAN + "claimed_range = [0.0, 0.1]\n")


def test_an_empty_cell_at_the_end_of_every_row_is_no_cell(tmp_path):
    """Spreadsheets write such cells."""
    r = one(
        tmp_path,
        {"d": [csv("mol,v", ((f"m{i}", v, "") for i, v in enumerate(gauss(1, 30))))]},
        MEAN + "claimed = 0.0\n",
    )
    assert r["verdict"] == AGREES and r["n_rows"] == 30


def test_two_columns_with_one_name_must_say_the_same(tmp_path):
    """Only the last of them would be read, and a claim about the first would get a verdict from it. A joined table
    often holds a column twice, and that is no mistake while both are the same. Neither is a row that ends before the
    second one, nor are the columns without a name that a comma at the end of the header makes."""
    claim = MEAN + "claimed = 0.0\n"
    values = gauss(1, 30)
    different = [(v, 1, v if i < 20 else v + 9, "") for i, v in enumerate(values)]
    with pytest.raises(DatasetError, match=r"line 22 of d0\.csv has different values in two columns named 'v'"):
        one(tmp_path / "different", {"d": [csv("v,w, v ,", different)]}, claim)
    alone = one(tmp_path / "alone", {"d": [csv("v,w,,", ((v, 1, "", "") for v in values))]}, claim)
    twice = [(v, 1, f" {v}", 1) for v in values[2:]]
    same = one(tmp_path / "same", {"d": [csv("v,w,v,w", [(values[0], 1), (values[1], 1, "", ""), *twice])]}, claim)
    assert alone["verdict"] == AGREES and same["ci_lo"] == alone["ci_lo"]


def test_a_file_that_is_listed_twice_is_read_once(tmp_path):
    root = project(tmp_path, {"d": [csv("v", ((v,) for v in gauss(1, 30)))]}, MEAN + "claimed = 0.0\n")
    (root / "context.toml").write_text(
        (root / "context.toml").read_text().replace("['d0.csv']", "['d0.csv', 'd0.csv']")
    )
    assert relate.check(root)["relationships"][0]["n_rows"] == 30


def test_a_space_beside_a_column_name_is_not_part_of_it(tmp_path):
    root = project(tmp_path, {"d": [csv("mol, v ", enumerate(gauss(1, 30)))]}, MEAN + "claimed = 0.0\n")
    assert relate.check(root)["relationships"][0]["verdict"] == AGREES and validate.validate(root)["problems"] == []


@pytest.mark.parametrize("word", ["NA", "nan", "NaN", "None", ""])
def test_a_label_that_says_there_is_none_is_no_unit(tmp_path, word):
    """If `NA` were a label, ten failures without a plate would count as one unit beside forty that
    passed."""
    rows = [(1, f"p{i}") for i in range(40)] + [(0, word)] * 10
    r = one(
        tmp_path,
        {"d": [csv("v,plate", rows)]},
        MEAN.replace("mean", "sign_test") + 'resampling_unit = "plate"\nclaimed_range = [0.9, 1.0]\n',
    )
    assert r["verdict"] == UNVERIFIABLE and "10 of 50 usable row(s) have no 'plate' label" in r["why"]


def test_sodium_is_a_label():
    """`Na` is an ion, and `NA` says that the value is missing."""
    assert [relate.unit_label({"ion": ion}, "ion") for ion in ("Na", "K ", "NA")] == ["Na", "K", ""]


# ------------------------------------------------------------------------------------------------- two tables

KEYS = [f"m{i}" for i in range(20)]
EXP = csv("mol,pK", zip(KEYS, gauss(2, 20), strict=True))


@pytest.mark.parametrize("swap", [False, True])
def test_a_file_without_the_join_key_refuses_the_claim(tmp_path, swap):
    parts = [
        csv("mol,dG", zip(KEYS[:10], gauss(1, 10), strict=True)),
        csv("ligand,dG", zip(KEYS[10:], gauss(3, 10), strict=True)),
    ]
    r = one(tmp_path, {"calc": parts[::-1] if swap else parts, "exp": [EXP]}, CORR + "claimed = 0.0\n")
    assert r["verdict"] == UNVERIFIABLE and "10 of 20 row(s) of calc have no 'mol'" in r["why"]


def test_two_blank_keys_are_not_a_pair(tmp_path):
    calc, exp = (
        csv(f"mol,{name}", [*zip(KEYS[:19], gauss(seed, 19), strict=True), ("", 0.5)])
        for name, seed in (("dG", 1), ("pK", 2))
    )
    r = one(tmp_path, {"calc": [calc], "exp": [exp]}, CORR + "claimed = 0.0\n")
    assert r["verdict"] == UNVERIFIABLE and "1 of 20 row(s) of calc have no 'mol'" in r["why"]


def test_the_rows_that_found_no_partner_are_said(tmp_path):
    """Of 23 predicted hits 17 were never measured. The other six are right, so the precision looks
    perfect, and the reason has to say how many rows are left out."""
    mol = [f"m{i}" for i in range(60)]
    measured = [i for i in range(60) if i < 6 or i >= 23]
    r = one(
        tmp_path,
        {
            "calc": [csv("mol,hit", ((m, int(i < 23)) for i, m in enumerate(mol)))],
            "exp": [csv("mol,binds", ((mol[i], int(i < 6)) for i in measured))],
        },
        'x = "calc.hit"\ny = "exp.binds"\nkind = "value"\nmethod = "precision"\njoin = "mol"\nclaimed_range = [0.8, 1.0]\n',
    )
    assert r["why"].endswith("17 of 60 rows of calc have no partner in the join")


def scaffolds(seed: int) -> dict[str, list[str]]:
    """Two columns with nothing in common over six scaffolds of ten compounds, whose names are in the second table."""
    rng = random.Random(seed)
    a, b = ([rng.gauss(0, 1) for _ in range(6)] for _ in range(2))
    return {
        "calc": [csv("mol,dG", ((f"m{i}", round(a[i // 10] + rng.gauss(0, 0.3), 4)) for i in range(60)))],
        "exp": [
            csv(
                "mol,pK,scaffold",
                ((f"m{i}", round(b[i // 10] + rng.gauss(0, 0.3), 4), f"s{i // 10}") for i in range(60)),
            )
        ],
    }


def test_the_unit_declared_on_the_second_table_is_used(tmp_path):
    """Without it the sixty compounds would count as independent, although they are only six scaffolds."""
    claim = CORR + "claimed_range = [0.0, 1.0]\n"
    r = one(tmp_path / "dataset", scaffolds(1), claim, on_last_dataset='resampling_unit = "scaffold"\n')
    stated = one(tmp_path / "claim", scaffolds(1), claim + 'resampling_unit = "scaffold"\n')
    assert r["resampling_unit"] == "scaffold" and r["n_units"] == 6
    assert [r[k] for k in ("ci_lo", "ci_hi", "verdict")] == [stated[k] for k in ("ci_lo", "ci_hi", "verdict")]


def test_the_two_tables_of_a_free_energy_keep_a_unit_each(tmp_path):
    frames = csv("rep,well", ((f"r{i % 4}", int(i % 5 == 0)) for i in range(200)))
    deltas = csv("inc,ddG", ((f"i{i // 3}", d) for i, d in enumerate(gauss(4, 15))))
    r = one(
        tmp_path,
        {"f": [frames], "h": [deltas]},
        'x = "f.well"\ny = "h.ddG"\nkind = "value"\nmethod = "stratified_dF"\nkT = 0.593\nclaimed_range = [-9.0, 9.0]\n',
        on_last_dataset='resampling_unit = "inc"\n',
    )
    assert (r["resampling_unit"], r["n_units"]) == (None, 200) and (r["y_resampling_unit"], r["n_units_y"]) == (
        "inc",
        5,
    )


# ------------------------------------------------------------------------------------- two units of measurement


def test_a_variance_in_another_unit_is_no_share_of_the_total(tmp_path):
    """The part has 95% of the variance of the total. With the total in kJ/mol it would seem to be 5%."""
    total, noise = gauss(1, 30), gauss(2, 30)
    table = {
        "d": [
            csv(
                "total,part",
                ((round(4.184 * t, 4), round(0.9 * t + 0.3 * e, 4)) for t, e in zip(total, noise, strict=True)),
            )
        ]
    }
    claim = 'x = "d.total"\ny = "d.part"\nkind = "value"\nmethod = "var_share"\nclaimed_range = [0.0, 0.5]\n'
    r = one(tmp_path, table, claim, units={"total": "kJ/mol", "part": "kcal/mol"})
    assert r["verdict"] == UNVERIFIABLE and "'kJ/mol'" in r["why"] and "'kcal/mol'" in r["why"]


def test_an_offset_in_another_unit_is_not_added(tmp_path):
    frames = csv("rep,well", ((f"r{i % 4}", i % 2) for i in range(40)))
    deltas = csv("ddG,ref", ((d, -4.184) for d in gauss(4, 12)))
    claim = 'x = "f.well"\ny = "h.ddG"\nkind = "value"\nmethod = "stratified_dF"\nkT = 0.593\noffset = "ref"\nclaimed_range = [-5.0, -3.0]\n'
    assert one(tmp_path / "same", {"f": [frames], "h": [deltas]}, claim)["verdict"] == AGREES
    r = one(tmp_path / "other", {"f": [frames], "h": [deltas]}, claim, units={"ddG": "kcal/mol", "ref": "kJ/mol"})
    assert r["verdict"] == UNVERIFIABLE and "offset = 'ref' is added to y" in r["why"]


# ------------------------------------------------------------------------------------- what the reason has to say


def test_ties_are_said(tmp_path):
    """For a sign test eight positive counts and 22 zeros are "8 of 8", so the reason names the 22."""
    r = one(
        tmp_path,
        {"d": [csv("v", [(2,)] * 8 + [(0,)] * 22)]},
        MEAN.replace("mean", "sign_test") + "claimed_range = [0.9, 1.0]\n",
    )
    assert r["why"].endswith("22 row(s) left out as ties: exactly 0")
    rows = [(s, f"u{k}") for k in range(8) for s in (1, 1)] + [(s, f"t{k}") for k in range(3) for s in (1, -1)]
    r = one(
        tmp_path,
        {"d": [csv("v,u", rows)]},
        MEAN.replace("mean", "sign_test") + 'resampling_unit = "u"\nclaimed_range = [0.9, 1.0]\n',
    )
    assert r["why"].endswith("3 u(s) left out as ties: as many rows for as against")


def test_a_fraction_of_percentages_says_how_it_read_them(tmp_path):
    claim = MEAN.replace("mean", "fraction") + "claimed_range = [0.9, 1.0]\n"
    r = one(tmp_path, {"d": [csv("v", ((45 + i,) for i in range(30)))]}, claim)
    assert r["estimate"] == 1.0 and r["why"].endswith(
        "30 value(s) are neither 0 nor 1, and 0.5 or more was read as true"
    )
    assert "neither 0 nor 1" not in one(tmp_path, {"d": [csv("v", ((int(i > 0),) for i in range(30)))]}, claim)["why"]


def test_a_pool_check_says_which_groups_it_did_not_see(tmp_path):
    values = iter(gauss(3, 25))
    rows = [(g, next(values)) for g, n in [("a", 3), ("b", 3), *((f"g{i}", 1) for i in range(19))] for _ in range(n)]
    r = one(tmp_path, {"d": [csv("g,v", rows)]}, MEAN.replace("mean", "pool_check") + 'group = "g"\nclaimed = 1\n')
    assert r["why"].startswith("pool_check over 2 g(s), 19 left out for a single value, on 4 degrees of freedom")


def test_a_range_the_wrong_way_round_is_no_range(tmp_path):
    """No interval fits into [1, -1], so a claim written like that could never agree, and most would be refuted."""
    table = {"d": [csv("v", ((v,) for v in gauss(1, 30)))]}
    r = one(tmp_path, table, MEAN + "claimed_range = [1.0, -1.0]\n")
    assert r["verdict"] == UNVERIFIABLE and "is not [lo, hi]" in r["why"]
    assert one(tmp_path, table, MEAN + "claimed_range = [3.0, 4.0]\n")["verdict"] == REFUTED


@pytest.mark.parametrize(
    "key, where", [("join", "claim"), ("resampling_unit", "claim"), ("resampling_unit", "dataset")]
)
def test_a_list_where_a_column_name_belongs_is_a_specification_error(tmp_path, key, where):
    tables = {"calc": [csv("mol,dG", enumerate(gauss(1, 9)))], "exp": [csv("mol,pK", enumerate(gauss(2, 9)))]}
    wrong = f'{key} = ["mol"]\n'
    claim = (CORR.replace('join = "mol"\n', "") if key == "join" else CORR) + "claimed = 0.1\n"
    r = one(tmp_path, tables, claim + wrong * (where == "claim"), on_last_dataset=wrong * (where == "dataset"))
    assert (r["verdict"], r["spec_error_key"]) == (UNVERIFIABLE, key) and "['mol']" in r["why"]
    assert relate.main([str(tmp_path)]) == 1 and figures.main([str(tmp_path)]) == 0, "it stops no figure"
    assert key in {p["key"] for p in validate.validate(tmp_path)["problems"] if p["code"] == validate.ERROR}


def test_a_join_that_a_claim_over_one_table_does_not_need_changes_nothing(tmp_path):
    r = one(tmp_path, {"d": [csv("v", [[1], [2], [3]])]}, MEAN + 'claimed = 2.0\njoin = ["v"]\n')
    assert r["verdict"] == AGREES


def test_a_date_in_the_evidence_is_written_as_text(tmp_path):
    claim = MEAN + 'claimed = 2.0\nevidence = {source = "a paper", retrieved = 2026-01-02}\n'
    root = project(tmp_path, {"d": [csv("v", [[1], [2], [3]])]}, claim)
    assert relate.main([str(root)]) == 0
    assert relate.read_verdicts(root)["relationships"][0]["evidence"]["retrieved"] == "2026-01-02"
