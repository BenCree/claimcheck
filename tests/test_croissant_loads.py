"""A Croissant file is there for reading the data, so these tests read it.

It can pass every validation and still give no rows, for example when its path to the data starts from the wrong
folder. The types of the columns are tested too, because a number that is declared as text arrives as bytes, such as
`b'-8.546824'`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

from claimcheck.exceptions import ProjectError

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"

mlc = pytest.importorskip("mlcroissant")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The example, built from scratch in a copy."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    work = tmp_path_factory.mktemp("croissant") / "example"
    shutil.copytree(EXAMPLE, work)
    shutil.rmtree(work / "results", ignore_errors=True)
    shutil.rmtree(work / ".snakemake", ignore_errors=True)
    import os

    r = subprocess.run(
        [*sm, "-c1"], capture_output=True, text=True, cwd=str(work), env={**os.environ, "PYTHONPATH": str(REPO)}
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return work


# ---------------------------------------------------------------------------
# Can the data be read?
# ---------------------------------------------------------------------------


def test_the_type_is_read_from_the_column_that_the_claims_use(tmp_path):
    """Of two columns with one name that is the first. In a row that ends early, only that one has a value."""
    from claimcheck.croissant import _data_type

    (tmp_path / "t.csv").write_text("v,w,v\n1.5,7\n2,8,2\n")
    assert [_data_type(tmp_path, ["t.csv"], name) for name in ("v", "w", "gone")] == [
        "sc:Float",
        "sc:Integer",
        "sc:Text",
    ]


def test_a_consumer_can_actually_load_the_rows(built):
    """As many rows as the CSV file has."""
    ds = mlc.Dataset(jsonld=str(built / "results" / "croissant.json"))
    rs = ds.metadata.record_sets[0]
    records = list(ds.records(record_set=rs.id))
    assert records, (
        "the Croissant validates but yields no rows -- check "
        "contentUrl is relative to the JSON-LD, not the project root"
    )
    import csv

    with (built / "data" / "energies.csv").open(newline="") as fh:
        expected = sum(1 for _ in csv.DictReader(fh))
    assert len(records) == expected, f"{len(records)} loaded, {expected} in the CSV"


def test_the_content_url_is_relative_to_the_json_ld(built):
    """`mlcroissant` follows `contentUrl` from the folder of the JSON-LD file (`operations/download.py`). Loading can
    fail for many reasons, so this one has a test of its own."""
    d = json.loads((built / "results" / "croissant.json").read_text())
    out_dir = built / "results"
    for fo in d["distribution"]:
        url = fo["contentUrl"]
        assert not Path(url).is_absolute(), f"{url} is absolute; it will not travel"
        assert (out_dir / url).resolve().is_file(), (
            f"contentUrl {url!r} does not resolve from {out_dir}, which is where "
            f"mlcroissant looks (operations/download.py: ctx.folder / url)"
        )


# ---------------------------------------------------------------------------
# The types of the columns
# ---------------------------------------------------------------------------


def test_numeric_columns_are_not_shipped_as_text(built):
    """`sc:Text` is allowed for every column, so no validation would complain. It would throw away what is known about
    the column."""
    d = json.loads((built / "results" / "croissant.json").read_text())
    types = {f["name"]: f["dataType"] for rs in d["recordSet"] for f in rs["field"]}
    assert types, "no fields emitted"
    assert types.get("e_int_kcal") == "sc:Float", types
    assert types.get("n_lig_atoms") == "sc:Integer", types
    assert all(t in ("sc:Boolean", "sc:Date", "sc:Float", "sc:Integer", "sc:Text") for t in types.values()), types


def test_the_loaded_values_are_numbers(built):
    """The same, seen by somebody who loads the data."""
    ds = mlc.Dataset(jsonld=str(built / "results" / "croissant.json"))
    rs = ds.metadata.record_sets[0]
    row = next(iter(ds.records(record_set=rs.id)))
    vals = {k.rsplit("/", 1)[-1]: v for k, v in row.items()}
    assert isinstance(vals["e_int_kcal"], float), (
        f"e_int_kcal came back as {type(vals['e_int_kcal']).__name__} ({vals['e_int_kcal']!r})"
    )
    assert isinstance(vals["n_lig_atoms"], int), type(vals["n_lig_atoms"]).__name__


# ---------------------------------------------------------------------------
# No type is guessed without a reason
# ---------------------------------------------------------------------------


def test_an_empty_column_stays_text(tmp_path):
    """Nothing is known about a column without values, so it must not be called a number."""
    from claimcheck.croissant import _data_type

    (tmp_path / "d.csv").write_text("a,b,c\n1,,2.5\n2,,3.5\n")
    assert _data_type(tmp_path, ["d.csv"], "a") == "sc:Integer"
    assert _data_type(tmp_path, ["d.csv"], "c") == "sc:Float"
    assert _data_type(tmp_path, ["d.csv"], "b") == "sc:Text", (
        "an empty column was given a numeric type, which claims knowledge of a column that holds none"
    )


def test_a_non_finite_value_is_not_a_float(tmp_path):
    """Python reads `inf` as a number. Whoever loads the column would then get an infinity that the next calculation
    does not expect, so the column stays text."""
    from claimcheck.croissant import _data_type

    (tmp_path / "d.csv").write_text("a\n1.0\ninf\n")
    assert _data_type(tmp_path, ["d.csv"], "a") == "sc:Text"


def test_a_row_that_is_too_short_does_not_turn_numbers_into_text(tmp_path):
    from claimcheck.croissant import _data_type

    (tmp_path / "d.csv").write_text("a,b\n1,2\n3\n")
    assert _data_type(tmp_path, ["d.csv"], "b") == "sc:Integer"


def test_a_text_column_is_still_text(tmp_path):
    from claimcheck.croissant import _data_type

    (tmp_path / "d.csv").write_text("name\nx6738a\nx6832a\n")
    assert _data_type(tmp_path, ["d.csv"], "name") == "sc:Text"


def test_the_old_behaviour_is_detectably_wrong(built):
    """Without `out_dir` the path starts from the project folder, and from `results/` it leads nowhere. So the test of
    the path above can fail."""
    from claimcheck.croissant import build

    old = build(built)  # no out_dir
    new = build(built, out_dir=built / "results")
    old_url = old["distribution"][0]["contentUrl"]
    new_url = new["distribution"][0]["contentUrl"]
    assert old_url != new_url, "the fix changed nothing"
    assert not (built / "results" / old_url).exists(), (
        "the pre-fix contentUrl resolves after all, so this test proves nothing"
    )
    assert (built / "results" / new_url).is_file()


def _two_files_one_basename(root: Path) -> None:
    """A project with two different files that are both called `edges.csv`, as happens when every arm of a study has a
    folder of its own."""
    for arm, lo in (("arm_a", 1), ("arm_b", 100)):
        (root / arm).mkdir(parents=True, exist_ok=True)
        rows = "\n".join(f"{lo + i},{(lo + i) * 2}" for i in range(4))
        (root / arm / "edges.csv").write_text(f"x,y\n{rows}\n")
    (root / "context.toml").write_text(
        '[project]\nname = "basename_collision"\n'
        'title = "Two files with one basename."\nlicense = "CC0-1.0"\n'
        'context = "Made up for a test."\n'
        '\n[[datasets]]\nid = "a"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["arm_a/edges.csv"]\n'
        '\n[[datasets]]\nid = "b"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["arm_b/edges.csv"]\n'
        '\n[[variables]]\ndataset = "a"\nname = "x"\nunit = "count"\n'
        '\n[[variables]]\ndataset = "a"\nname = "y"\nunit = "count"\n'
        '\n[[variables]]\ndataset = "b"\nname = "x"\nunit = "count"\n'
        '\n[[variables]]\ndataset = "b"\nname = "y"\nunit = "count"\n'
    )


def test_two_files_with_one_basename_are_two_nodes(tmp_path):
    """An id made from the file name alone would turn both files into one node. No validator would complain, and one
    arm would be read from the file of the other."""
    from claimcheck.croissant import build

    _two_files_one_basename(tmp_path)
    d = build(tmp_path, out_dir=tmp_path / "results")
    ids = [fo["@id"] for fo in d["distribution"]]
    assert len(ids) == len(set(ids)) == 2, f"two declared files collapsed onto {len(set(ids))} node(s): {ids}"
    digests = {fo["@id"]: fo["sha256"] for fo in d["distribution"]}
    assert len(set(digests.values())) == 2, f"one digest for two different files: {digests}"
    # Each record set points at its own file.
    sources = [f["source"]["fileObject"]["@id"] for rs in d["recordSet"] for f in rs["field"]]
    assert set(sources) == set(ids), f"fields reference {set(sources)}, not the two file objects {set(ids)}"


def test_a_consumer_reads_both_same_basename_files(tmp_path):
    """Two ids are only the means. What counts is that somebody who asks for the rows of arm B gets the rows of arm
    B."""
    from claimcheck.croissant import build

    _two_files_one_basename(tmp_path)
    out = tmp_path / "results"
    out.mkdir(exist_ok=True)
    (out / "croissant.json").write_text(json.dumps(build(tmp_path, out_dir=out), indent=2))
    ds = mlc.Dataset(jsonld=str(out / "croissant.json"))
    seen = {}
    for rs in ds.metadata.record_sets:
        rows = list(ds.records(record_set=rs.id))
        assert rows, f"record set {rs.id} yielded no rows"
        seen[rs.id] = {int(r[f"{rs.id}/x"]) for r in rows}
    assert len(seen) == 2, seen
    lows, highs = sorted(seen.values(), key=min)
    assert lows == {1, 2, 3, 4}, lows
    assert highs == {100, 101, 102, 103}, highs


def test_the_basename_id_would_have_collapsed_them():
    """The rule that goes by the file name alone gives both files one id. If it did not, the two tests above would pass
    with that rule as well."""
    from claimcheck.croissant import file_id

    declared = ["arm_a/edges.csv", "arm_b/edges.csv"]

    def old_id(rel: str) -> str:
        return "".join(c if c.isalnum() else "_" for c in Path(rel).name)

    assert len({old_id(r) for r in declared}) == 1, "the fixture does not reproduce the defect, so it guards nothing"
    assert len({file_id(r) for r in declared}) == 2


def test_two_paths_with_one_id_are_refused(tmp_path):
    """Every character that is not a letter or a digit becomes `_`, so these two paths have the same id. One node would
    then stand for two files, so `build` refuses and names both paths."""
    from claimcheck.croissant import build, file_id

    assert file_id("arm_a/edges.csv") == file_id("arm/a_edges.csv"), (
        "the fixture no longer collides, so this guards nothing"
    )
    for rel in ("arm_a/edges.csv", "arm/a_edges.csv"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x,y\n1,2\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "id_collision"\ntitle = "Two paths, one id."\n'
        'license = "CC0-1.0"\ncontext = "A fixture for the refusal."\n'
        '\n[[datasets]]\nid = "a"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["arm_a/edges.csv", "arm/a_edges.csv"]\n'
        '\n[[variables]]\ndataset = "a"\nname = "x"\nunit = "count"\n'
    )
    with pytest.raises(ProjectError, match="different files with one @id"):
        build(tmp_path, out_dir=tmp_path / "results")


def test_a_reader_gets_both_tables_of_one_file_and_a_column_with_a_space(tmp_path):
    """Two datasets can take different columns from one file. `mlcroissant` refuses an `@id` with a space in it, and
    takes two tables with the same one for a single table. The date has no quotes, which TOML allows."""
    from claimcheck.croissant import main

    (tmp_path / "x.csv").write_text("name,IC50 (nM)\na,2.5\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "p"\ndate_published = 2026-01-02\n'
        '[[datasets]]\nid = "names"\norigin = "computed"\nfiles = ["x.csv"]\n'
        '[[datasets]]\nid = "potency"\norigin = "computed"\nfiles = ["x.csv"]\n'
        '[[variables]]\ndataset = "names"\nname = "name"\n'
        '[[variables]]\ndataset = "potency"\nname = "IC50 (nM)"\nunit = "nM"\n'
    )
    out = tmp_path / "croissant.json"
    assert main([str(tmp_path), str(out)]) == 0
    assert json.loads(out.read_text())["datePublished"] == "2026-01-02"
    ds = mlc.Dataset(jsonld=str(out))
    rows = {rs.id: [list(r.values()) for r in ds.records(rs.id)] for rs in ds.metadata.record_sets}
    assert rows == {"x_csv_records": [[b"a"]], "x_csv_records_potency": [[2.5]]}


def test_a_datasets_title_reaches_the_record_set():
    """The title says what a row is, and a reader of the Croissant file sees it beside the table."""
    from claimcheck.croissant import build

    d = build(REPO / "examples" / "energy_vs_affinity")
    described = {rs["@id"]: rs.get("description", "") for rs in d["recordSet"]}
    assert any(v for v in described.values()), described
