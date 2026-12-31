"""Tests of how datasets are read and joined, and of two mistakes that would otherwise go unnoticed.

A file that somebody copied in by hand can be replaced, and no rule of the workflow would know. And when two tables are
joined on a key that repeats, ten rows against ten become a hundred pairs that nobody measured together.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from claimcheck.datasets import DatasetError, join
from claimcheck.datasets import load as load_dataset
from claimcheck.relate import check

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"


def _csv(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Files that somebody brought in by hand
# ---------------------------------------------------------------------------


def test_a_manual_import_must_say_where_it_came_from(tmp_path):
    """Without `source` nobody can fetch the file again, without `retrieved` nobody knows which version it is, and only
    the `sha256` notices that it was replaced."""
    _csv(tmp_path, "d.csv", "a,b\n1,2\n")
    with pytest.raises(DatasetError, match="source, retrieved, sha256"):
        load_dataset(tmp_path, {"id": "d", "origin": "manual", "files": ["d.csv"]})


def test_a_changed_manual_file_stops_the_run(tmp_path):
    """Somebody puts a newer export in the place of the file. No rule of the workflow made it, so Snakemake has no
    older digest to compare with."""
    p = _csv(tmp_path, "d.csv", "a,b\n1,2\n")
    spec = {
        "id": "d",
        "origin": "manual",
        "files": ["d.csv"],
        "source": "a database",
        "retrieved": "2026-08-15",
        "sha256": _sha(p),
    }
    assert load_dataset(tmp_path, spec)["rows"]  # the right file loads

    p.write_text("a,b\n1,3\n")  # one digit changed
    with pytest.raises(DatasetError) as e:
        load_dataset(tmp_path, spec)
    msg = str(e.value)
    assert "not the file that was checked in" in msg
    assert f"declared sha256 {spec['sha256']}\n" in msg
    assert f"actual   sha256 {_sha(p)}\n" in msg, "in full, so that it can be copied"
    assert "put the actual sha256 in context.toml" in msg, "say how to accept the new file on purpose"


def test_a_manual_dataset_of_two_files_is_told_that_it_has_one_checksum(tmp_path):
    p = _csv(tmp_path, "a.csv", "a,b\n1,2\n")
    _csv(tmp_path, "b.csv", "a,b\n3,4\n")
    spec = {"id": "d", "origin": "manual", "source": "a database", "retrieved": "2026-08-15", "sha256": _sha(p)}
    with pytest.raises(DatasetError, match="2 files, but it has one sha256"):
        load_dataset(tmp_path, spec | {"files": ["a.csv", "b.csv"]})
    assert len(load_dataset(tmp_path, spec | {"files": ["a.csv", "a.csv"]})["rows"]) == 1


def test_a_file_that_is_not_utf_8_is_named(tmp_path):
    (tmp_path / "d.csv").write_bytes(b"name,v\nM\xfcller,1\n")
    with pytest.raises(DatasetError, match=r"d\.csv is not a CSV file in UTF-8"):
        load_dataset(tmp_path, {"id": "d", "origin": "computed", "files": ["d.csv"]})


def test_a_computed_dataset_needs_no_digest(tmp_path):
    """A rule made this file, and Snakemake keeps a record of that."""
    _csv(tmp_path, "d.csv", "a,b\n1,2\n")
    ds = load_dataset(tmp_path, {"id": "d", "origin": "computed", "files": ["d.csv"]})
    assert ds["origin"] == "computed" and ds["rows"]


def test_an_undeclared_origin_is_refused_rather_than_defaulted(tmp_path):
    """The two origins need different evidence, so a default would pick one for somebody who has not thought about
    it."""
    _csv(tmp_path, "d.csv", "a,b\n1,2\n")
    for origin in (None, "", "downloaded", "COMPUTED"):
        spec = {"id": "d", "files": ["d.csv"]}
        if origin is not None:
            spec["origin"] = origin
        with pytest.raises(DatasetError, match="origin"):
            load_dataset(tmp_path, spec)


def test_dataset_verification_levels(tmp_path):
    """The four levels say what kind of data it is, and a dataset may also have none."""
    _csv(tmp_path, "d.csv", "a,b\n1,2\n")
    for lvl in ("toy", "test_case", "reference", "real"):
        ds = load_dataset(tmp_path, {"id": "d", "origin": "computed", "level": lvl, "files": ["d.csv"]})
        assert ds["level"] == lvl

    # Other ways of writing it become test_case.
    for alias in ("test case", "test-case", "TEST_CASE"):
        ds = load_dataset(tmp_path, {"id": "d", "origin": "computed", "level": alias, "files": ["d.csv"]})
        assert ds["level"] == "test_case"

    # A dataset without a level is allowed.
    ds = load_dataset(tmp_path, {"id": "d", "origin": "computed", "files": ["d.csv"]})
    assert ds["level"] is None


def test_invalid_dataset_verification_level_is_refused(tmp_path):
    _csv(tmp_path, "d.csv", "a,b\n1,2\n")
    with pytest.raises(DatasetError, match="unknown verification level"):
        load_dataset(tmp_path, {"id": "d", "origin": "computed", "level": "arbitrary", "files": ["d.csv"]})


def test_the_example_pins_its_manual_dataset(tmp_path):
    """When the file of the example that was brought in by hand is changed, the whole check stops. No verdict comes
    from a file that nobody meant to use."""
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    shutil.rmtree(work / "results", ignore_errors=True)
    assert check(work)["relationships"], "the untouched copy must work"

    manual = work / "data" / "experimental_affinity.csv"
    manual.write_text(manual.read_text() + "SPURIOUS,9.9\n")
    with pytest.raises(DatasetError, match="not the file that was checked in"):
        check(work)


# ---------------------------------------------------------------------------
# Joining two tables
# ---------------------------------------------------------------------------


def _ds(did, rows):
    return {"id": did, "origin": "computed", "rows": rows, "spec": {}, "digests": {}}


def test_a_clean_join_reports_its_coverage():
    left = _ds("l", [{"k": "a", "x": "1"}, {"k": "b", "x": "2"}, {"k": "c", "x": "3"}])
    right = _ds("r", [{"k": "a", "y": "9"}, {"k": "b", "y": "8"}])
    pairs, rep = join(left, right, "k")
    assert len(pairs) == 2 and rep["refused"] is None
    assert rep["n_matched"] == 2 and rep["n_left_unmatched"] == 1
    assert rep["coverage"] == pytest.approx(2 / 3, abs=1e-4)  # rounded to four decimals


def test_duplicate_keys_are_refused_not_multiplied():
    """Two rows with one key on each side would give four pairs, and nobody knows which of them were measured
    together."""
    left = _ds("l", [{"k": "a", "x": "1"}, {"k": "a", "x": "2"}])
    right = _ds("r", [{"k": "a", "y": "9"}, {"k": "a", "y": "8"}])
    pairs, rep = join(left, right, "k")
    assert pairs == []
    assert "repeated value" in rep["refused"]
    assert "multiply rows into pairs that were never measured" in rep["refused"]


def test_a_missing_join_column_is_named():
    left = _ds("l", [{"k": "a"}])
    right = _ds("r", [{"other": "a"}])
    pairs, rep = join(left, right, "k")
    assert pairs == [] and "has no column 'k'" in rep["refused"]


def test_a_cross_dataset_relationship_without_a_join_key_is_unverifiable(tmp_path):
    """Two tables that both have a column `id` need not mean the same by it. So the key has to be declared, because a
    guess could give a wrong number that looks right."""
    _csv(tmp_path, "a.csv", "k,x\n1,2\n2,3\n3,4\n")
    _csv(tmp_path, "b.csv", "k,y\n1,5\n2,6\n3,7\n")
    (tmp_path / "context.toml").write_text("""
[project]
name = "t"
[[datasets]]
id = "A"
origin = "computed"
files = ["a.csv"]
[[datasets]]
id = "B"
origin = "computed"
files = ["b.csv"]
[[variables]]
dataset = "A"
name = "x"
unit = "1"
[[variables]]
dataset = "B"
name = "y"
unit = "1"
[[relationships]]
x = "A.x"
y = "B.y"
kind = "correlation"
method = "pearson"
claimed = 0.5
""")
    got = check(tmp_path)["relationships"][0]
    assert got["verdict"] == "unverifiable"
    assert "no `join` key is declared" in got["why"]


def test_a_bare_column_name_is_ambiguous_with_two_datasets(tmp_path):
    """With one dataset a column name alone is enough. With two, the order in the file would decide which column is
    meant."""
    _csv(tmp_path, "a.csv", "x\n1\n")
    _csv(tmp_path, "b.csv", "x\n2\n")
    (tmp_path / "context.toml").write_text("""
[project]
name = "t"
[[datasets]]
id = "A"
origin = "computed"
files = ["a.csv"]
[[datasets]]
id = "B"
origin = "computed"
files = ["b.csv"]
[[relationships]]
x = "x"
y = "x"
kind = "correlation"
method = "pearson"
claimed = 0.5
""")
    with pytest.raises(DatasetError, match="does not say which dataset"):
        check(tmp_path)


# ---------------------------------------------------------------------------
# The example that comes with claimcheck
# ---------------------------------------------------------------------------


def test_the_committed_tables_are_what_make_data_writes(tmp_path):
    """They are committed so that the example works at once, and this keeps them and the script together. The rule
    tests in `examples/energy_vs_affinity/.tests` have copies of the tables, so those are compared too."""
    shutil.copy(EXAMPLE / "make_data.py", tmp_path)
    subprocess.run(
        [sys.executable, str(tmp_path / "make_data.py")], check=True, env={**os.environ, "PYTHONPATH": str(REPO)}
    )
    for name in ("energies.csv", "experimental_affinity.csv"):
        made = (tmp_path / "data" / name).read_bytes()
        assert {p.read_bytes() for p in EXAMPLE.rglob(name)} == {made}, name


def test_the_example_joins_across_two_datasets_and_says_how_well():
    d = check(EXAMPLE)
    cross = [r for r in d["relationships"] if r["cross_dataset"]]
    assert cross, "the example must exercise a cross-dataset relationship"
    j = cross[0]["join"]
    assert j["key"] == "complex_name"
    assert j["n_matched"] == 200 and j["coverage"] == 1.0
    assert d["datasets"]["affinity"]["origin"] == "manual"
    assert d["datasets"]["energies"]["origin"] == "computed"
