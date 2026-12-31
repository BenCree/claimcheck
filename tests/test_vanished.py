"""`grading.vanished` names the files that a workflow made and that are gone from the disk.

The other checks look at the files that are there, so none of them can see a deleted one. Git does
not help either where `results/` is left out of it. The only list of what should be there is the
record that Snakemake keeps, so the tests write such records and look at what is reported.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from claimcheck.grading import recorded_outputs, vanished


def _store(root: Path, key: str, rec: dict) -> Path:
    """File a record the way Snakemake does: its file name is the path of the output, in base64."""
    d = root / ".snakemake" / "metadata"
    d.mkdir(parents=True, exist_ok=True)
    f = d / base64.urlsafe_b64encode(key.encode()).decode()
    f.write_text(json.dumps(rec))
    return f


REC = {"rule": "make_thing", "starttime": 1.0, "endtime": 2.0, "code": "python x.py"}


def test_present_output_is_not_reported(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "a.csv").write_text("x\n")
    _store(tmp_path, "results/a.csv", REC)
    assert recorded_outputs(tmp_path) == ["results/a.csv"]
    assert vanished(tmp_path) == []


def test_deleted_output_is_reported(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "a.csv").write_text("x\n")
    _store(tmp_path, "results/a.csv", REC)
    (tmp_path / "results" / "a.csv").unlink()

    gone = vanished(tmp_path)
    assert [g["path"] for g in gone] == ["results/a.csv"]
    assert gone[0]["rule"] == "make_thing"
    # The report also says how to get the file back.
    assert gone[0]["regenerate"] == "snakemake -c1 results/a.csv"


def test_a_temporary_file_is_not_reported(tmp_path):
    """Snakemake deletes what a rule marks as `temp()` on purpose, and keeps its record."""
    (tmp_path / "Snakefile").write_text('rule a:\n    output:\n        temp("work/{n}.csv"),\n')
    _store(tmp_path, "work/1.csv", REC)
    _store(tmp_path, "results/a.csv", REC)
    assert [g["path"] for g in vanished(tmp_path)] == ["results/a.csv"]


def test_the_recipe_field_is_not_called_a_hash(tmp_path):
    """The field `code` of Snakemake's record holds the text of the command and no digest of it, so the
    report calls it `recipe`."""
    (tmp_path / "results").mkdir()
    _store(tmp_path, "results/a.csv", REC)
    g = vanished(tmp_path)[0]
    assert "code_hash" not in g
    assert g["recipe"] == "python x.py"


def test_no_store_is_not_a_clean_bill_of_health(tmp_path):
    """Where Snakemake has never run there is no list to compare with. "Nothing is missing" would be a
    pass that nobody earned, so the command ends with an error."""
    assert recorded_outputs(tmp_path) == []
    assert vanished(tmp_path) == []

    # Without a context.toml the command would stop earlier, with exit status 2.
    (tmp_path / "context.toml").write_text('[project]\nname = "never_ran"\n')
    from claimcheck.grading import main

    assert main([str(tmp_path), "--vanished"]) == 1


def test_absolute_and_relative_keys_both_resolve(tmp_path):
    """Snakemake files a record under the path as the rule wrote it, so it can be absolute. The tests
    above use relative ones."""
    (tmp_path / "results").mkdir()
    abs_key = str((tmp_path / "results" / "b.csv").resolve())
    _store(tmp_path, abs_key, REC)
    assert vanished(tmp_path)[0]["path"] == abs_key


def test_a_non_record_in_the_store_is_skipped_not_guessed(tmp_path):
    """Guessing a path from the name of any file in the store would report deletions that never
    happened, and after a few false alarms nobody reads the report."""
    d = tmp_path / ".snakemake" / "metadata"
    d.mkdir(parents=True)
    (d / "not-a-record!!").write_text("{}")
    assert recorded_outputs(tmp_path) == []
    assert vanished(tmp_path) == []


def test_it_writes_nothing(tmp_path):
    """Snakemake keeps the record of what was run, and claimcheck only reads it."""
    (tmp_path / "results").mkdir()
    _store(tmp_path, "results/a.csv", REC)
    before = {p for p in tmp_path.rglob("*")}
    vanished(tmp_path)
    recorded_outputs(tmp_path)
    assert {p for p in tmp_path.rglob("*")} == before
