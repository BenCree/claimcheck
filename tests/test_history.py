"""A claim may be changed after its result was seen, and then a warning says so.

Without the warning, a claim that was fitted to its result would look like one that was made before it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claimcheck import history, relate, scrutiny
from claimcheck.scrutiny import audit

CONTEXT = """[project]
name = "p"

[[datasets]]
id = "m"
origin = "computed"
files = ["m.csv"]

[[variables]]
dataset = "m"
name = "a"
unit = "1"

[[relationships]]
id = "MEAN"
x = "m.a"
y = "m.a"
kind = "value"
method = "mean"
claimed = 5.0
max_ci_width = 5.0
[relationships.evidence]
note = "a first note"
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A column with the mean 3.5, and a claim that it is 5."""
    (tmp_path / "m.csv").write_text("a,g\n" + "".join(f"{3.5 + i / 10},{i}\n" for i in range(-6, 7)))
    (tmp_path / "context.toml").write_text(CONTEXT)
    return tmp_path


def _judge(root: Path, *edits: tuple[str, str]) -> tuple[list[str], list[str], int]:
    """Change context.toml and judge the claim again. Returns the verdicts, the warnings about changed claims, and the
    number of lines on record."""
    text = CONTEXT
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    (root / "context.toml").write_text(text)
    assert relate.main([str(root)]) == 0
    doc = json.loads((root / "results/claims.json").read_text())
    assert [w for w in audit(root)["warnings"] if w["code"] == history.CHANGED_CLAIM] == [
        w for w in doc["warnings"] if w["code"] == history.CHANGED_CLAIM
    ], "the sweep and the verdict file must agree"
    return (
        [r["verdict"] for r in doc["relationships"]],
        [w["why"] for w in doc["warnings"] if w["code"] == history.CHANGED_CLAIM],
        len((root / history.FILE).read_text().splitlines()),
    )


def test_a_refuted_claim_that_is_edited_until_it_agrees_says_so(project):
    assert _judge(project) == (["refuted"], [], 1)
    assert _judge(project) == (["refuted"], [], 1), "nothing is new, so nothing is written"

    verdicts, (why,), lines = _judge(project, ("claimed = 5.0", "claimed = 3.5"))
    assert (verdicts, lines) == (["agrees"], 2)
    assert "was refuted with an estimate of 3.5" in why and "claimed was 5.0 and is 3.5." in why

    assert _judge(project)[:2] == (["refuted"], []), "set back, it is the claim that was registered"


@pytest.mark.parametrize(
    "edit, said",
    [
        (
            ("claimed = 5.0", "claimed_range = [0.0, 9.0]"),
            "claimed was 5.0 and is absent, claimed_range was absent and is [0.0, 9.0]",
        ),
        (("max_ci_width = 5.0", "max_ci_width = 0.1"), "max_ci_width was 5.0 and is 0.1"),
        (('files = ["m.csv"]', 'files = ["m.csv"]\nresampling_unit = "g"'), "resampling_unit was absent and is g"),
        (('[[relationships]]\nid = "MEAN"', '[[relationships]]\nid = "RENAMED"'), "it is no longer declared"),
    ],
)
def test_every_way_to_change_a_claim_shows(project, edit, said):
    _judge(project)
    (why,) = _judge(project, edit)[1]
    assert said in why


def test_a_new_note_and_new_data_are_not_a_change_of_the_claim(project):
    _judge(project)
    assert _judge(project, ("a first note", "it was refuted, and here is why")) == (["refuted"], [], 1)
    (project / "m.csv").write_text("a\n" + "".join(f"{5.0 + i / 10}\n" for i in range(-6, 7)))
    assert _judge(project) == (["agrees"], [], 2), "a new verdict on new data is a new line"


def test_a_claim_that_showed_no_estimate_may_still_be_repaired(project):
    """There is no result yet that the repaired claim could have been fitted to."""
    data = (project / "m.csv").read_text()
    (project / "m.csv").write_text("a\n" + "missing\n" * 5)
    assert _judge(project)[0] == ["unverifiable"]
    assert json.loads((project / history.FILE).read_text())["estimate"] is None
    (project / "m.csv").write_text(data)
    assert _judge(project, ("claimed = 5.0", "claimed = 4.0"))[:2] == (["refuted"], [])


def test_a_mistake_that_is_corrected_is_no_change_of_the_claim(project):
    """`relate` asks for the correction, and it shows no result before."""
    (project / "context.toml").write_text(CONTEXT.replace("claimed = 5.0", "claimed_range = [9.0, 4.0]"))
    assert relate.main([str(project)]) == 1
    assert _judge(project, ("claimed = 5.0", "claimed_range = [4.0, 9.0]"))[:2] == (["refuted"], [])


def test_a_damaged_record_is_named_and_does_not_stop_the_verdicts(project, capsys):
    """It is a tracked file that two branches add to, so a merge may leave its markers in it."""
    (project / history.FILE).write_text("<<<<<<< HEAD\n")
    assert relate.main([str(project)]) == 0
    assert (project / "results/claims.json").is_file() and (project / history.FILE).read_text() == "<<<<<<< HEAD\n"
    assert f"WARNING: {history.FILE} cannot be used (line 1 of" in capsys.readouterr().out
    # The commands that need the record stop there, and say which line it is.
    assert scrutiny.main([str(project)]) == 2
    assert "error: line 1 of" in capsys.readouterr().err
