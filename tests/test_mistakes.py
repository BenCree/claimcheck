"""What somebody sees after a first mistake: one line that says what to repair, and no traceback."""

from __future__ import annotations

import importlib
import json
import socket

import pytest

from claimcheck._io import ProjectError, command, read_context
from claimcheck.workflow import _extract_error_summary

ONE_CLAIM = """[project]
name = "x"
[[datasets]]
id = "d"
origin = "computed"
files = ["d.csv"]
[[relationships]]
x = "d.v"
y = "d.v"
kind = "value"
method = "mean"
claimed = 1.0
"""
COMMANDS = ("relate", "belief", "croissant", "dcat", "graph", "jobs", "dashboard", "propose", "scrutiny")


@pytest.mark.parametrize("name", COMMANDS)
@pytest.mark.parametrize(
    "mistake, declared",
    [("the wrong folder", None), ("a missing quote", '[project]\nname = "x\n'), ("no data yet", ONE_CLAIM)],
)
def test_a_first_mistake_ends_in_one_line(tmp_path, capsys, name, mistake, declared):
    if name == "graph":
        pytest.importorskip("rdflib")
    if declared is not None:
        (tmp_path / "context.toml").write_text(declared)
    if name == "dcat" and mistake == "no data yet":
        return  # a catalogue record describes the data without reading them, so this is no mistake
    assert importlib.import_module(f"claimcheck.{name}").main([str(tmp_path)]) == 2
    said = capsys.readouterr().err
    assert said.startswith("error: ") and len(said.splitlines()) == 1 and str(tmp_path) in said


@pytest.mark.parametrize("name", ["figures", "graph", "dashboard", "propose", "scrutiny"])
def test_a_command_that_reads_verdicts_says_how_to_make_them(tmp_path, capsys, name):
    pytest.importorskip({"figures": "matplotlib", "graph": "rdflib"}.get(name, "json"))
    (tmp_path / "context.toml").write_text(ONE_CLAIM)
    to = [str(tmp_path / "figures")] if name == "figures" else []
    assert importlib.import_module(f"claimcheck.{name}").main([str(tmp_path), *to]) == 2
    assert (
        f"no verdicts file at {tmp_path}/results/claims.json" in (said := capsys.readouterr().err)
        and "claimcheck.relate" in said
    )


@pytest.mark.parametrize(
    "wrong, line",
    [
        (ONE_CLAIM.replace('id = "d"\n', ""), r"without an `id`"),
        (ONE_CLAIM.replace("[[datasets]]", "[datasets]"), r"\[\[datasets\]\] with two brackets"),
        (ONE_CLAIM.replace("[[relationships]]", "[relationships]"), r"\[\[relationships\]\] with two brackets"),
    ],
)
def test_a_block_that_is_not_what_it_must_be_is_named(tmp_path, wrong, line):
    (tmp_path / "context.toml").write_text(wrong)
    with pytest.raises(ProjectError, match=line):
        read_context(tmp_path)


@pytest.mark.parametrize("rng", ["[1]", "[]", "2.0", "[1, 2, 3]"])
def test_a_range_that_is_not_two_numbers_is_in_the_verdict_and_stops_no_figure(tmp_path, capsys, rng):
    pytest.importorskip("matplotlib")
    (tmp_path / "d.csv").write_text("v\n1\n2\n4\n8\n")
    (tmp_path / "context.toml").write_text(ONE_CLAIM.replace("claimed = 1.0", f"claimed_range = {rng}"))
    for name in ("relate", "figures"):
        to = [str(tmp_path / "figures")] if name == "figures" else []
        assert importlib.import_module(f"claimcheck.{name}").main([str(tmp_path), *to]) == (name == "relate")
    (row,) = json.loads((tmp_path / "results" / "claims.json").read_text())["relationships"]
    assert row["verdict"] == "unverifiable" and f"claimed {json.loads(rng)}  ->" in capsys.readouterr().out
    # The formats for publishing take such a claim too, with null for both ends of the range.
    pytest.importorskip("rdflib")
    for name in ("croissant", "graph"):
        assert importlib.import_module(f"claimcheck.{name}").main([str(tmp_path)]) == 0
    assert '"claimedLow": null' in (tmp_path / "results" / "croissant.json").read_text()


@pytest.mark.parametrize(
    "method, more, verdict",
    [
        ("binomial_count", "", "refuted"),
        ("pooled_sd", 'group = "g"\n', "refuted"),
        ("topn_recovery", "", "unverifiable"),
    ],
)
def test_one_column_may_be_written_in_two_ways(tmp_path, method, more, verdict):
    """With one dataset, `d.v` and `v` are the same column. The last method needs two columns."""
    (tmp_path / "d.csv").write_text("v,g\n" + "".join(f"{i % 2},{i // 4}\n" for i in range(40)))
    text = ONE_CLAIM.replace('y = "d.v"', 'y = "v"').replace('"mean"', f'"{method}"')
    unit = '[[variables]]\ndataset = "d"\nname = "v"\nunit = "1"\n'
    (tmp_path / "context.toml").write_text(text + more + unit)
    (row,) = importlib.import_module("claimcheck.relate").check(tmp_path)["relationships"]
    assert (row["verdict"], row.get("spec_error", False)) == (verdict, verdict == "unverifiable"), row["why"]


def test_an_unknown_question_and_a_port_that_is_taken_are_said_in_one_line(tmp_path, capsys):
    (tmp_path / "context.toml").write_text(ONE_CLAIM)
    (tmp_path / "d.csv").write_text("v\n1\n2\n4\n8\n")
    assert importlib.import_module("claimcheck.relate").main([str(tmp_path)]) == 0
    with socket.create_server(("127.0.0.1", 0)) as taken:
        for name, argv, said in (
            ("propose", ["--answer", "Q_NOPE", "--experiment", "x"], "unknown question id 'Q_NOPE'"),
            ("dashboard", ["--serve", "--port", str(taken.getsockname()[1])], "cannot listen on 127.0.0.1"),
            ("dashboard", ["--serve", "--port", "99999"], "cannot listen on 127.0.0.1, port 99999"),
        ):
            with pytest.raises(SystemExit) as end:
                importlib.import_module(f"claimcheck.{name}").main([str(tmp_path), *argv])
            assert end.value.code == 2 and said in capsys.readouterr().err


def test_the_line_names_the_file_and_the_place_of_a_mistake_in_it(tmp_path):
    (tmp_path / "context.toml").write_text('[project]\nname = "x\n')
    with pytest.raises(ProjectError, match=r"context\.toml is not valid TOML: .*line 2"):
        read_context(tmp_path)


def test_a_fault_of_claimcheck_keeps_its_traceback():
    """A bug report needs it, so only a mistake in a project is cut to one line."""
    with pytest.raises(ValueError, match="a bug"):
        command(lambda: int("a bug"))()


def test_an_agents_reply_keeps_every_line_of_a_mistake():
    """Some mistakes take several lines to say, such as the two checksums of a file that has changed."""
    mistake = ["error: d.csv is not the file that was checked in.", "  declared sha256 00", "  actual   sha256 11"]
    printed = ["Building DAG of jobs...", *mistake, "Error in rule check_claims:"]
    assert _extract_error_summary("\n".join(printed)).splitlines()[:3] == mistake
    # A wrong option in a rule of the project. This line looks a little like the command of a rule.
    wrong = "python -m claimcheck.figures: error: unrecognized arguments: --styel nature"
    assert wrong in _extract_error_summary(f"Building DAG of jobs...\n{wrong}\nError in rule mine:")


@pytest.mark.parametrize(
    "wrong, said",
    [
        (ONE_CLAIM.replace('[project]\nname = "x"\n', ""), "[project]"),
        (ONE_CLAIM.replace('name = "x"\n', ""), "`name`"),
        (ONE_CLAIM.replace('files = ["d.csv"]\n', ""), "`files`"),
        (ONE_CLAIM + '[[variables]]\ndataset = "d"\nunit = "1"\n', "[[variables]]"),
        (ONE_CLAIM + 'evidence = "from the paper"\n', "`evidence`"),
        (ONE_CLAIM + "id = 1\n", "the id 1 is not in quotes"),
        (ONE_CLAIM + 'id = "A"\n[[relationships]]\nid = "A"\n', "the id 'A' is not in quotes, or two claims have it"),
    ],
)
def test_relate_names_what_a_block_lacks_in_one_line(tmp_path, capsys, wrong, said):
    (tmp_path / "d.csv").write_text("v\n1\n2\n4\n8\n")
    (tmp_path / "context.toml").write_text(wrong)
    assert importlib.import_module("claimcheck.relate").main([str(tmp_path)]) == 2
    line = capsys.readouterr().err
    assert line.startswith("error: ") and len(line.splitlines()) == 1 and said in line


def test_a_damaged_verdict_file_is_named_in_one_line(tmp_path, capsys):
    (tmp_path / "context.toml").write_text(ONE_CLAIM)
    file = tmp_path / "results" / "claims.json"
    file.parent.mkdir()
    file.write_text("{bad")
    for argv in ([], ["--claims", str(file)]):
        assert importlib.import_module("claimcheck.scrutiny").main([str(tmp_path), *argv]) == 2
        assert capsys.readouterr().err.startswith(f"error: {file} is not valid JSON")


@pytest.mark.parametrize(
    "name, damaged", [("belief", "claims"), ("croissant", "claims"), ("dcat", "claims"), ("graph", "croissant")]
)
def test_a_damaged_result_is_named_in_one_line(tmp_path, capsys, name, damaged):
    if name in ("dcat", "graph"):
        pytest.importorskip("rdflib")
    belief = """
[belief]
nodes = { a = { kind = "quantity" }, b = { kind = "quantity" } }
claims = [{ subject = "a", predicate = "approximates", object = "b", tested_by = "c" }]
"""
    (tmp_path / "context.toml").write_text(ONE_CLAIM + belief)
    results = tmp_path / "results"
    results.mkdir()
    (results / "claims.json").write_text('{"relationships": []}')
    (results / f"{damaged}.json").write_text('{"relationships": [')
    assert importlib.import_module(f"claimcheck.{name}").main([str(tmp_path)]) == 2
    said = capsys.readouterr().err
    assert said.startswith(f"error: {results / damaged}.json is not valid JSON") and len(said.splitlines()) == 1


def test_a_misspelt_option_of_relate_is_refused_and_is_not_the_name_of_a_file(tmp_path, capsys, monkeypatch):
    (tmp_path / "context.toml").write_text(ONE_CLAIM)
    (tmp_path / "d.csv").write_text("v\n1\n2\n4\n8\n")
    monkeypatch.chdir(tmp_path)
    for option, code in (("--requires-figure", 2), ("--help", 0)):
        with pytest.raises(SystemExit) as end:
            importlib.import_module("claimcheck.relate").main([".", option])
        assert end.value.code == code
    assert "--require-figures" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["context.toml", "d.csv"]
