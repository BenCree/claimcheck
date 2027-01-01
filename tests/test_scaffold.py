"""`scaffold` makes a project out of a CSV file, and leaves open what a CSV file cannot say.

The new project has to work: `snakemake -c1` runs on it, its Croissant description can be read, and
its files can be graded afterwards. Units and claims cannot be read off a table, so nobody makes them
up. As long as a unit is missing there is no verdict, and once it is filled in there is one.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

from claimcheck import grading, relate, scaffold
from claimcheck.datasets import DatasetError

REPO = Path(__file__).resolve().parents[1]

CSV = (
    "key,dG_exp,n_atoms,label,never_filled\n"
    "L01,-8.5,32,alpha,\n"
    "L02,-7.1,28,beta,\n"
    "L03,-9.2,41,gamma,\n"
    "L04,-6.4,25,delta,\n"
)

OTHER = "key,rmsd\nL01,1.2\nL02,2.4\nL03,0.9\nL04,3.1\n"


@pytest.fixture
def csv(tmp_path):
    p = tmp_path / "measurements.csv"
    p.write_text(CSV)
    return p


@pytest.fixture
def built(tmp_path, csv):
    """A scaffolded project, and the summary the call returned."""
    out = tmp_path / "study"
    return out, scaffold.scaffold(out, csv)


# ---------------------------------------------------------------------------
# What it writes
# ---------------------------------------------------------------------------


def test_it_writes_a_project_that_parses(built):
    out, summary = built
    for name in ("context.toml", "Snakefile", "README.md", "data/measurements.csv"):
        assert (out / name).is_file(), name
    ctx = tomllib.loads((out / "context.toml").read_text())
    assert ctx["project"]["name"] == "study"
    assert [d["id"] for d in ctx["datasets"]] == ["measurements"]
    assert {v["name"] for v in ctx["variables"]} == {"key", "dG_exp", "n_atoms", "label", "never_filled"}
    assert summary["rows"] == 4 and summary["columns"] == 5


def test_nothing_it_writes_names_the_folder_the_data_came_from(built, csv):
    """`source` is published in the Croissant, and the path of a home folder says who the user is."""
    out, _ = built
    assert [p.name for p in out.rglob("*") if p.is_file() and str(csv.parent) in p.read_text(errors="replace")] == []


def test_the_column_types_are_read_off_the_data(built):
    """The types come from the function that also describes a project for Croissant, so the two cannot
    disagree. A column without values stays text, because nothing says that it holds numbers."""
    _, summary = built
    assert summary["datasets"][0]["types"] == {
        "key": "sc:Text",
        "dG_exp": "sc:Float",
        "n_atoms": "sc:Integer",
        "label": "sc:Text",
        "never_filled": "sc:Text",
    }


def test_a_space_in_the_header_is_no_part_of_a_name(tmp_path):
    """Many tables have one after each comma. `relate` takes it off, so a new project must not have it either. The
    Croissant file must, because other programs look for a column under the name that stands in the table."""
    from claimcheck.croissant import build

    (tmp_path / "t.csv").write_text("sample, proxy, assay\ns1, 1, 1.5\ns2, 2, 2.5\n")
    scaffold.scaffold(tmp_path / "p", tmp_path / "t.csv")
    assert '# x = "t.proxy"\n# y = "t.assay"\n' in (tmp_path / "p/context.toml").read_text()
    (table,) = build(tmp_path / "p")["recordSet"]
    assert [(f["name"], f["dataType"], f["source"]["extract"]["column"]) for f in table["field"]] == [
        ("sample", "sc:Text", "sample"),
        ("proxy", "sc:Integer", " proxy"),
        ("assay", "sc:Float", " assay"),
    ]


def test_a_column_that_is_only_a_header_is_called_out(built):
    """`never_filled` has four rows and no value in any of them. The new `context.toml` says so beside
    the column, before somebody builds a claim on it."""
    out, _ = built
    text = (out / "context.toml").read_text()
    assert "EMPTY: 0 of the 4 rows carry a value" in text


def test_the_data_is_pinned_by_digest_and_the_pin_is_live(built):
    """A file that a person supplied gets the origin `manual`, which asks for its source, the date and
    a sha256. If somebody replaces the CSV later, the project no longer loads."""
    out, _ = built
    ctx = tomllib.loads((out / "context.toml").read_text())
    spec = ctx["datasets"][0]
    assert spec["origin"] == "manual" and len(spec["sha256"]) == 64
    assert relate.check(out)["datasets"]["measurements"]["rows"] == 4

    (out / "data/measurements.csv").write_text(CSV.replace("-8.5", "-99.9"))
    with pytest.raises(DatasetError, match="not the file that was checked in"):
        relate.check(out)


# ---------------------------------------------------------------------------
# The two things it refuses to invent
# ---------------------------------------------------------------------------


def test_no_unit_is_declared_and_the_blank_changes_the_verdict(built):
    """A new project declares no units, and a claim on columns without one is `unverifiable`. Once the
    units are filled in, the same claim gets a real verdict."""
    out, _ = built
    ctx = tomllib.loads((out / "context.toml").read_text())
    assert all("unit" not in v for v in ctx["variables"]), "the scaffolder declared a unit it could not know"

    # A claim on two columns that have no unit yet.
    claim = (
        '\n[[relationships]]\nx = "measurements.dG_exp"\n'
        'y = "measurements.n_atoms"\nkind = "correlation"\n'
        'method = "pearson"\nclaimed = 0.0\n'
    )
    ctx_file = out / "context.toml"
    ctx_file.write_text(ctx_file.read_text() + claim)

    r = relate.check(out)["relationships"][0]
    assert r["verdict"] == "unverifiable"
    assert "no unit declared" in r["why"]

    # The same claim with both units filled in.
    ctx_file.write_text(
        ctx_file.read_text()
        .replace('name = "dG_exp"', 'name = "dG_exp"\nunit = "kcal/mol"')
        .replace('name = "n_atoms"', 'name = "n_atoms"\nunit = "1"')
    )
    r = relate.check(out)["relationships"][0]
    assert r["verdict"] in ("agrees", "refuted"), r["why"]


def test_no_claim_is_invented_and_the_template_names_real_columns(built):
    """A table never says what somebody claimed about it. So the new file holds no claim, only a
    template in comments, and that names columns which exist."""
    out, summary = built
    ctx = tomllib.loads((out / "context.toml").read_text())
    assert ctx.get("relationships", []) == []
    assert summary["relationships"] == 0
    text = (out / "context.toml").read_text()
    assert '# x = "measurements.dG_exp"' in text
    assert "# claimed = 0.0" in text and "\nclaimed" not in text


# ---------------------------------------------------------------------------
# What it refuses, and what it leaves alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad,text,match",
    [
        ("header_only", "a,b\n", "header and no data rows"),
        ("duplicate", "a,a\n1,2\n", "repeats the column name"),
        ("blank_name", "a,,b\n1,2,3\n", "blank column name"),
        ("semicolons", "a;b;c\n1;2;3\n", "not comma-separated"),
        ("a tab before the only name", "\tproxy\n0\t1.5\n", "not comma-separated"),
        ("no_columns", "\n\n", "no columns"),
    ],
)
def test_it_refuses_a_csv_that_would_scaffold_a_lie(tmp_path, bad, text, match):
    """A project made from one of these would fail on its first run or, worse, run and describe
    something that is not in the data."""
    src = tmp_path / f"{bad}.csv"
    src.write_text(text)
    with pytest.raises(scaffold.ScaffoldError, match=match):
        scaffold.scaffold(tmp_path / bad, src)
    assert not (tmp_path / bad).exists(), "a refusal left a half-written project behind, which somebody will run"


def test_a_table_that_is_not_utf8_ends_in_one_line(tmp_path, capsys):
    """An old instrument writes Latin-1. The odd byte can stand in the header or far down in the file."""
    for n, table in enumerate((b"name,E [\xc5]\na,1\n", b"name,E\n" + b"a,1\n" * 9999 + b"\xc5,1\n")):
        src = tmp_path / f"latin{n}.csv"
        src.write_bytes(table)
        assert scaffold.main([str(tmp_path / "new"), str(src)]) == 2
        assert f"error: latin{n}.csv is not UTF-8 text" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()


def test_a_misspelt_option_is_not_taken_for_a_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for argv, code in ((["--init", "--help"], 0), (["--init", "new", "--forse"], 2), (["--init"], 2)):
        with pytest.raises(SystemExit) as end:
            scaffold.main(argv)
        assert end.value.code == code and "usage:" in "".join(capsys.readouterr())
    assert not list(tmp_path.iterdir())


def test_options_may_stand_between_the_files(tmp_path, csv):
    assert scaffold.main([str(tmp_path / "new"), "--no-multi-agent", str(csv), "--name", "mine"]) == 0
    assert tomllib.loads((tmp_path / "new/context.toml").read_text())["project"]["name"] == "mine"


def test_the_same_data_with_the_defect_removed_is_accepted(tmp_path):
    src = tmp_path / "fine.csv"
    src.write_text("a,b\n1,2\n")
    assert scaffold.scaffold(tmp_path / "fine", src)["rows"] == 1


def test_it_will_not_write_into_a_directory_that_has_things_in_it(tmp_path, csv):
    out = tmp_path / "occupied"
    out.mkdir()
    (out / "important.txt").write_text("do not lose me\n")
    with pytest.raises(scaffold.ScaffoldError, match="not empty"):
        scaffold.scaffold(out, csv)
    assert (out / "important.txt").read_text() == "do not lose me\n"
    scaffold.scaffold(out, csv, force=True)
    assert (out / "context.toml").is_file()
    assert (out / "important.txt").is_file(), "force is not permission to delete"


def test_a_folder_that_already_holds_the_data_becomes_a_project_and_loses_nothing(tmp_path, capsys):
    """The usual start: the data, a README and a workflow are there before claimcheck is. The data
    file is in `data/` already, so it must not be copied onto itself."""
    out = tmp_path / "mine"
    (out / "data").mkdir(parents=True)
    mine = {"data/measurements.csv": CSV, "README.md": "# mine\n", "Snakefile": "rule mine:\n    shell: 'true'\n"}
    for rel, text in mine.items():
        (out / rel).write_text(text)
    assert scaffold.main([str(out), str(out / "data/measurements.csv"), "--force"]) == 0
    said = capsys.readouterr().out
    assert "kept as they were: Snakefile, README.md\n" in said and "include: RULES" in said
    assert {rel: (out / rel).read_text() for rel in mine} == mine
    assert relate.check(out)["datasets"]["measurements"]["rows"] == 4


@pytest.mark.parametrize("with_data", [False, True])
def test_a_project_is_not_written_over_even_by_force(built, csv, with_data):
    """`context.toml` holds the claims that people have registered, so not even `force` replaces it."""
    out, _ = built
    declared = (out / "context.toml").read_text() + '\n[[relationships]]\nid = "KEEP_ME"\n'
    (out / "context.toml").write_text(declared)
    with pytest.raises(scaffold.ScaffoldError, match="already holds a project"):
        scaffold.init_project(out, csv if with_data else None, force=True)
    assert (out / "context.toml").read_text() == declared


def test_other_data_under_the_same_name_is_not_replaced(tmp_path, csv):
    out = tmp_path / "mine"
    (out / "data").mkdir(parents=True)
    (out / "data/measurements.csv").write_text(OTHER)
    with pytest.raises(scaffold.ScaffoldError, match="holds other data"):
        scaffold.scaffold(out, csv, force=True)
    assert (out / "data/measurements.csv").read_text() == OTHER
    assert not (out / "context.toml").exists(), "a refusal must leave no half-project"


def test_a_missing_file_says_so_rather_than_scaffolding_an_empty_project(tmp_path):
    with pytest.raises(scaffold.ScaffoldError, match="no data file"):
        scaffold.scaffold(tmp_path / "x", tmp_path / "absent.csv")


def test_two_files_with_the_same_name_are_refused(tmp_path):
    """Both would be copied to `data/x.csv`, and only one of them would be left."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for d in ("a", "b"):
        (tmp_path / d / "x.csv").write_text("k,v\n1,2\n")
    with pytest.raises(scaffold.ScaffoldError, match="share a basename"):
        scaffold.scaffold(tmp_path / "out", [tmp_path / "a/x.csv", tmp_path / "b/x.csv"])


def test_a_column_name_that_breaks_toml_quoting_is_caught_not_shipped(tmp_path):
    """Python can read TOML but not write it, so `scaffold` puts the text together itself. A quote or a
    backslash in a column name has to come back as it was, and a line break too."""
    src = tmp_path / "nasty.csv"
    src.write_text('he said "hi",back\\slash,plain,"Energy\n(kJ/mol)","v.\n1"\n1,2,3,4,5\n')
    out = tmp_path / "nasty"
    scaffold.scaffold(out, src)
    ctx = tomllib.loads((out / "context.toml").read_text())
    assert {v["name"] for v in ctx["variables"]} == {
        'he said "hi"',
        "back\\slash",
        "plain",
        "Energy\n(kJ/mol)",
        "v.\n1",
    }
    assert '\\"hi\\"' in (out / "context.toml").read_text(), (
        "the quotes were not escaped, so this passed for another reason"
    )


# ---------------------------------------------------------------------------
# More than one file
# ---------------------------------------------------------------------------


def test_two_csvs_become_two_datasets_and_a_join_suggestion(tmp_path, csv):
    other = tmp_path / "geometry.csv"
    other.write_text(OTHER)
    out = tmp_path / "pair"
    summary = scaffold.scaffold(out, [csv, other])
    ctx = tomllib.loads((out / "context.toml").read_text())
    assert [d["id"] for d in ctx["datasets"]] == ["measurements", "geometry"]
    assert len(summary["datasets"]) == 2
    text = (out / "context.toml").read_text()
    # `key` is the only column that both files have. It is offered as a comment, because a shared
    # name does not prove that it says which rows belong together.
    assert '# join = "key"' in text


def test_the_template_for_two_files_is_a_claim_about_both(tmp_path):
    """Both files have a column `repeat`, and a claim about how that goes with an energy would mean nothing. So x is
    the energy of the first file and y that of the second. With the comment signs away `validate` has nothing to say
    but that the units are missing."""
    from claimcheck import validate

    for name, energy in (("computed", "dG_calc"), ("measured", "dG_exp")):
        (tmp_path / f"{name}.csv").write_text(f"ligand,repeat,{energy}\nA,1,-8.1\nB,1,-7.2\nC,1,-6.4\n")
    out = tmp_path / "pair"
    scaffold.scaffold(out, [tmp_path / "computed.csv", tmp_path / "measured.csv"], multi_agent=False)
    head, template = (out / "context.toml").read_text().split("# [[relationships]]")
    text = head + "[[relationships]]" + re.sub("(?m)^# ", "", template)
    (claim,) = tomllib.loads(text)["relationships"]
    assert (claim["x"], claim["y"], claim["join"]) == ("computed.dG_calc", "measured.dG_exp", "ligand")
    problems = validate.validate(out, context_text=text)["problems"]
    assert [(p["category"], p["name"]) for p in problems] == [("missing_unit", "dG_calc"), ("missing_unit", "dG_exp")]


# ---------------------------------------------------------------------------
# The new project works
# ---------------------------------------------------------------------------


def test_the_first_commands_it_names_need_no_snakemake(tmp_path, csv, capsys):
    """A plain install does not have it. So the printed commands and the first ones in the README are claimcheck's."""
    out = tmp_path / "my study"
    assert scaffold.main([str(out), str(csv), "--no-multi-agent"]) == 0
    printed = capsys.readouterr().out
    assert f"python -m claimcheck.relate '{out}'" in printed and "snakemake" not in printed
    first = (out / "README.md").read_text().split("```")[1]
    assert "python -m claimcheck.relate ." in first and "snakemake" not in first


def test_the_readme_leads_from_a_table_to_results_that_can_be_graded(built):
    """First the claims are checked by hand, then Snakemake runs with the options that the README gives, and then come
    the grades from its record. With `-c1` alone it would leave out the verdicts, because they are there already."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    out, _ = built
    assert relate.main([str(out)]) == 0
    options = re.search(r"(?m)^snakemake (.*)$", (out / "README.md").read_text())[1].split()
    for name in ("Snakefile", "AGENTS.md", "research/plan.md"):
        assert re.findall("snakemake -c1[^`]*", (out / name).read_text()) == [f"snakemake {' '.join(options)}"], name
    r = subprocess.run(
        [*sm, *options], cwd=str(out), capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO)}
    )
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]

    claims = json.loads((out / "results/claims.json").read_text())
    assert claims["relationships"] == [], "the scaffolder invented a claim"
    assert claims["datasets"]["measurements"]["rows"] == 4

    croissant = json.loads((out / "results/croissant.json").read_text())
    assert len(croissant["recordSet"][0]["field"]) == 5

    graded = grading.grade_all(out)
    assert graded["results/claims.json"].grade == "EXECUTED"
    assert graded["results/claims.json"].rule == "check_claims"
    assert graded["results/croissant.json"].quotable
    # A person supplied the data, so there is no run behind it and its grade is NONE. The reason says why.
    data = graded["data/measurements.csv"]
    assert (data.grade, data.quotable) == ("NONE", False)
    assert "manual dataset" in data.why
    assert (out / "results/graph.ttl").is_file() and (out / "results/dcat.ttl").is_file()


def test_the_first_run_of_a_new_project_does_not_need_rdflib(built, tmp_path):
    """`rdflib` is optional. Without it a first `snakemake -c1` still has to finish, and only leave out
    the files that need it."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    out, _ = built
    # A Python in which `import rdflib` fails, as if it were not installed.
    (tmp_path / "blocked/rdflib").mkdir(parents=True)
    (tmp_path / "blocked/rdflib/__init__.py").write_text("raise ModuleNotFoundError(\"No module named 'rdflib'\")\n")
    python = tmp_path / "python-without-rdflib"
    python.write_text(f'#!/bin/sh\nPYTHONPATH="{tmp_path / "blocked"}:$PYTHONPATH" exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    r = subprocess.run(
        [*sm, "-c1"],
        cwd=str(out),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO), "CLAIMCHECK_PY": str(python)},
    )
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert (out / "results/claims.json").is_file() and (out / "results/croissant.json").is_file()
    assert not (out / "results/graph.ttl").exists(), "rdflib was not blocked, so this tested nothing"


def test_the_generated_croissant_declares_no_unit_it_was_not_given(built):
    """A unit that nobody filled in must not turn up in the published description either."""
    out, _ = built
    from claimcheck.croissant import build
    from claimcheck.namespace import NS

    doc = build(out)
    fields = [f for rs in doc["recordSet"] for f in rs["field"]]
    assert fields, "nothing was described"
    assert all(f"{NS}unit" not in f for f in fields)
    assert {f["dataType"] for f in fields} == {"sc:Text", "sc:Float", "sc:Integer"}


# ---------------------------------------------------------------------------
# The files for research with several AI agents, and a project without data yet (`--init`)
# ---------------------------------------------------------------------------


def test_default_scaffold_emits_multi_agent_research_files(built):
    out, summary = built
    assert summary["multi_agent"] is True
    for rel in ("AGENTS.md", "research/plan.md", "research/subagents.jsonl"):
        assert (out / rel).is_file(), rel
    ctx = tomllib.loads((out / "context.toml").read_text())
    assert ctx["research"]["pattern"] == "orchestrator-worker"
    assert ctx["research"]["roles"]["subagent"]["handoff"] == "filesystem"


def test_scaffold_no_multi_agent_omits_research_schema(tmp_path, csv):
    out = tmp_path / "plain"
    summary = scaffold.scaffold(out, csv, multi_agent=False)
    assert summary["multi_agent"] is False
    assert not (out / "research").exists()
    assert not (out / "AGENTS.md").exists()
    ctx = tomllib.loads((out / "context.toml").read_text())
    assert "research" not in ctx
    assert scaffold.main([str(tmp_path / "plain_cli"), str(csv), "--no-multi-agent"]) == 0
    assert not (tmp_path / "plain_cli" / "research").exists()


def test_init_project_zero_csv_validates_and_runs_pipeline(tmp_path):
    from claimcheck import validate, workflow

    out = tmp_path / "new_research"
    assert scaffold.main(["--init", str(out), "--name", "alpha_study"]) == 0
    for rel in (
        "context.toml",
        "Snakefile",
        "README.md",
        "AGENTS.md",
        "research/plan.md",
        "research/subagents.jsonl",
    ):
        assert (out / rel).is_file(), rel
    # There is nothing in the README about columns that are not there.
    readme = (out / "README.md").read_text()
    assert "There are no data yet" in readme and "your data" not in readme
    text = (out / "context.toml").read_text()
    ctx = tomllib.loads(text)
    assert ctx["project"]["name"] == "alpha_study"
    assert ctx["research"]["pattern"] == "orchestrator-worker"
    # The new file has a template in comments. Without the comment signs it is a dataset, a variable and a claim.
    template = text[text.index("# [[datasets]]") :].split("\n# ---")[0]
    filled = tomllib.loads(text.replace(template, re.sub("(?m)^# ?", "", template)))
    assert len(filled["datasets"]) == len(filled["variables"]) == len(filled["relationships"]) == 1

    val = validate.validate(out)
    assert val["n_errors"] == 0, val["problems"]

    # It runs without a single claim, with Snakemake if there is one and without it otherwise.
    sm = snakemake_cmd()
    if sm is not None:
        r = subprocess.run(
            [*sm, "-c1", "results/claims.json", "results/croissant.json"],
            cwd=str(out),
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO)},
        )
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
        graded = grading.grade_all(out)
        assert graded["results/claims.json"].grade == "EXECUTED"
    else:
        res = workflow.run_pipeline(out, target="results/croissant.json", force_fallback=True)
        assert res["ok"], res["error_summary"]
        assert (out / "results" / "claims.json").is_file()
        assert (out / "results" / "croissant.json").is_file()
