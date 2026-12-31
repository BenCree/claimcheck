"""Tests of `corpus`, which merges the graphs of many projects into one.

In RDF everything is named by a web address, an IRI, and two things with the same IRI become one thing without any
error, so the merge reports names that clash. The tests check that it finds them, that it stays silent when there are
none, and that it knows the names that projects share on purpose.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("rdflib")

from claimcheck import corpus
from claimcheck.corpus import (
    SHARED_BY_DESIGN,
    _kind,
    ask,
    conflated,
    kind_table,
    merge,
    programme_table,
    questions,
    read_sources,
    table,
)
from claimcheck.namespace import BASE

TTL_HEAD = """\
@prefix cr: <http://mlcommons.org/croissant/> .
@prefix sc: <https://schema.org/> .
@prefix tl: <https://w3id.org/claimcheck/ns#> .
"""


def _experiment(root: Path, name: str, ttl_body: str, n_claims: int) -> Path:
    """One project folder with a graph and a list of claims. The graph is written by hand, because claimcheck would not
    write names that clash."""
    d = root / name
    (d / "results").mkdir(parents=True, exist_ok=True)
    (d / "results/graph.ttl").write_text(TTL_HEAD + ttl_body)
    (d / "results/claims.json").write_text(
        json.dumps({"project": name, "relationships": [{"id": f"{name}_{i}"} for i in range(n_claims)]})
    )
    return d


def _clean(name: str, claim: str, sha: str) -> str:
    """A graph as claimcheck writes it. The names of its files, columns and claims contain the project, as
    `exp/<name>/`."""
    e = f"{BASE}exp/{name}"
    return f"""\
<{BASE}project/{name}> a sc:Dataset ;
    sc:name "{name}" ;
    sc:distribution <{e}/file/edges_csv> .

<{e}/file/edges_csv> a cr:FileObject ;
    sc:name "edges_csv" ; sc:sha256 "{sha}" ; tl:origin "computed" .

<{e}/records/edges.ddg> a cr:Field ;
    sc:name "ddg" ; tl:inDataset "edges" ; tl:unit "kcal/mol" ;
    tl:inFile <{e}/file/edges_csv> .

<{e}/relationship/{claim}> a tl:Relationship ;
    tl:claimId "{claim}" ; tl:method "spearman" ; tl:verdict "agrees" ;
    tl:estimate 0.5 ; tl:inProject <{BASE}project/{name}> ;
    tl:x <{e}/records/edges.ddg> .
"""


def _old(name: str, claim: str, sha: str) -> str:
    """The same graph with names that leave the project out, so that every project has a `relationship/1`."""
    return f"""\
<{BASE}project/{name}> a sc:Dataset ;
    sc:name "{name}" ;
    sc:distribution <{BASE}file/edges_csv> .

<{BASE}file/edges_csv> a cr:FileObject ;
    sc:name "edges_csv" ; sc:sha256 "{sha}" ; tl:origin "computed" .

<{BASE}records/edges.ddg> a cr:Field ;
    sc:name "ddg" ; tl:inDataset "edges" ; tl:unit "kcal/mol" ;
    tl:inFile <{BASE}file/edges_csv> .

<{BASE}relationship/1> a tl:Relationship ;
    tl:claimId "{claim}" ; tl:method "spearman" ; tl:verdict "agrees" ;
    tl:estimate 0.5 ; tl:x <{BASE}records/edges.ddg> .
"""


# Two projects, once with names that do not clash and once with names that do. Each fixture has a folder of its own,
# because a test that uses both would otherwise find the files of the second one twice. The folder after `projects/` is
# the programme that a project belongs to.
@pytest.fixture
def clean(tmp_path):
    r = tmp_path / "clean/projects"
    a = _experiment(r / "alpha/experiments", "a_exp", _clean("a_exp", "A1_one", "a" * 64), 1)
    b = _experiment(r / "beta/experiments", "b_exp", _clean("b_exp", "B1_one", "b" * 64), 1)
    return [("a_exp", a), ("b_exp", b)]


@pytest.fixture
def broken(tmp_path):
    r = tmp_path / "broken/projects"
    a = _experiment(r / "alpha/experiments", "a_exp", _old("a_exp", "A1_one", "a" * 64), 1)
    b = _experiment(r / "beta/experiments", "b_exp", _old("b_exp", "B1_one", "b" * 64), 1)
    return [("a_exp", a), ("b_exp", b)]


# ---------------------------------------------------------------------------
# Clashing names are reported, and a merge without them is not
# ---------------------------------------------------------------------------


def test_a_clean_corpus_reports_no_collision(clean):
    _, report = merge(clean)
    assert report["projects"] == 2
    assert report["relationships"] == 2
    offenders = [s for s in report["shared_iris"] if not s["shared_by_design"]]
    assert not offenders, offenders
    assert not report["conflated"], report["conflated"]


def test_the_old_scheme_is_caught_and_named(broken):
    """Without this the result above would say nothing, because a check that never finds anything calls every merge
    clean."""
    _g, report = merge(broken)
    offenders = {s["iri"]: s for s in report["shared_iris"] if not s["shared_by_design"]}
    assert f"{BASE}relationship/1" in offenders, sorted(offenders)
    assert f"{BASE}file/edges_csv" in offenders, sorted(offenders)
    assert offenders[f"{BASE}relationship/1"]["projects"] == ["a_exp", "b_exp"]

    # `conflated` finds the same in another way: one node has two digests and two claim ids.
    bad = {(c["subject"], c["predicate"]) for c in report["conflated"]}
    assert (f"{BASE}file/edges_csv", "https://schema.org/sha256") in bad, bad
    assert any(p.endswith("claimId") for _, p in bad), bad

    # Two claims went in and one came out, and nothing raised an error.
    assert report["relationships"] == 1
    assert sum(i["claims_json_relationships"] for i in report["per_project"].values()) == 2


def test_conflated_is_silent_on_a_graph_that_is_merely_large(clean):
    g, _ = merge(clean)
    assert conflated(g) == []


# ---------------------------------------------------------------------------
# Names that projects share on purpose
# ---------------------------------------------------------------------------


def test_a_concept_two_experiments_name_is_a_join_not_a_collision(tmp_path):
    """The nodes of the belief graph are ideas such as `heavy_atom_count`. Two projects that use the same name mean the
    same thing, and joining them is what connects the projects."""
    body = """
<https://w3id.org/claimcheck/node/heavy_atom_count> a tl:Node ;
    sc:name "heavy_atom_count" ; tl:nodeKind "descriptor" .
"""
    a = _experiment(tmp_path / "projects/alpha/experiments", "a_exp", _clean("a_exp", "A1_one", "a" * 64) + body, 1)
    b = _experiment(tmp_path / "projects/beta/experiments", "b_exp", _clean("b_exp", "B1_one", "b" * 64) + body, 1)
    _, report = merge([("a_exp", a), ("b_exp", b)])
    shared = {s["iri"]: s for s in report["shared_iris"]}
    node = f"{BASE}node/heavy_atom_count"
    assert node in shared, sorted(shared)
    assert shared[node]["shared_by_design"] is True
    assert not [s for s in report["shared_iris"] if not s["shared_by_design"]]
    assert node.startswith(SHARED_BY_DESIGN)
    # Both projects say the same about the node, so there is nothing to report.
    assert not report["conflated"], report["conflated"]


def test_two_experiments_disagreeing_about_a_shared_node_is_caught(tmp_path):
    """Sharing a name is safe only while both projects mean the same by it. Here one calls `pocket_shape` a descriptor
    and the other a method."""

    def body(kind, label):
        return f"""
<{BASE}node/pocket_shape> a tl:Node ;
    rdfs:label "{label}" ; tl:nodeKind "{kind}" .
"""

    head = "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
    a = _experiment(
        tmp_path / "projects/alpha/experiments",
        "a_exp",
        head + _clean("a_exp", "A1_one", "a" * 64) + body("descriptor", "pocket shape"),
        1,
    )
    b = _experiment(
        tmp_path / "projects/beta/experiments",
        "b_exp",
        head + _clean("b_exp", "B1_one", "b" * 64) + body("method", "a different thing entirely"),
        1,
    )
    _, report = merge([("a_exp", a), ("b_exp", b)])
    bad = {(c["subject"], c["predicate"].rsplit("#", 1)[-1]) for c in report["conflated"]}
    assert (f"{BASE}node/pocket_shape", "nodeKind") in bad, bad
    assert (f"{BASE}node/pocket_shape", "label") in bad, bad


# ---------------------------------------------------------------------------
# The tables, which a project can make claims about
# ---------------------------------------------------------------------------


def test_the_kind_table_carries_the_control_from_the_old_graphs(clean, broken):
    """One row for each kind of thing, such as a file or a claim, with a 1 if no two projects share a name of that
    kind. The graphs with clashing names are the control. Without a clash there, a 1 would prove nothing."""
    _, report = merge(clean)
    _, control = merge(broken)
    rows = {r["kind"]: r for r in kind_table(report, control)}
    assert rows, "no kinds in the table"
    assert all(r["n_shared"] == 0 for r in rows.values()), rows
    for kind in ("relationship", "file", "records"):
        assert rows[kind]["is_scoped_kind"] == 1, rows[kind]
        assert rows[kind]["scoped_cleanly"] == 1, rows[kind]
        assert rows[kind]["scoped_cleanly_control"] == 0, rows[kind]
        assert rows[kind]["n_shared_control"] >= 1, rows[kind]
    # The name of a project is its own in both sets, so this kind proves nothing and its cells stay empty. The number
    # of clashes can still be read.
    assert rows["project"]["is_scoped_kind"] == 0, rows["project"]
    assert rows["project"]["scoped_cleanly"] == "", rows["project"]
    assert rows["project"]["scoped_cleanly_control"] == "", rows["project"]
    assert rows["project"]["n_shared_control"] == 0, rows["project"]


def test_a_kind_the_control_never_had_is_blank_not_clean(clean, tmp_path):
    """The graph of the control has a project and a claim, and no file or column. The empty cells say so. A 1 would
    speak for the claim without a reason. `binomial_count` leaves an empty cell out, but any number other than 0 and 1
    makes it refuse the whole claim."""
    body = f'<{BASE}exp/c_exp/relationship/C1> a tl:Relationship ; tl:claimId "C1" .'
    _, control = merge([("c_exp", _experiment(tmp_path / "control", "c_exp", body, 1))])
    _, report = merge(clean)
    rows = {r["kind"]: r for r in kind_table(report, control)}
    assert rows["relationship"]["scoped_cleanly_control"] == 1, rows["relationship"]
    for kind in ("file", "records"):
        assert rows[kind]["scoped_cleanly_control"] == rows[kind]["n_shared_control"] == "", rows[kind]
    # Without any control the cells of every kind are empty.
    assert all(r["scoped_cleanly_control"] == r["n_shared_control"] == "" for r in kind_table(report, None))


def test_the_kind_table_fails_on_a_corpus_that_still_collides(broken):
    _, report = merge(broken)
    rows = {r["kind"]: r for r in kind_table(report)}
    for kind in ("relationship", "file", "records"):
        assert rows[kind]["scoped_cleanly"] == 0, rows[kind]
        assert rows[kind]["n_shared"] >= 1, rows[kind]


def test_the_programme_table_detects_a_claim_lost_in_the_merge(clean, broken):
    """A programme is a group of projects, one folder below `projects/`."""
    ok = programme_table(merge(clean)[1])
    assert {r["programme"] for r in ok} == {"alpha", "beta"}, ok
    assert all(r["all_claims_in_corpus"] == 1 for r in ok), ok
    assert sum(r["n_claims_json"] for r in ok) == 2

    bad = programme_table(merge(broken)[1])
    assert sum(r["all_claims_in_corpus"] for r in bad) == 0, bad
    # Both claims are called `relationship/1`, so the merged node belongs to neither project. A count of 1 would say
    # that one of the two claims had survived.
    assert sum(r["n_in_corpus"] for r in bad) == 0, bad
    assert sum(r["n_claims_json"] for r in bad) == 2, bad


def test_the_ownership_table_is_one_row_per_iri(clean):
    _, report = merge(clean)
    rows = table(report)
    assert len({r["iri"] for r in rows}) == len(rows)
    assert all(r["one_experiment_only"] == 1 for r in rows), rows
    assert {r["kind"] for r in rows} >= {"relationship", "file", "records"}
    assert all(r["experiments"] for r in rows), "an IRI with no owner named"


# ---------------------------------------------------------------------------
# One bad file, and the smaller parts
# ---------------------------------------------------------------------------


def test_an_unreadable_graph_is_quarantined_and_the_rest_merge(tmp_path):
    """One file that cannot be read must not cost all the others. It is listed with the reason."""
    a = _experiment(tmp_path / "projects/alpha/experiments", "a_exp", _clean("a_exp", "A1_one", "a" * 64), 1)
    b = _experiment(tmp_path / "projects/beta/experiments", "b_exp", "this is not turtle <<<", 1)
    c = tmp_path / "projects/gamma/experiments/c_exp"
    c.mkdir(parents=True)
    _, report = merge([("a_exp", a), ("b_exp", b), ("c_exp", c)])
    assert report["projects"] == 1
    assert report["relationships"] == 1
    reasons = {q["project"]: q["reason"] for q in report["quarantined"]}
    assert set(reasons) == {"b_exp", "c_exp"}, reasons
    assert "will not parse" in reasons["b_exp"]
    assert "no results/graph.ttl" in reasons["c_exp"]


def test_kind_reads_the_kind_from_either_scheme():
    assert _kind(f"{BASE}exp/p/relationship/A1") == "relationship"
    assert _kind(f"{BASE}relationship/1") == "relationship"
    assert _kind(f"{BASE}node/x") == "node"
    assert _kind(f"{BASE}exp/p/records/ds.col") == "records"


def test_every_question_runs_and_none_of_them_errors(clean):
    """`ask` goes on when a question raises an error, so that the others are still answered. A mistake in one of them
    could then stay hidden."""
    g, _ = merge(clean)
    answers = ask(g)
    assert set(answers) == set(questions()), sorted(answers)
    errors = {k: v["error"] for k, v in answers.items() if "error" in v}
    assert not errors, errors
    for name, a in answers.items():
        assert a["question"].strip(), name
        assert a["n_rows"] == len(a["rows"]), name


def test_the_questions_that_must_find_something_do(clean):
    """A question that can never find anything answers nothing."""
    g, _ = merge(clean)
    answers = ask(g)
    # Q3 goes from a claim to the name of its column, and each project has one.
    assert answers["Q3_claims_on_one_column_across_experiments"]["n_rows"] == 2
    # Q6 looks for claims without an id, and here every claim has one.
    assert answers["Q6_claims_with_no_claim_id_in_the_graph"]["n_rows"] == 0


def test_a_refuted_claim_and_a_claim_without_an_id_are_found(tmp_path):
    """Q1 looks for refuted claims and Q6 for claims without an id. Here there is one of each."""
    refuted = _clean("a_exp", "A1_one", "a" * 64).replace('"agrees"', '"refuted"')
    nameless = _clean("b_exp", "B1_one", "b" * 64).replace('tl:claimId "B1_one" ; ', "")
    g, _ = merge(
        [("a_exp", _experiment(tmp_path, "a_exp", refuted, 1)), ("b_exp", _experiment(tmp_path, "b_exp", nameless, 1))]
    )
    answers = ask(g)
    (q1,) = answers["Q1_refuted_claims_by_experiment"]["rows"]
    assert "A1_one" in q1, q1
    assert answers["Q6_claims_with_no_claim_id_in_the_graph"]["rows"] == [[f"{BASE}exp/b_exp/relationship/B1_one"]]


def test_sources_are_read_with_comments_skipped(tmp_path):
    p = tmp_path / "sources.tsv"
    p.write_text("# a comment\n\nalpha\t/tmp/alpha\nbeta\t/tmp/beta\n")
    assert read_sources(p) == [("alpha", Path("/tmp/alpha")), ("beta", Path("/tmp/beta"))]


def test_two_folders_with_one_name_count_as_one_project_and_the_command_says_so(clean, tmp_path, capsys):
    sources = tmp_path / "sources.tsv"
    sources.write_text("".join(f"same\t{folder}\n" for _, folder in clean))
    assert corpus.main([str(sources), "none", *(str(tmp_path / f"out{i}") for i in range(5))]) == 0
    printed = capsys.readouterr().out
    assert "WARNING: 2 folders have the name 'same'" in printed and ", 1 experiments, " in printed


def test_a_list_without_a_single_graph_ends_in_one_line_and_writes_nothing(tmp_path, monkeypatch, capsys):
    sources = tmp_path / "sources.tsv"
    sources.write_text(f"alpha\t{tmp_path}\n")
    outputs = [str(tmp_path / f"out{i}") for i in range(5)]
    monkeypatch.setattr("sys.argv", ["corpus", str(sources), "none", *outputs])
    assert corpus.main() == 2
    assert "results/graph.ttl" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["sources.tsv"]


def test_a_relative_path_has_the_same_programme_as_the_full_one():
    info = {"claims_json_relationships": 0, "relationship_iris": []}
    folders = ("projects/x/a", "/home/me/projects/x/b", "x/c")
    report = {"_minted": {}, "per_project": {d: {**info, "dir": d} for d in folders}}
    assert [(r["programme"], r["n_experiments"]) for r in programme_table(report)] == [("x", 3)]
