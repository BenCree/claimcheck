"""Job records say why a run was started, what would have counted as success, and what came out.

Snakemake does not know these things, and it has no record at all of a job that went to a cluster without it. A record
that says more than it can show is refused, and most of these tests also show a similar record that is allowed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claimcheck.jobs import VERDICTS, Job, JobError, JobLog, check_job
from claimcheck.namespace import BASE, of_project

REPO = Path(__file__).resolve().parents[1]
#: How the addresses of the project below start, which is called `t`.
OWN = of_project("t")


def rec(**over) -> dict:
    """A record that passes every check. A test changes one field of it, so nothing else can be the reason for a
    refusal."""
    d = {
        "id": "1001",
        "question": "does the second score rank the hits better than the first?",
        "expected": ["results/batch_7/energies.csv"],
        "check": "python check_batch.py",
        "verdict": "agrees",
        "generated": ["results/batch_7/energies.csv"],
        "started": "2026-08-04T09:12:00",
        "ended": "2026-08-04T11:48:00",
        "agent": "cluster",
    }
    return d | over


def log(*records: dict, **kw) -> JobLog:
    return JobLog.from_lines([json.dumps(r) for r in records], **kw)


def project(tmp_path: Path, *records: dict, jobs_table: str | None = None) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "jobs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    table = '[jobs]\nrecords = "jobs.jsonl"\nagent = "cluster"\n' if jobs_table is None else jobs_table
    (root / "context.toml").write_text('[project]\nname = "t"\n\n' + table)
    return root


# ---------------------------------------------------------------------------
# The verdicts are those of `relate`
# ---------------------------------------------------------------------------


def test_the_verdicts_are_relates_verdicts_and_not_a_second_set():
    """With a word more in one of the two modules, the same evidence could be judged in two ways."""
    from claimcheck.relate import STATUS

    assert VERDICTS == STATUS
    assert set(VERDICTS) == {"agrees", "refuted", "unverifiable"}
    assert set(VERDICTS.values()) == {"measured", "falsified", "untested"}


# ---------------------------------------------------------------------------
# Records that are refused, and similar ones that are allowed
# ---------------------------------------------------------------------------


def test_a_record_with_no_question_is_refused_and_one_with_a_question_is_not():
    """That something ran is in the records of the cluster anyway. Why it ran is only here."""
    assert log(rec()).jobs[0].question
    with pytest.raises(JobError, match="has no 'question'"):
        log(rec(question=""))


def test_a_verdict_over_nothing_declared_is_refused():
    """Where nobody said what would count as success, no check can fail, and a verdict means nothing. A command that
    checks the result is enough, also without a list of files."""
    with pytest.raises(JobError, match="could have failed"):
        log(rec(expected=[], check="", generated=[]))
    ok = log(rec(expected=[], check="python check.py", generated=[]))
    assert ok.jobs[0].adjudicable and ok.jobs[0].verdict == "agrees"


def test_a_pass_whose_declared_outputs_are_absent_is_refused():
    """A run can end without an error and still not write its files, and that is no success. A refuted job may have
    missing files, because that is what such a record says."""
    with pytest.raises(JobError, match="passed, and 1 of its 1 declared"):
        log(rec(generated=[]))
    failed = log(rec(verdict="refuted", generated=[]))
    assert failed.jobs[0].missing == ("results/batch_7/energies.csv",)


def test_confirming_outputs_and_recording_no_verdict_is_refused():
    """Somebody has looked at the files and does not say what came of it. A job whose files nobody has confirmed may
    wait for its verdict."""
    with pytest.raises(JobError, match="records no verdict"):
        log(rec(verdict=""))
    pending = log(rec(verdict="", generated=[]))
    assert pending.jobs[0].verdict == "" and pending.jobs[0].adjudicable


def test_a_verdict_outside_the_vocabulary_is_refused():
    with pytest.raises(JobError, match="the vocabulary has 3"):
        log(rec(verdict="PASS"))
    assert log(rec(verdict="unverifiable", generated=[])).jobs[0].status == "untested"


# ---------------------------------------------------------------------------
# A job without a criterion has not failed
# ---------------------------------------------------------------------------


def test_nothing_declared_is_counted_apart_from_failures():
    """If the jobs without a criterion stood among the failures, a reader would soon skip the whole list."""
    lg = log(
        rec(id="a"),
        rec(id="b", verdict="refuted", generated=[]),
        rec(id="c", expected=[], check="", verdict="", generated=[]),
    )
    s = lg.summary()
    assert s["jobs"] == 3
    assert s["by_verdict"] == {"agrees": 1, "refuted": 1, "unadjudicated": 1}
    assert s["nothing_declared_to_check"] == 1
    assert s["adjudicable"] == 2
    assert [j.id for j in lg.undeclared()] == ["c"]


# ---------------------------------------------------------------------------
# Reading the log
# ---------------------------------------------------------------------------


def test_a_truncated_last_line_stops_the_load_rather_than_being_skipped():
    """Every job adds a line to the file, so an interrupted write leaves half a line at the end. That line is about the
    latest job, and leaving it out would hide it. Empty lines do no harm."""
    good = json.dumps(rec())
    assert len(JobLog.from_lines([good, "", "  "]).jobs) == 1
    with pytest.raises(JobError, match="line 2 is not JSON"):
        JobLog.from_lines([good, '{"id": "trunc", "ques'])


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ('{"id": null, "question": "q"}', "no 'id'"),
        ('{"id": "1", "question": null}', "no 'question'"),
        ('{"id": "1", "question": "q", "expected": "a.csv"}', "line 1: `expected` has to be a list"),
        ('{"id": "1", "question": "q", "generated": "a.csv"}', "line 1: `generated` has to be a list"),
        ("5", "line 1 is not a JSON object"),
    ],
)
def test_a_line_with_the_wrong_kind_of_value_is_refused(line, why):
    with pytest.raises(JobError, match=why):
        JobLog.from_lines([line])


def test_two_records_under_one_id_are_refused():
    """Two records of one job may contradict each other, and taking the later one would hide that."""
    with pytest.raises(JobError, match="line 1 and line 2"):
        log(rec(), rec(verdict="refuted", generated=[]))


def test_the_table_default_agent_fills_in_and_a_record_may_override_it():
    lg = log(rec(agent=""), rec(id="x", agent="workstation"), agent="cluster")
    assert [j.agent for j in lg.jobs] == ["cluster", "workstation"]


def test_no_jobs_table_is_refused_rather_than_answered_empty(tmp_path):
    """That nothing was started and that nobody wrote it down are two different answers."""
    root = project(tmp_path, rec())
    (root / "context.toml").write_text('[project]\nname = "t"\n')
    with pytest.raises(JobError, match="no \\[jobs\\] table"):
        JobLog.from_project(root)


def test_a_missing_records_file_is_refused_rather_than_read_as_empty(tmp_path):
    root = project(tmp_path, rec())
    (root / "jobs.jsonl").unlink()
    with pytest.raises(JobError, match="A missing log is not an empty one"):
        JobLog.from_project(root)


def test_from_project_reads_the_declared_file(tmp_path):
    lg = JobLog.from_project(project(tmp_path, rec(), rec(id="b")))
    assert [j.id for j in lg.jobs] == ["1001", "b"]
    assert lg.source == "jobs.jsonl"
    assert lg.report()["jobs"][0]["question"].startswith("does the second score")


# ---------------------------------------------------------------------------
# The records as RDF, in the vocabulary PROV
# ---------------------------------------------------------------------------


def _graph(tmp_path, *records):
    pytest.importorskip("rdflib")
    from claimcheck.jobs import build

    return build(project(tmp_path, *records))


def test_an_expected_output_is_not_asserted_to_exist_and_a_confirmed_one_is(tmp_path):
    """PROV is a W3C standard for where things come from, and its `prov:generated` says that a file exists. The failed
    job here wanted the same file and did not make it, so for that job the file may stand in the plan only."""
    from rdflib import URIRef
    from rdflib.namespace import DCTERMS, PROV

    g = _graph(
        tmp_path,
        rec(id="ok"),
        rec(id="bad", verdict="refuted", generated=[], expected=["results/batch_7/energies.csv"]),
    )
    path = "results/batch_7/energies.csv"
    ent = URIRef(f"{OWN}entity/{path}")

    generators = {str(s) for s, _, _ in g.triples((None, PROV.generated, None))}
    assert f"{OWN}job/ok" in generators
    assert f"{OWN}job/bad" not in generators, "a refuted job asserted that its missing output exists"

    required = {str(s) for s, _, o in g.triples((None, DCTERMS.requires, None)) if str(o) == path}
    assert required == {f"{OWN}job/ok/criterion", f"{OWN}job/bad/criterion"}
    assert (None, PROV.generated, None) in g
    assert len(list(g.triples((None, PROV.generated, ent)))) == 1


def test_the_criterion_is_a_plan_reached_through_a_qualified_association(tmp_path):
    """The way from a job to its criterion uses only terms of PROV, so other programs can follow it."""
    from rdflib.namespace import PROV

    g = _graph(tmp_path, rec())
    from rdflib.namespace import RDF

    act = list(g.subjects(PROV.qualifiedAssociation, None))
    assert [str(a) for a in act] == [f"{OWN}job/1001"]
    assoc = next(g.objects(act[0], PROV.qualifiedAssociation))
    plan = next(g.objects(assoc, PROV.hadPlan))
    assert (plan, RDF.type, PROV.Plan) in g
    assert (assoc, RDF.type, PROV.Association) in g
    assert str(next(g.objects(assoc, PROV.agent))) == f"{BASE}agent/cluster"
    assert (act[0], PROV.wasAssociatedWith, None) in g


def test_the_question_lands_where_a_catalogue_reads_it(tmp_path):
    from rdflib import URIRef
    from rdflib.namespace import DCTERMS, PROV, RDF

    g = _graph(tmp_path, rec())
    job = URIRef(f"{OWN}job/1001")
    assert (job, RDF.type, PROV.Activity) in g
    desc = str(next(g.objects(job, DCTERMS.description)))
    assert desc.startswith("does the second score")


def test_a_superseded_job_says_so_in_dublin_core(tmp_path):
    """`dct:isReplacedBy` is a standard term for a job that was replaced by a later one."""
    from rdflib import URIRef
    from rdflib.namespace import DCTERMS

    g = _graph(tmp_path, rec(id="old", verdict="", generated=[], superseded_by="new"))
    assert (URIRef(f"{OWN}job/old"), DCTERMS.isReplacedBy, URIRef(f"{OWN}job/new")) in g


def test_a_timestamp_it_cannot_interpret_is_carried_and_not_reformatted(tmp_path):
    """A time in an unknown format is passed on as it was written. A guess could make the graph say something else than
    the log."""
    from rdflib import URIRef
    from rdflib.namespace import PROV, XSD

    g = _graph(tmp_path, rec(started="2026-08-04T09:12:00", ended="Tue 4 Aug"))
    job = URIRef(f"{OWN}job/1001")
    assert next(g.objects(job, PROV.startedAtTime)).datatype == XSD.dateTime
    ended = next(g.objects(job, PROV.endedAtTime))
    assert ended.datatype is None and str(ended) == "Tue 4 Aug"


def test_a_date_with_a_mistake_in_it_is_not_published_as_a_time(tmp_path):
    from rdflib.namespace import PROV

    g = _graph(tmp_path, rec(ended="2026-11-xx"))
    assert next(g.objects(None, PROV.endedAtTime)).datatype is None


def test_a_space_in_a_name_gives_a_valid_address(tmp_path):
    from rdflib import Graph

    from claimcheck.jobs import render

    odd = rec(id="run 1", agent="my cluster", expected=["my x.csv"], generated=["my x.csv"], superseded_by="run 2")
    names = {str(node) for node in Graph().parse(data=render(project(tmp_path, odd)), format="turtle").all_nodes()}
    for end in ("job/run%201", "agent/my%20cluster", "entity/my%20x.csv", "job/run%202"):
        assert any(name.endswith(end) for name in names), end


def test_a_job_with_nothing_declared_emits_no_plan(tmp_path):
    """An empty plan would look as if somebody had said what counts as success."""
    from rdflib.namespace import PROV

    g = _graph(tmp_path, rec(expected=[], check="", verdict="", generated=[]))
    assert not list(g.subjects(PROV.hadPlan, None))
    assert list(g.triples((None, None, PROV.Activity)))


# ---------------------------------------------------------------------------
# The module reads records and writes none
# ---------------------------------------------------------------------------


def test_it_writes_nothing_and_hashes_nothing():
    """Snakemake keeps the record of a run, and this module must not write a second one. It must not start a job
    either."""
    import ast

    tree = ast.parse((REPO / "claimcheck" / "jobs.py").read_text())
    # The docstring of the module may name these words to say what it does not do, so it is left out.
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        tree.body.pop(0)
    code = ast.unparse(tree)
    for banned in (
        "hashlib",
        "sha256",
        "md5",
        "write_text",
        "mkdir",
        "subprocess",
        "sbatch",
        "ssh",
        "Popen",
        "urlopen",
    ):
        assert banned not in code, f"jobs.py reaches for {banned!r}"


def test_check_job_is_reachable_on_its_own():
    """The checks work without a file, a project or RDF."""
    check_job(Job(id="a", question="why", expected=("x",), check="c", verdict="agrees", generated=("x",)))
    with pytest.raises(JobError):
        check_job(Job(id="a", question=""))


# ---------------------------------------------------------------------------
# The example has all three kinds of jobs
# ---------------------------------------------------------------------------


def test_the_example_demonstrates_pass_refute_and_nothing_declared():
    """One job has passed, one was refuted, and for one nobody said what counts as success. A reader who saw only the
    first would not learn what the refusals are for."""
    lg = JobLog.from_project(REPO / "examples" / "energy_vs_affinity")
    s = lg.summary()
    assert s["by_verdict"] == {"agrees": 1, "refuted": 1, "unadjudicated": 1}
    assert s["nothing_declared_to_check"] == 1
    assert s["questions_recorded"] == s["jobs"] == 3


def test_the_examples_refuted_job_publishes_no_entity_for_its_missing_output():
    """The same as for the made-up jobs above, on the example that comes with claimcheck."""
    pytest.importorskip("rdflib")
    from rdflib import URIRef
    from rdflib.namespace import DCTERMS, PROV

    from claimcheck.jobs import build

    g = build(REPO / "examples" / "energy_vs_affinity")
    refuted = URIRef(f"{of_project('made_up_energy_vs_affinity')}job/score-2026-08-05")
    assert not list(g.objects(refuted, PROV.generated))
    plan = next(g.objects(next(g.objects(refuted, PROV.qualifiedAssociation)), PROV.hadPlan))
    assert [str(o) for o in g.objects(plan, DCTERMS.requires)] == ["results/ordering.csv"]
