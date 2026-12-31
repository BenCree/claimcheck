"""Claims of two projects must stay apart when their graphs are merged into one.

In RDF everything is named by a web address, an IRI, and two graphs with the same IRI speak about the same thing. If
every project called its first claim `https://w3id.org/claimcheck/relationship/1`, one claim in the merged graph would
have the verdicts of many.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("rdflib")
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from claimcheck.graph import build
from claimcheck.namespace import BASE, NS

TL = NS
SC = "https://schema.org/"

#: A thing can have only one of each of these. Two values mean that two things were taken for one.
SINGLE_VALUED = (
    f"{TL}verdict",
    f"{TL}estimate",
    f"{TL}claimed",
    f"{TL}method",
    f"{TL}claimId",
    f"{SC}sha256",
    f"{TL}inDataset",
)


def _write(root: Path, project: str, claims: list[dict], sha: str) -> Path:
    """A project with the files that a graph is made from. The names of the dataset, the columns and the file are the
    same every time, so everything that could be mixed up is there."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(exist_ok=True)
    (root / "context.toml").write_text(f'[project]\nname = "{project}"\ntitle = "t"\nlicense = "CC0-1.0"\n')
    (root / "results/claims.json").write_text(json.dumps({"project": project, "relationships": claims}))
    (root / "results/croissant.json").write_text(
        json.dumps(
            {
                "distribution": [{"name": "edges_csv", "sha256": sha, f"{TL}origin": "computed"}],
                "recordSet": [
                    {
                        f"{TL}dataset": "edges",
                        "field": [
                            {
                                "name": "ddg_on",
                                "description": "d",
                                f"{TL}unit": "kcal/mol",
                                "source": {"fileObject": {"@id": "edges_csv"}},
                            },
                            {
                                "name": "ddg_off",
                                "description": "d",
                                f"{TL}unit": "kcal/mol",
                                "source": {"fileObject": {"@id": "edges_csv"}},
                            },
                        ],
                    }
                ],
            }
        )
    )
    return root


def _claim(cid: str, estimate: float, verdict: str, claimed: float, lo: float, hi: float) -> dict:
    return {
        "id": cid,
        "x": "edges.ddg_on",
        "y": "edges.ddg_off",
        "kind": "correlation",
        "method": "spearman",
        "claimed": claimed,
        "estimate": estimate,
        "ci_lo": lo,
        "ci_hi": hi,
        "resampling_unit": "edge",
        "verdict": verdict,
        "status": "tested",
        "why": f"{cid}: recomputed",
        "evidence": {"source": "s", "locator": f"{cid} :: row", "extracted_by": "human"},
    }


@pytest.fixture(scope="module")
def planted(tmp_path_factory) -> tuple[Graph, Graph]:
    """Two projects that differ only in their names, the names and numbers of their claims, and the digest of the
    file."""
    d = tmp_path_factory.mktemp("planted")
    a = _write(
        d / "a",
        "alpha_experiment",
        [
            _claim("A1_a_known_answer", 1.0, "agrees", 1.0, 0.99, 1.0),
            _claim("A2_the_order_changes", 0.42, "refuted", 0.9, 0.31, 0.53),
        ],
        "a" * 64,
    )
    b = _write(
        d / "b",
        "beta_experiment",
        [
            _claim("B1_a_known_answer", -1.0, "refuted", 1.0, -1.0, -0.99),
            _claim("B2_water_helps", 0.01, "unverifiable", 0.5, -0.24, 0.38),
        ],
        "b" * 64,
    )
    return build(a), build(b)


@pytest.fixture(scope="module")
def merged(planted) -> Graph:
    """Both graphs in one. They are written as text and read again, because that is how a reader gets them."""
    ga, gb = planted
    m = Graph()
    for g in (ga, gb):
        m.parse(data=g.serialize(format="turtle"), format="turtle")
    return m


# ---------------------------------------------------------------------------
# Every claim is there, and none is mixed up with another
# ---------------------------------------------------------------------------


def test_the_two_graphs_share_no_relationship_iri(planted):
    """Both projects have a first and a second claim, so names made from the position would be the same in both."""
    ga, gb = planted
    sa = {str(s) for s in ga.subjects(RDF.type, URIRef(f"{TL}Relationship"))}
    sb = {str(s) for s in gb.subjects(RDF.type, URIRef(f"{TL}Relationship"))}
    assert len(sa) == 2 and len(sb) == 2, (sa, sb)
    assert not (sa & sb), f"same IRI in two experiments: {sorted(sa & sb)}"


def test_the_merged_store_holds_every_claim_and_loses_none(merged):
    """Two claims with one name would become one, and there would be fewer than four."""
    rels = set(merged.subjects(RDF.type, URIRef(f"{TL}Relationship")))
    assert len(rels) == 4, sorted(str(r) for r in rels)
    ids = {str(o) for o in merged.objects(None, URIRef(f"{TL}claimId"))}
    assert ids == {"A1_a_known_answer", "A2_the_order_changes", "B1_a_known_answer", "B2_water_helps"}, ids


def test_no_subject_in_the_merged_store_is_two_things_at_once(merged):
    """This looks at every kind of thing at once. If only the claims had names of their own, the file `edges_csv` would
    have two digests."""
    bad = {}
    for p in SINGLE_VALUED:
        for s in set(merged.subjects(URIRef(p), None)):
            vals = {str(o) for o in merged.objects(s, URIRef(p))}
            if len(vals) > 1:
                bad[f"{s} {p}"] = sorted(vals)
    assert not bad, f"conflated subjects: {bad}"


def test_each_file_and_column_keeps_its_own_digest(merged):
    """Both projects have a file called `edges_csv` with different content. Each claim has to lead to the digest of its
    own file."""
    rows = list(
        merged.query(f"""
        PREFIX tl: <{TL}> PREFIX sc: <{SC}>
        SELECT ?cid ?sha WHERE {{
          ?rel tl:claimId ?cid ; tl:x ?x .
          ?x tl:inFile ?f . ?f sc:sha256 ?sha }}""")
    )
    by_claim = {}
    for cid, sha in rows:
        by_claim.setdefault(str(cid), set()).add(str(sha))
    assert len(by_claim) == 4, by_claim
    for cid, shas in by_claim.items():
        assert len(shas) == 1, f"{cid} reaches {len(shas)} digests: {shas}"
    assert {next(iter(s)) for s in by_claim.values()} == {"a" * 64, "b" * 64}


# ---------------------------------------------------------------------------
# The name of a claim
# ---------------------------------------------------------------------------


def test_a_claim_can_be_found_by_the_id_people_use(merged):
    """People know a claim by its id, so a query has to find it by that."""
    rows = list(
        merged.query(f"""
        PREFIX tl: <{TL}> PREFIX sc: <{SC}>
        SELECT ?project ?verdict ?estimate WHERE {{
          ?rel tl:claimId "A2_the_order_changes" ;
               tl:inProject ?p ; tl:verdict ?verdict ; tl:estimate ?estimate .
          ?p sc:name ?project }}""")
    )
    assert len(rows) == 1, rows
    project, verdict, estimate = rows[0]
    assert str(project) == "alpha_experiment"
    assert str(verdict) == "refuted"
    assert float(estimate) == pytest.approx(0.42)


def test_the_iri_is_derivable_from_the_experiment_and_the_claim_id(planted):
    """Whoever wants to cite a claim can write down its IRI from the name of the project and the id of the claim."""
    ga, _ = planted
    want = URIRef(f"{BASE}exp/alpha_experiment/relationship/A2_the_order_changes")
    assert (want, RDF.type, URIRef(f"{TL}Relationship")) in ga


def test_inserting_a_claim_does_not_rewrite_the_others(tmp_path):
    """If the names came from the position, a new claim at the top would move all the others, and every reference to
    them would lead to a different claim."""
    old = [_claim("C1_first", 0.1, "agrees", 0.1, 0.0, 0.2), _claim("C2_second", 0.2, "agrees", 0.2, 0.1, 0.3)]
    new = [_claim("C0_inserted", 0.9, "agrees", 0.9, 0.8, 1.0), *old]
    before = build(_write(tmp_path / "before", "gamma", old, "c" * 64))
    after = build(_write(tmp_path / "after", "gamma", new, "c" * 64))

    def iris(g):
        return {str(s) for s in g.subjects(RDF.type, URIRef(f"{TL}Relationship"))}

    assert iris(before) < iris(after), (iris(before), iris(after))
    assert len(iris(after)) == 3
    # A claim that was there before keeps its IRI, so a reference to it still leads to it.
    for cid in ("C1_first", "C2_second"):
        want = URIRef(f"{BASE}exp/gamma/relationship/{cid}")
        assert (want, RDF.type, URIRef(f"{TL}Relationship")) in before
        assert (want, RDF.type, URIRef(f"{TL}Relationship")) in after


def test_an_undeclared_id_is_derived_from_content_not_position(tmp_path):
    """A claim without an id gets a name made from what it says, because its position may change. The two claims here
    have the same columns and the same method, and differ in the number that is claimed."""

    def anon(claimed, est):
        c = _claim("", est, "agrees", claimed, est - 0.1, est + 0.1)
        del c["id"]
        return c

    pair = [anon(1.0, 0.95), anon(0.0, 0.05)]
    g = build(_write(tmp_path / "d", "delta", pair, "d" * 64))
    iris = {str(s) for s in g.subjects(RDF.type, URIRef(f"{TL}Relationship"))}
    assert len(iris) == 2, iris
    assert not any(s.rsplit("/", 1)[-1].isdigit() for s in iris), iris
    assert all("unnamed-" in s for s in iris), iris
    declared = {str(o) for o in g.objects(None, URIRef(f"{TL}claimIdDeclared"))}
    assert declared == {"false"}, declared

    # In the other order they have the same names.
    g2 = build(_write(tmp_path / "d2", "delta", pair[::-1], "d" * 64))
    assert iris == {str(s) for s in g2.subjects(RDF.type, URIRef(f"{TL}Relationship"))}


def test_identical_declarations_do_not_collapse_onto_one_node(tmp_path):
    """Two claims without an id that say the same would get one name, so the second one gets a number."""

    def anon():
        c = _claim("", 0.5, "agrees", 0.5, 0.4, 0.6)
        del c["id"]
        return c

    g = build(_write(tmp_path / "e", "epsilon", [anon(), anon()], "e" * 64))
    iris = {str(s) for s in g.subjects(RDF.type, URIRef(f"{TL}Relationship"))}
    assert len(iris) == 2, iris


# ---------------------------------------------------------------------------
# What the merged graph can be asked
# ---------------------------------------------------------------------------


def test_a_non_numeric_claimed_value_is_left_out_not_emitted_as_a_double(tmp_path):
    """A text such as "None" that is marked as a number is worse than no number. The claim would look as if it had one,
    and a query for all claims above a limit would still leave it out without a word."""
    bad = _claim("Z1_claimed_is_a_string", 0.5, "agrees", 0.5, 0.4, 0.6)
    bad["claimed"] = "None"
    bad["ci_lo"] = "None"
    g = build(_write(tmp_path / "z", "zeta", [bad], "f" * 64))
    ttl = g.serialize(format="turtle")
    assert '"None"' not in ttl, ttl
    assert (None, URIRef(f"{TL}claimed"), None) not in g
    assert (None, URIRef(f"{TL}ciLow"), None) not in g
    # The claim itself is there, and so is the end of the interval that is a number.
    assert list(g.objects(None, URIRef(f"{TL}claimId"))), "the claim vanished"
    assert list(g.objects(None, URIRef(f"{TL}ciHigh")))
    # The text can be read again, and nothing is lost.
    assert len(Graph().parse(data=ttl, format="turtle")) == len(g)


def test_the_interval_travels_so_unresolved_is_askable(merged):
    """An interval with zero inside means that the question is still open. A query can only ask for that when both ends
    of the interval are in the graph."""
    rows = list(
        merged.query(f"""
        PREFIX tl: <{TL}>
        SELECT ?cid ?lo ?hi WHERE {{
          ?rel tl:claimId ?cid ; tl:ciLow ?lo ; tl:ciHigh ?hi .
          FILTER (?lo <= 0.0 && ?hi >= 0.0) }}""")
    )
    assert [str(r[0]) for r in rows] == ["B2_water_helps"], rows


def test_a_cross_experiment_query_names_the_experiment(merged):
    """All refuted claims of both projects, each with the name of its project."""
    rows = list(
        merged.query(f"""
        PREFIX tl: <{TL}> PREFIX sc: <{SC}>
        SELECT ?project ?cid WHERE {{
          ?rel tl:verdict "refuted" ; tl:claimId ?cid ; tl:inProject ?p .
          ?p sc:name ?project }} ORDER BY ?project ?cid""")
    )
    assert [(str(a), str(b)) for a, b in rows] == [
        ("alpha_experiment", "A2_the_order_changes"),
        ("beta_experiment", "B1_a_known_answer"),
    ], rows


# ---------------------------------------------------------------------------
# The names that projects do share, and a claim that another project decides
# ---------------------------------------------------------------------------

EVI = "https://w3id.org/EVI#"


def _with_belief(root: Path, claim: str) -> Path:
    """Add two nodes, one claim about them, and two results: one with a space in its name and one in a folder."""
    with (root / "context.toml").open("a") as fh:
        fh.write(
            '[belief.rests_on]\n"my scores.csv" = "docked pose"\n"results/scores.csv" = "docked pose"\n'
            '[[belief.nodes]]\nid = "docked pose"\nkind = "method"\n'
            '[[belief.nodes]]\nid = "crystal"\nkind = "method"\n'
            f'[[belief.claims]]\nsubject = "docked pose"\npredicate = "approximates"\nobject = "crystal"\n{claim}\n'
        )
    return root


def test_a_space_in_a_shared_name_is_encoded_and_a_slash_stays(tmp_path):
    """A graph with a space in an IRI cannot be written. Encoding the slash too would rename the paths in the graphs
    that exist already."""
    g = build(_with_belief(_write(tmp_path, "p", [], "a" * 64), 'status = "assumed"'))
    back = {str(s) for s in Graph().parse(data=g.serialize(format="turtle"), format="turtle").subjects()}
    assert {
        f"{BASE}node/docked%20pose",
        f"{BASE}artefact/my%20scores.csv",
        f"{BASE}artefact/results/scores.csv",
    } <= back


def test_a_claim_that_another_project_decides_is_not_linked_to_a_relationship_of_this_one(tmp_path):
    """Both projects have a relationship R1. Only the one of the owner settled the claim."""
    r1 = [_claim("R1", 0.42, "agrees", 0.4, 0.31, 0.53) | {"status": "measured"}]
    owner = _with_belief(_write(tmp_path / "owner", "owner", r1, "a" * 64), 'tested_by = "R1"')
    reader = _with_belief(_write(tmp_path / "reader", "reader", r1, "b" * 64), 'defined_in = "owner"')

    def supported(root: Path, project: str) -> int:
        """How many claims of the belief table the relationship R1 of a project supports."""
        rel = URIRef(f"{BASE}exp/{project}/relationship/R1")
        return len(list(build(root).objects(rel, URIRef(f"{EVI}supports"))))

    assert supported(owner, "owner") == 1 and supported(reader, "reader") == 0
