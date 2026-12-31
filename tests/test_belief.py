"""Tests of the belief graph: when a claim is refuted, which other results are in doubt, and which are not.

A warning that travels too far is as bad as one that stops too early, so a test where a warning arrives mostly has a
partner where none may arrive. The first tests take their cases from the tables in `vocabulary.py`, so a word that is
added there is tested at once.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from claimcheck import croissant, relate
from claimcheck import vocabulary as v
from claimcheck.belief import BeliefError, BeliefGraph, Claim, bearers, check_claim

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"

#: Some statuses are refused without evidence. This fills the field where the test is about something else.
_EV = "stated by the fixture"


def claim(subject: str, predicate: str, obj: str, status: str = "assumed", **extra) -> dict:
    """The claim `subject --predicate--> obj`, with evidence if its status needs some."""
    d: dict = {"subject": subject, "predicate": predicate, "object": obj, "status": status}
    if v.STATUSES[status]["evidence_required"]:
        d["evidence"] = _EV
    return d | extra


def graph(
    claims: list[dict], nodes=("a", "b", "c", "d"), rests_on=None, recomputed=None, kind="method"
) -> BeliefGraph:
    """A belief graph over these claims. `rests_on` says which nodes a file or a dataset rests on."""
    return BeliefGraph.from_dict(
        {"nodes": [{"id": n, "kind": kind} for n in nodes], "claims": claims, "rests_on": dict(rests_on or {})},
        recomputed=recomputed,
    )


# ---------------------------------------------------------------------------
# Every word of the vocabulary, one test per column of its tables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("predicate", sorted(v.PREDICATES))
def test_every_predicate_moves_staleness_exactly_where_its_row_says(predicate):
    """The column `stale`: which end has to be computed again when the other one changes? For some verbs neither, and
    that is tested as well."""
    g = graph([claim("a", predicate, "b", "falsified")], nodes=("a", "b"))
    direction = v.PREDICATES[predicate]["stale"]
    if direction == "backward":
        assert g.stale_table() == [("b", "a")]
    elif direction == "forward":
        assert g.stale_table() == [("a", "b")]
    else:
        assert g.stale_table() == [], f"{predicate} declares stale=None and made something stale anyway"


@pytest.mark.parametrize("predicate", sorted(v.PREDICATES))
def test_every_predicate_delivers_its_caveat_to_the_end_its_row_names(predicate):
    """The column `doubt`: whose numbers need the warning? When a cheap score was said to stand in for a reference and
    does not, that is a problem of the score and not of the reference."""
    g = graph([claim("a", predicate, "b", "falsified")], nodes=("a", "b"), rests_on={"A": "a", "B": "b"})
    got = {name for name in ("A", "B") if g.caveats_on(name)}
    doubt = v.PREDICATES[predicate]["doubt"]
    expected = {v.TO_SUBJECT: {"A"}, v.TO_OBJECT: {"B"}}.get(doubt, {"A", "B"})
    assert got == expected, f"{predicate} ({doubt}) delivered to {got}"


@pytest.mark.parametrize("predicate", sorted(v.PREDICATES))
def test_doubt_crosses_exactly_the_predicates_that_declare_dependence(predicate):
    """The column `doubt`, one step further: does a warning about `y` travel on to `x`? `x` stands at the end that
    depends on the other one. A verb where neither end depends on the other must not pass the warning on."""
    doubt = v.PREDICATES[predicate]["doubt"]
    edge = (
        claim("y", predicate, "x", "by_construction")
        if doubt == v.TO_OBJECT
        else claim("x", predicate, "y", "by_construction")
    )
    far = claim("y", "approximates", "z", "falsified")
    g = graph([edge, far], nodes=("x", "y", "z"), rests_on={"X": "x"})
    delivered = [d["claim"] for d in g.caveats_on("X")]
    if doubt == v.NOWHERE:
        assert delivered == [], f"{predicate} declares doubt={doubt} and carried it anyway"
    else:
        assert delivered == ["y --approximates--> z"], predicate


@pytest.mark.parametrize("status", sorted(v.STATUSES))
def test_every_status_answers_both_questions_exactly_as_its_row_says(status):
    """Is there still an experiment to do, and does a number that rests on this claim need a warning? For most statuses
    the two answers are the same. A falsified claim has been tested, so it leaves nothing to do, and it still needs the
    warning."""
    g = graph([claim("a", "approximates", "b", status)], nodes=("a", "b"), rests_on={"A": "a"})
    row = v.STATUSES[status]
    assert bool(g.open_questions()) is row["open_question"], status
    assert bool(g.caveats_on("A")) is row["carries_caveat"], status


@pytest.mark.parametrize("status", sorted(v.STATUSES))
def test_evidence_is_demanded_exactly_where_the_row_says(status):
    bare = {"subject": "a", "predicate": "approximates", "object": "b", "status": status}
    if v.STATUSES[status]["evidence_required"]:
        with pytest.raises(BeliefError, match="requires evidence"):
            graph([bare], nodes=("a", "b"))
        graph([bare | {"evidence": _EV}], nodes=("a", "b"))  # with evidence it loads
    else:
        graph([bare], nodes=("a", "b"))  # it loads without


@pytest.mark.parametrize("kind", v.NODE_KINDS)
def test_every_declared_node_kind_loads(kind):
    g = graph([], nodes=("a",), kind=kind)
    assert g.nodes["a"].kind == kind


def test_a_node_kind_outside_the_vocabulary_is_refused():
    with pytest.raises(BeliefError, match="unknown kind"):
        graph([], nodes=("a",), kind="widget")


def test_the_two_columns_disagree_on_exactly_one_predicate():
    """Two methods that share an assumption are in doubt together, but a change of one does not make the other one out
    of date. If another verb turns up here, somebody should look at why."""
    assert v.DISAGREE == ("shares_approximation_with",), v.DISAGREE


def test_the_derived_status_lists_are_derived():
    """The two lists differ in one word: a falsified claim carries a warning and leaves nothing to test."""
    assert set(v.CARRIES_CAVEAT) - set(v.OPEN_QUESTION) == {"falsified"}
    assert set(v.OPEN_QUESTION) - set(v.CARRIES_CAVEAT) == set()


# ---------------------------------------------------------------------------
# How a warning travels through the graph
# ---------------------------------------------------------------------------


def test_a_refutation_reaches_the_surrogate_and_not_the_reference():
    """The surrogate was said to approximate the reference and does not. That is bad news about the surrogate. The
    reference is what showed it."""
    g = graph(
        [claim("surrogate", "approximates", "reference", "falsified")],
        nodes=("surrogate", "reference"),
        rests_on={"S": "surrogate", "R": "reference"},
    )
    assert len(g.caveats_on("S")) == 1
    assert g.caveats_on("R") == [], "the yardstick is not implicated"


def test_the_edge_that_carries_doubt_and_no_staleness():
    """Two methods that make the same assumption. When one of them changes, the other need not be computed again. When
    the assumption turns out to be wrong, both are in doubt."""
    g = graph(
        [
            claim("a", "shares_approximation_with", "b", "by_construction"),
            claim("b", "approximates", "c", "falsified"),
        ],
        nodes=("a", "b", "c"),
        rests_on={"A": "a"},
    )
    assert g.stale_if("b") == [], "nothing is recomputed when a peer changes"
    assert [d["claim"] for d in g.caveats_on("A")] == ["b --approximates--> c"]


def test_a_shared_assumption_is_symmetric_and_not_transitive():
    """`a` and `b` share one assumption, `b` and `c` share another one. That gives `a` and `c` nothing in common, so a
    doubt about `c` reaches `b` and stops there."""
    claims = [
        claim("a", "shares_approximation_with", "b", "by_construction"),
        claim("b", "shares_approximation_with", "c", "by_construction"),
        claim("c", "approximates", "d", "falsified"),
    ]
    g = graph(claims, rests_on={"A": "a", "B": "b"})
    assert [d["claim"] for d in g.caveats_on("B")] == ["c --approximates--> d"]
    assert g.caveats_on("A") == [], "a and c share no assumption"


def test_a_cycle_does_not_make_a_node_stale_because_of_itself():
    g = graph(
        [claim("a", "depends_on", "b", "by_construction"), claim("b", "depends_on", "a", "by_construction")],
        nodes=("a", "b"),
    )
    assert g.stale_if("a") == ["b"]
    assert g.stale_if("b") == ["a"]


def test_a_self_loop_terminates_and_reaches_nothing():
    g = graph([claim("a", "depends_on", "a", "by_construction")], nodes=("a",))
    assert g.stale_if("a") == []
    assert g.in_doubt("a") == []


def test_an_artefact_nobody_declared_is_not_a_clean_bill_of_health():
    """`caveats_on` gives an empty list for a name without warnings and for a misspelt one. `knows` tells the two
    apart, or a typo would look like good news."""
    g = graph([claim("a", "approximates", "b", "falsified")], nodes=("a", "b"), rests_on={"A": "a"})
    assert g.knows("A") and not g.knows("typo")
    assert g.caveats_on("typo") == []


def test_caveats_that_can_reach_nobody_are_counted():
    """When nothing is said to rest on anything, a warning has nowhere to go. The summary counts those too, because "0
    caveats" alone would look like good news."""
    g = graph([claim("a", "approximates", "b", "falsified")], nodes=("a", "b"))
    s = g.summary()
    assert s["caveat_deliveries"] == 0
    assert s["caveats_undeliverable"] == 1


# ---------------------------------------------------------------------------
# What is refused when a graph is loaded
# ---------------------------------------------------------------------------


def test_a_predicate_outside_the_vocabulary_is_refused():
    with pytest.raises(BeliefError, match="unknown predicate 'is_better_than'"):
        graph([claim("a", "is_better_than", "b", "assumed")], nodes=("a", "b"))
    graph([claim("a", "approximates", "b", "assumed")], nodes=("a", "b"))


def test_a_status_outside_the_vocabulary_is_refused():
    with pytest.raises(BeliefError, match="unknown status 'probably'"):
        graph([{"subject": "a", "predicate": "approximates", "object": "b", "status": "probably"}], nodes=("a", "b"))


def test_a_claim_about_an_undeclared_node_is_refused():
    """A misspelt name would otherwise become a node of its own, and no warning would pass through it."""
    with pytest.raises(BeliefError, match="object 'docked_pse'"):
        graph([claim("a", "depends_on", "docked_pse", "by_construction")], nodes=("a", "docked_pose"))
    graph([claim("a", "depends_on", "docked_pose", "by_construction")], nodes=("a", "docked_pose"))


def test_untested_may_not_carry_evidence():
    """If there is evidence, somebody has tested the claim and forgotten to change its status."""
    with pytest.raises(BeliefError, match="'untested' and carries evidence"):
        graph(
            [
                {
                    "subject": "a",
                    "predicate": "approximates",
                    "object": "b",
                    "status": "untested",
                    "evidence": "we did check, actually",
                }
            ],
            nodes=("a", "b"),
        )


def test_the_same_claim_twice_is_refused():
    """Writing a claim twice does not make it truer, and the summary would count it twice."""
    c = claim("a", "approximates", "b", "measured")
    with pytest.raises(BeliefError, match="is declared twice"):
        graph([c, dict(c)], nodes=("a", "b"))


def test_one_triple_under_two_statuses_is_legal_and_reported():
    """A claim that was measured once and falsified later is a history worth keeping, so it is no error. It is
    reported, so that somebody looks at it."""
    g = graph(
        [claim("a", "approximates", "b", "measured"), claim("a", "approximates", "b", "falsified")], nodes=("a", "b")
    )
    assert g.contradictions() == [("a", "approximates", "b", ["falsified", "measured"])]
    assert g.summary()["contradictory_triples"] == 1


def test_resting_on_a_node_that_does_not_exist_is_refused():
    """Nothing else would go wrong. The file would get no warnings, and look better supported than it is."""
    with pytest.raises(BeliefError, match="rests_on\\['A'\\] names 'ghost'"):
        graph([claim("a", "approximates", "b", "falsified")], nodes=("a", "b"), rests_on={"A": "ghost"})


def test_a_node_declared_twice_is_refused():
    with pytest.raises(BeliefError, match="declared twice"):
        BeliefGraph.from_dict({"nodes": [{"id": "a", "kind": "method"}, {"id": "a", "kind": "reference"}]})


def test_a_predicate_the_doubt_column_does_not_classify_is_refused(monkeypatch):
    """Whoever adds a verb has to say how doubt travels along it. The error comes with the first claim that uses the
    verb, so a gap in the table does not stop everybody from importing the package."""
    monkeypatch.setitem(v.PREDICATES, "invented", {"stale": None, "doubt": "sideways", "meaning": "x"})
    with pytest.raises(BeliefError, match="is not one of"):
        check_claim(Claim("a", "invented", "b", "assumed"), {"a", "b"})


def test_bearers_covers_every_doubt_kind():
    """`bearers` says beside which end of a claim its warning belongs. Where no doubt travels, there is no reason to
    prefer one end, so it is both."""
    seen = {
        v.PREDICATES[c.predicate]["doubt"]: bearers(c) for c in [Claim("a", p, "b", "assumed") for p in v.PREDICATES]
    }
    assert set(seen) == set(v.DOUBT_KINDS)
    assert seen[v.TO_SUBJECT] == ("a",)
    assert seen[v.TO_OBJECT] == ("b",)
    assert seen[v.BOTH_WAYS] == ("a", "b")
    assert seen[v.NOWHERE] == ("a", "b")


# ---------------------------------------------------------------------------
# A verdict of `relate` becomes the status of a claim
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """The example project with its verdicts computed here. Verdicts that somebody left in the folder would let the
    tests pass without computing anything."""
    work = tmp_path_factory.mktemp("belief") / "example"
    shutil.copytree(EXAMPLE, work)
    shutil.rmtree(work / "results", ignore_errors=True)
    (work / "results").mkdir(parents=True)
    (work / "results" / "claims.json").write_text(json.dumps(relate.check(work), indent=2) + "\n")
    # The tests of the RDF need the Croissant file too, because a claim finds its columns through it.
    (work / "results" / "croissant.json").write_text(json.dumps(croissant.build(work), indent=2) + "\n")
    return work


def test_relate_still_reports_the_two_verdicts_in_isolation(project):
    """The starting point: one claim agrees and one is refuted, and `claims.json` does not say that the first one is in
    trouble because of the second."""
    d = json.loads((project / "results/claims.json").read_text())
    assert d["verdicts"] == {"agrees": 1, "refuted": 1}
    assert not any("interaction_strength" in json.dumps(r) for r in d["relationships"])


def test_the_refuted_prediction_falsifies_the_claim_that_made_it(project):
    g = BeliefGraph.from_project(project)
    c = next(c for c in g.claims if c.tested_by == "energies.e_int_kcal ~ energies.n_lig_atoms")
    assert c.status == "falsified"
    assert "OUTSIDE" in c.evidence, "the caveat carries the interval that made it"
    assert str(c) == "energy --approximates--> interaction_strength"


def test_the_relationship_that_agreed_now_carries_the_other_ones_caveat(project):
    """The energy does go with the affinity, so that claim agrees. But the energy was assumed to measure the
    interaction, and that was refuted. Now every number of the `energies` dataset says so."""
    g = BeliefGraph.from_project(project)
    delivered = {d["claim"]: d for d in g.caveats_on("energies")}
    assert "energy --approximates--> interaction_strength" in delivered
    row = delivered["energy --approximates--> interaction_strength"]
    assert row["status"] == "falsified"
    assert row["recomputed_from"] == "energies.e_int_kcal ~ energies.n_lig_atoms"
    assert not row["open_question"], "a settled negative is not a to-do"


def test_a_caveat_arrives_from_two_edges_away(project):
    """`energies` rests on the energy, the energy is computed for a docked pose, and nobody has tested that this pose
    is the real one. No claim in `claims.json` mentions poses."""
    g = BeliefGraph.from_project(project)
    claims = [d["claim"] for d in g.caveats_on("energies")]
    assert "docked_pose --approximates--> crystal_pose" in claims
    assert g.in_doubt("energy") == ["crystal_pose", "docked_pose", "interaction_strength", "measured_affinity"]


def test_doubt_does_not_cross_supersedes_in_the_shipped_example(project):
    """The energy replaced an older docking score. An untested claim about that score has the same verb and the same
    object as the refuted one, but a replacement does not inherit the doubts about what it replaced."""
    g = BeliefGraph.from_project(project)
    claims = [d["claim"] for d in g.caveats_on("energies")]
    assert "older_docking_score --approximates--> interaction_strength" not in claims
    assert len(claims) == 2


def test_the_measured_reference_is_not_implicated(project):
    """The energy was judged against the measured affinity, so the affinity has nothing to answer for. A warning
    without a reason teaches people to ignore warnings."""
    g = BeliefGraph.from_project(project)
    assert g.knows("affinity")
    assert g.caveats_on("affinity") == []


def test_an_unverifiable_verdict_becomes_untested_and_carries_no_evidence(tmp_path):
    """`unverifiable` is no pass and no refutation, so the claim becomes `untested`: an open question that carries a
    warning. The reason that the check gave is about the check, so it does not count as evidence."""
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    ctx = work / "context.toml"
    ctx.write_text(
        ctx.read_text().replace('method = "pearson"', 'method = "somers_d"', 1)
    )  # a method that claimcheck does not have
    shutil.rmtree(work / "results", ignore_errors=True)
    (work / "results").mkdir(parents=True)
    (work / "results" / "claims.json").write_text(json.dumps(relate.check(work), indent=2) + "\n")

    g = BeliefGraph.from_project(work)
    c = next(c for c in g.claims if c.tested_by == "energies.e_int_kcal ~ affinity.experimental_pKD")
    assert c.status == "untested"
    assert c.evidence == ""
    assert c.open_question and c.carries_caveat
    assert any(d["claim"] == str(c) for d in g.caveats_on("energies"))


def test_a_status_beside_tested_by_is_refused(tmp_path):
    """The verdict would replace the status, but somebody who opens the file would still read it and believe it."""
    with pytest.raises(BeliefError, match="declares both `tested_by` and `status`"):
        graph(
            [{"subject": "a", "predicate": "approximates", "object": "b", "status": "measured", "tested_by": "x ~ y"}],
            nodes=("a", "b"),
            recomputed={"x ~ y": {"status": "falsified", "why": "w"}},
        )


def test_tested_by_naming_no_relationship_is_refused():
    with pytest.raises(BeliefError, match="names no relationship"):
        graph(
            [{"subject": "a", "predicate": "approximates", "object": "b", "tested_by": "p ~ q"}],
            nodes=("a", "b"),
            recomputed={"x ~ y": {"status": "falsified", "why": "w"}},
        )


def test_a_tested_claim_with_no_verdicts_to_read_is_refused(tmp_path):
    """Without the verdicts the status of the claim is not known, and must not be made up."""
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    shutil.rmtree(work / "results", ignore_errors=True)
    with pytest.raises(BeliefError, match="does not exist"):
        BeliefGraph.from_project(work)


def test_a_project_with_no_belief_table_is_refused_rather_than_answered(tmp_path):
    """An empty answer would look as if nothing were in doubt."""
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    ctx = work / "context.toml"
    ctx.write_text(ctx.read_text().split("[belief.rests_on]")[0])
    with pytest.raises(BeliefError, match="declares no \\[belief\\] table"):
        BeliefGraph.from_project(work)


def test_two_relationships_over_the_same_pair_cannot_be_named(tmp_path):
    """`tested_by` can name a relationship by its two columns. When two relationships have the same columns, that name
    could mean either of them, so it is refused, and the error says to use `id`."""
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    d = relate.check(work)
    d["relationships"].append(dict(d["relationships"][0]))
    (work / "results").mkdir(parents=True, exist_ok=True)
    (work / "results" / "claims.json").write_text(json.dumps(d, indent=2))
    with pytest.raises(BeliefError, match="are over that pair of columns"):
        BeliefGraph.from_project(work)


# ---------------------------------------------------------------------------
# The same graph as RDF, a list of facts of the form subject, verb, object. The two verbs that carry a doubt are those
# of EVI, a published vocabulary for evidence, so that other programs can follow them too.
# ---------------------------------------------------------------------------

# Everything that rests, over any number of steps, on something that was challenged.
_CHAIN = """
    PREFIX evi: <https://w3id.org/EVI#>
    SELECT DISTINCT ?x WHERE { ?v evi:directlyChallenges/evi:supports+ ?x }"""

# The same over one step only.
_ONE_HOP = """
    PREFIX evi: <https://w3id.org/EVI#>
    SELECT DISTINCT ?x WHERE { ?v evi:directlyChallenges/evi:supports ?x }"""


def test_the_property_chain_reaches_what_the_python_closure_reaches(project):
    """The same question answered twice on one graph: by our own search, and by a query that follows the two verbs of
    EVI. Both have to find the same dataset in doubt."""
    pytest.importorskip("rdflib")
    from claimcheck.graph import build
    from claimcheck.namespace import BASE

    g = build(project)
    derived = {str(r[0]).removeprefix(f"{BASE}artefact/") for r in g.query(_CHAIN) if f"{BASE}artefact/" in str(r[0])}
    bg = BeliefGraph.from_project(project)
    ours = {name for name in bg.rests_on if any(d["status"] == "falsified" for d in bg.caveats_on(name))}
    assert derived == ours == {"energies"}


def test_a_refutation_travels_the_same_way_if_tested_by_is_an_id(project, tmp_path):
    pytest.importorskip("rdflib")
    from claimcheck.graph import build

    work = tmp_path / "example"
    shutil.copytree(project, work)
    verdicts = json.loads((work / "results" / "claims.json").read_text())
    verdicts["relationships"][1]["id"] = "SIZE"
    (work / "results" / "claims.json").write_text(json.dumps(verdicts))
    text = (work / "context.toml").read_text()
    pair = 'tested_by = "energies.e_int_kcal ~ energies.n_lig_atoms"'
    assert pair in text
    (work / "context.toml").write_text(text.replace(pair, 'tested_by = "SIZE"'))

    def reached(g):
        """What the refutation reaches, without the relationship itself."""
        return {str(r[0]) for r in g.query(_CHAIN)}

    assert reached(build(work)) == reached(build(project)) != set()


def test_transitivity_is_what_makes_the_chain_reach_the_artefact(project):
    """`supports` is transitive: what supports a support is a support too. That is how the query reaches the dataset,
    which is several steps away from the refuted claim. With a single step it does not."""
    pytest.importorskip("rdflib")
    from claimcheck.graph import build
    from claimcheck.namespace import BASE

    g = build(project)
    one = {str(r[0]) for r in g.query(_ONE_HOP)}
    many = {str(r[0]) for r in g.query(_CHAIN)}
    assert many > one
    assert not any(x.startswith(f"{BASE}artefact/") for x in one)
    assert any(x.startswith(f"{BASE}artefact/") for x in many)


def test_the_reasoner_cannot_derive_doubt_that_nobody_challenged(project):
    """In RDF a missing fact says nothing, so no rule can conclude that nobody has tested a claim. Our own search warns
    about the untested pose and a reasoner does not. The file shows the status of the claim, and does not make up a
    refutation."""
    pytest.importorskip("rdflib")
    from claimcheck.graph import build
    from claimcheck.namespace import BASE

    g = build(project)
    reached = {str(r[0]) for r in g.query(_CHAIN)}
    bg = BeliefGraph.from_project(project)
    assumed = "docked_pose --approximates--> crystal_pose"
    assert assumed in [d["claim"] for d in bg.caveats_on("energies")]
    assert f"{BASE}node/crystal_pose" not in reached
    # The claim is in the graph, with its status, for a reader to see.
    rows = list(
        g.query(
            f"""
        PREFIX evi: <https://w3id.org/EVI#>
        PREFIX tl: <{BASE}ns#>
        SELECT ?s WHERE {{ ?c a evi:Claim ; tl:status "assumed" ; tl:subject ?s }}
        """
        )
    )
    assert f"{BASE}node/docked_pose" in {str(r[0]) for r in rows}


def test_the_peer_edge_is_not_rendered_as_a_transitive_property():
    """Two methods that share an assumption do not support each other. As `evi:supports`, which is transitive, this
    edge would also connect methods that share nothing. So it stays in the file as a claim only."""
    g = graph([claim("a", "shares_approximation_with", "b", "by_construction")], nodes=("a", "b"))
    assert g.supports_edges() == []
    directed = graph([claim("a", "approximates", "b", "by_construction")], nodes=("a", "b"))
    assert directed.supports_edges() == [("b", "a")]


def test_the_restated_axioms_are_exactly_evis_two(project):
    """The two rules are copied from EVI, and a copy has to be exact. The same two properties in the other order would
    be another rule."""
    pytest.importorskip("rdflib")
    from rdflib.collection import Collection
    from rdflib.namespace import OWL, RDF

    from claimcheck.evi import CHAIN, EVI, TRANSITIVE, axioms

    g = axioms()
    lst = g.value(EVI.indirectlyChallenges, OWL.propertyChainAxiom)
    assert lst is not None, "no property chain was emitted"
    assert list(Collection(g, lst)) == list(CHAIN)
    assert list(CHAIN) == [EVI.directlyChallenges, EVI.supports]
    assert (TRANSITIVE, RDF.type, OWL.TransitiveProperty) in g
    assert TRANSITIVE == EVI.supports


def test_the_data_graph_imports_evi_rather_than_only_restating_it(project):
    """A program that follows `owl:imports` gets the rules from EVI itself. The copy in `claimcheck.evi` is for one
    that does not."""
    pytest.importorskip("rdflib")
    from rdflib.namespace import OWL

    from claimcheck.evi import EVI_ONTOLOGY
    from claimcheck.graph import build

    g = build(project)
    assert EVI_ONTOLOGY in set(g.objects(None, OWL.imports))


def test_the_axioms_are_not_mixed_into_the_data_graph(project):
    """The rules contain nodes without a name. The graph of a project has none, so that two runs can be compared line
    by line."""
    pytest.importorskip("rdflib")
    from rdflib.namespace import OWL

    from claimcheck.graph import build

    g = build(project)
    assert not list(g.triples((None, OWL.propertyChainAxiom, None)))


# ---------------------------------------------------------------------------
# The report a consumer reads
# ---------------------------------------------------------------------------


def test_the_report_is_json_and_carries_both_questions(project):
    from claimcheck import belief

    doc = json.loads(belief.render(project))
    assert doc["summary"]["claims"] == 6
    assert doc["summary"]["recomputed"] == 2
    assert doc["summary"]["vocabulary"] == {
        "predicates": 13,
        "statuses": 7,
        "node_kinds": 7,
        "open_question_statuses": list(v.OPEN_QUESTION),
        "caveat_statuses": list(v.CARRIES_CAVEAT),
    }
    assert [q["claim"] for q in doc["open_questions"]]
    assert doc["caveats"] and all(c["artefact"] == "energies" for c in doc["caveats"])


def test_the_summary_counts_claims_and_deliveries_separately(project):
    """Two datasets that rest on the same node get the same two warnings. That is two warnings, delivered four
    times."""
    g = BeliefGraph.from_project(project)
    g.rests_on["energies_copy"] = ("energy",)
    s = g.summary()
    assert s["caveats"] == 2 and s["caveat_deliveries"] == 4


def test_a_bare_string_in_rests_on_is_refused_rather_than_answered():
    """`rests_on` is a plain dict, so a caller can put a string where a tuple belongs. Python would go through its
    letters, find no node with such a name, and report that nothing is in doubt."""
    g = graph([claim("a", "approximates", "b", status="falsified")], rests_on={"A": "a"})
    assert len(g.caveats_on("A")) == 1
    g.rests_on["A"] = "a"  # the mistake
    with pytest.raises(BeliefError, match="iterates as characters"):
        g.caveats_on("A")


# ---------------------------------------------------------------------------
# The belief graph needs no other package
# ---------------------------------------------------------------------------

# A Python that can import nothing but the standard library and claimcheck.
_BAN = """
import sys
ALLOWED = set(sys.stdlib_module_names) | {"claimcheck"}
class Ban:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] not in ALLOWED:
            raise ImportError("this must not be needed: " + name)
        return None
sys.meta_path.insert(0, Ban())
sys.path.insert(0, %r)
%s
"""


def _under_ban(body: str):
    import subprocess
    import sys as _sys

    return subprocess.run(
        [_sys.executable, "-c", _BAN % (str(REPO), body)], capture_output=True, text=True, cwd=str(REPO)
    )


def test_the_belief_model_answers_with_no_third_party_package_installed():
    """The question what is in doubt has to be answered on any machine, also where nothing else is installed. A
    developer has rdflib and would not notice that it is needed, so its import is banned here. The second half shows
    that the ban works."""
    good = _under_ban(
        "from claimcheck.belief import BeliefGraph\n"
        "g = BeliefGraph.from_dict({'nodes': [{'id': 'a', 'kind': 'method'},\n"
        "                                     {'id': 'b', 'kind': 'method'}],\n"
        "  'claims': [{'subject': 'a', 'predicate': 'approximates',\n"
        "              'object': 'b', 'status': 'falsified',\n"
        "              'evidence': 'we checked'}],\n"
        "  'rests_on': {'A': 'a'}})\n"
        "assert g.caveats_on('A'), 'answered nothing'\n"
        "print('OK')\n"
    )
    assert good.returncode == 0, good.stderr[-1500:]
    assert "OK" in good.stdout

    bad = _under_ban("import rdflib\nprint('OK')\n")
    assert bad.returncode != 0, "the ban let a third-party package through"
    assert "this must not be needed: rdflib" in bad.stderr


# ---------------------------------------------------------------------------
# `note`: the field for a nearby fact that is not evidence
# ---------------------------------------------------------------------------


def test_an_untested_claim_may_carry_a_note_and_may_not_carry_evidence():
    """That a method is 350 times cheaper is worth knowing, but it does not show that the method can replace the other
    one. So it belongs in `note`. In `evidence` it would make the claim look tested."""
    g = graph(
        [claim("a", "approximates", "b", status="untested", note="a is 350x cheaper, which is not why we believe it")]
    )
    assert g.claims[0].note.startswith("a is 350x")
    assert g.claims[0].evidence == ""
    assert g.claims[0].open_question

    with pytest.raises(BeliefError, match="'untested' and carries evidence"):
        graph([claim("a", "approximates", "b", status="untested", evidence="the same sentence in the wrong field")])


def test_a_note_reaches_the_reader_beside_the_caveat_and_stays_labelled():
    """The note comes with the warning, in a field of its own, so that nobody takes it for the evidence."""
    g = graph(
        [claim("a", "approximates", "b", status="falsified", note="the replacement is not ready either")],
        rests_on={"A": "a"},
    )
    (d,) = g.caveats_on("A")
    assert d["note"] == "the replacement is not ready either"
    assert d["evidence"] == _EV and d["evidence"] != d["note"]


def test_a_note_is_allowed_beside_tested_by_where_evidence_is_not():
    """The verdict supplies the evidence, so evidence written by hand would be a second answer. No verdict says what a
    claim means, so a note is allowed."""
    rec = {"x ~ y": {"status": "falsified", "why": "measured, and it is not"}}
    g = BeliefGraph.from_dict(
        {
            "nodes": [{"id": "a", "kind": "method"}, {"id": "b", "kind": "method"}],
            "claims": [
                {
                    "subject": "a",
                    "predicate": "approximates",
                    "object": "b",
                    "tested_by": "x ~ y",
                    "note": "on 12 rows, all one target",
                }
            ],
        },
        recomputed=rec,
    )
    assert g.claims[0].status == "falsified"
    assert g.claims[0].note == "on 12 rows, all one target"
    assert g.claims[0].evidence == "measured, and it is not"


# ---------------------------------------------------------------------------
# `rests_on` as a list: one artefact, several nodes
# ---------------------------------------------------------------------------


def test_an_artefact_resting_on_several_nodes_inherits_from_every_one():
    """One step of a workflow can rest on several things, such as a representation and a strategy. Naming only one of
    them would report half of the doubt, and nobody would see that the other half is missing."""
    claims = [claim("a", "approximates", "c", status="falsified"), claim("b", "approximates", "d", status="falsified")]
    both = graph(claims, rests_on={"R": ["a", "b"]})
    assert len(both.caveats_on("R")) == 2

    one = graph(claims, rests_on={"R": ["a"]})
    assert len(one.caveats_on("R")) == 1


def test_the_caveat_names_which_declared_node_carried_it():
    """The first question about a warning is where it comes from."""
    g = graph(
        [claim("a", "approximates", "c", status="falsified"), claim("b", "approximates", "d", status="falsified")],
        rests_on={"R": ["a", "b"]},
    )
    via = {d["claim"]: d["rests_on"] for d in g.caveats_on("R")}
    assert via["a --approximates--> c"] == ["a"]
    assert via["b --approximates--> d"] == ["b"]


def test_a_bare_string_still_loads_as_a_list_of_one():
    """In `context.toml`, a name alone means the same as a list with one name."""
    g = graph([claim("a", "approximates", "b", status="falsified")], rests_on={"A": "a"})
    assert g.rests_on["A"] == ("a",)
    assert len(g.caveats_on("A")) == 1


def test_an_artefact_declared_to_rest_on_nothing_is_refused():
    """With an empty list the file would look free of doubt, although nobody has said what it rests on."""
    with pytest.raises(BeliefError, match="rests_on\\['A'\\] is empty"):
        graph([claim("a", "approximates", "b")], rests_on={"A": []})


def test_the_same_node_named_twice_in_one_entry_is_refused():
    """The warnings would still arrive once each. But a node that is named twice is a slip, and the second name was
    probably meant to be another one."""
    with pytest.raises(BeliefError, match="names the same node twice"):
        graph([claim("a", "approximates", "b")], rests_on={"A": ["a", "a"]})


# ---------------------------------------------------------------------------
# `defined_in`: one project owns a claim, several read it
# ---------------------------------------------------------------------------


def _project(d, name, claims, nodes=("a", "b")):
    """Write a small project that has nothing but a belief table."""
    root = d / name
    root.mkdir(parents=True)
    lines = ["[project]", f'name = "{name}"', "", "[belief]", ""]
    for n in nodes:
        lines += ["[[belief.nodes]]", f'id = "{n}"', 'kind = "method"', ""]
    for c in claims:
        lines.append("[[belief.claims]]")
        lines += [f"{k} = {v!r}".replace("'", '"') for k, v in c.items()]
        lines.append("")
    (root / "context.toml").write_text("\n".join(lines))
    return root


def test_an_owner_in_another_tree_is_found_with_owner_root(tmp_path):
    """`defined_in` looks for the owner beside the project that reads it. When the two are kept in different folders,
    `owner_roots` says where else to look."""
    _project(
        tmp_path / "programme_one",
        "owner",
        [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}],
    )
    reader = _project(
        tmp_path / "programme_two",
        "reader",
        [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}],
    )

    # Without the extra folder the owner is not found, so it is the argument that helps.
    with pytest.raises(BeliefError, match="does not exist"):
        BeliefGraph.from_project(reader)

    g = BeliefGraph.from_project(reader, owner_roots=(tmp_path / "programme_one",))
    (c,) = g.claims
    assert c.status == "assumed" and c.defined_in == "owner"


def test_an_owner_found_in_two_roots_is_refused(tmp_path):
    """When two folders both hold an `owner`, the order of the arguments would decide which one counts. Somebody who
    reads the project could not know that, so it is refused."""
    for programme in ("programme_one", "programme_two"):
        _project(
            tmp_path / programme,
            "owner",
            [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}],
        )
    reader = _project(
        tmp_path / "programme_three",
        "reader",
        [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}],
    )
    with pytest.raises(BeliefError, match="different directories"):
        BeliefGraph.from_project(reader, owner_roots=(tmp_path / "programme_one", tmp_path / "programme_two"))


def test_one_owner_reached_twice_is_not_two_owners(tmp_path):
    """A symbolic link to the same folder is the same owner, so this is not the case that the test above refuses."""
    _project(
        tmp_path / "real", "owner", [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}]
    )
    (tmp_path / "flat").mkdir()
    try:
        (tmp_path / "flat" / "owner").symlink_to(tmp_path / "real" / "owner")
    except (OSError, NotImplementedError):
        pytest.skip("no symlink support")
    reader = _project(
        tmp_path / "elsewhere",
        "reader",
        [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}],
    )
    g = BeliefGraph.from_project(reader, owner_roots=(tmp_path / "real", tmp_path / "flat"))
    assert g.claims[0].status == "assumed"


def test_an_owner_found_nowhere_still_raises(tmp_path):
    """Nobody has decided the status of this claim. Leaving it out would look as if nothing were in doubt."""
    reader = _project(
        tmp_path / "programme",
        "reader",
        [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}],
    )
    with pytest.raises(BeliefError, match="does not exist"):
        BeliefGraph.from_project(reader, owner_roots=(tmp_path / "empty",))


def test_a_claim_is_read_from_the_project_that_owns_it(tmp_path):
    """Several projects can rest on the same statement, for example that an assay value stands in for the binding free
    energy. One project owns it, and the others read its status from there."""
    _project(tmp_path, "owner", [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}])
    reader = _project(
        tmp_path,
        "reader",
        [
            {
                "subject": "a",
                "predicate": "approximates",
                "object": "b",
                "defined_in": "owner",
                "note": "every number in this project rests on it",
            }
        ],
    )
    g = BeliefGraph.from_project(reader)
    (c,) = g.claims
    assert c.status == "assumed" and c.defined_in == "owner"
    assert c.note == "every number in this project rests on it"


def test_settling_it_in_the_owner_settles_it_everywhere(tmp_path):
    """This is what `defined_in` is for: when the owner settles the claim it is settled in the other project too,
    without an edit there."""
    owner = _project(
        tmp_path, "owner", [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}]
    )
    reader = _project(
        tmp_path, "reader", [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}]
    )
    assert BeliefGraph.from_project(reader).claims[0].status == "assumed"
    assert BeliefGraph.from_project(reader).claims[0].carries_caveat is not False

    ctx = owner / "context.toml"
    ctx.write_text(
        ctx.read_text().replace('status = "assumed"', 'status = "falsified"\nevidence = "measured, and it does not"')
    )
    after = BeliefGraph.from_project(reader).claims[0]
    assert after.status == "falsified"
    assert after.evidence == "measured, and it does not"


def test_a_second_answer_beside_defined_in_is_refused(tmp_path):
    """A status written beside `defined_in` would be a second answer, and the one that somebody who opens the file sees
    first."""
    _project(tmp_path, "owner", [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}])
    for extra in ({"status": "measured", "evidence": "x"}, {"evidence": "x"}, {"tested_by": "x ~ y"}):
        d = tmp_path / f"r_{'_'.join(extra)}"
        reader = _project(
            d, "reader", [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"} | extra]
        )
        (d / "owner").symlink_to(tmp_path / "owner")
        with pytest.raises(BeliefError, match="declares both `defined_in`"):
            BeliefGraph.from_project(reader)


def test_importing_a_claim_the_owner_does_not_make_is_refused(tmp_path):
    """The claim would get a status that nobody has given it."""
    _project(
        tmp_path, "owner", [{"subject": "a", "predicate": "supersedes", "object": "b", "status": "by_construction"}]
    )
    reader = _project(
        tmp_path, "reader", [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}]
    )
    with pytest.raises(BeliefError, match="asserts no claim"):
        BeliefGraph.from_project(reader)


def test_two_answers_of_the_owner_with_one_status_are_both_shown(tmp_path):
    """The status is the same and the evidence is not, so the message must not speak of two statuses."""
    triple = {"subject": "a", "predicate": "approximates", "object": "b"}
    _project(tmp_path, "owner", [triple | {"status": "assumed", "evidence": e} for e in ("paper one", "paper two")])
    reader = _project(tmp_path, "reader", [triple | {"defined_in": "owner"}])
    with pytest.raises(BeliefError, match=r"2 different answers: assumed \('paper one'\); assumed \('paper two'\)"):
        BeliefGraph.from_project(reader)


def test_an_owner_that_itself_imports_is_refused(tmp_path):
    """One step only. That also refuses two projects that point at each other, so nothing has to search for circles."""
    _project(tmp_path, "far", [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}])
    _project(tmp_path, "middle", [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "far"}])
    reader = _project(
        tmp_path, "reader", [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "middle"}]
    )
    with pytest.raises(BeliefError, match="itself uses `defined_in`"):
        BeliefGraph.from_project(reader)


def test_the_imported_claims_nodes_must_still_be_declared_locally(tmp_path):
    """Only the status travels from one project to the other. The nodes have to be declared in the project that reads
    it."""
    _project(tmp_path, "owner", [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}])
    reader = _project(
        tmp_path,
        "reader",
        [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}],
        nodes=("a",),
    )
    with pytest.raises(BeliefError, match="not a declared node"):
        BeliefGraph.from_project(reader)


def test_defined_in_needs_a_directory_to_resolve_against():
    with pytest.raises(BeliefError, match="no directory to resolve it"):
        BeliefGraph.from_dict(
            {
                "nodes": [{"id": "a", "kind": "method"}, {"id": "b", "kind": "method"}],
                "claims": [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "somewhere"}],
            }
        )


def test_naming_a_project_that_is_not_there_is_refused(tmp_path):
    reader = _project(
        tmp_path, "reader", [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "ghost"}]
    )
    with pytest.raises(BeliefError, match="does not exist"):
        BeliefGraph.from_project(reader)


def test_the_work_queue_says_which_entries_nobody_can_work_on():
    """`open_questions` is a list of work. An entry that nobody can work on has the same status as the others, so its
    note has to come with it."""
    g = graph(
        [
            claim("a", "approximates", "b", status="untested", note="BLOCKED: b cannot be built on this corpus"),
            claim("a", "approximates", "c", status="untested"),
        ],
        nodes=("a", "b", "c"),
    )
    q = {d["claim"]: d["note"] for d in g.open_questions()}
    assert q["a --approximates--> b"].startswith("BLOCKED")
    assert q["a --approximates--> c"] == ""


def test_defined_in_resolves_siblings_from_a_relative_root(tmp_path, monkeypatch):
    """The workflow runs `claimcheck.belief .` inside the project, and in Python the parent of `.` is `.` again.
    Without resolving the path first, the owner would be looked for inside the project and not beside it."""
    _project(tmp_path, "owner", [{"subject": "a", "predicate": "approximates", "object": "b", "status": "assumed"}])
    _project(tmp_path, "reader", [{"subject": "a", "predicate": "approximates", "object": "b", "defined_in": "owner"}])
    monkeypatch.chdir(tmp_path / "reader")
    g = BeliefGraph.from_project(".")
    assert g.claims[0].status == "assumed"


# ---------------------------------------------------------------------------
# Naming one of two relationships over the same columns
# ---------------------------------------------------------------------------


def _rel(x, y, status="measured", rid=""):
    """One verdict, as it stands in `claims.json`."""
    r = {"x": x, "y": y, "status": status, "why": "the fixture said so"}
    if rid:
        r["id"] = rid
    return r


def test_a_claim_can_name_a_relationship_by_id():
    """The same two columns can be checked twice, once with single rows as the independent units and once with whole
    groups. The columns cannot say which of the two is meant, so an `id` does."""
    rec = BeliefGraph._index(
        {
            "relationships": [
                _rel("a.p", "a.q", "measured", rid="by_row"),
                _rel("a.p", "a.q", "falsified", rid="by_cluster"),
            ]
        }
    )
    g = BeliefGraph.from_dict(
        {
            "nodes": [{"id": "a", "kind": "method"}, {"id": "b", "kind": "method"}],
            "claims": [{"subject": "a", "predicate": "approximates", "object": "b", "tested_by": "by_cluster"}],
        },
        recomputed=rec,
    )
    assert g.claims[0].status == "falsified"


def test_naming_an_ambiguous_pair_says_what_to_do_about_it():
    """The message has to say how to tell the two relationships apart."""
    rec = BeliefGraph._index({"relationships": [_rel("a.p", "a.q", "measured"), _rel("a.p", "a.q", "falsified")]})
    with pytest.raises(BeliefError, match="two resampling units"):
        BeliefGraph.from_dict(
            {
                "nodes": [{"id": "a", "kind": "method"}, {"id": "b", "kind": "method"}],
                "claims": [{"subject": "a", "predicate": "approximates", "object": "b", "tested_by": "a.p ~ a.q"}],
            },
            recomputed=rec,
        )


def test_a_unique_pair_still_works_without_an_id():
    """An `id` is needed only where the two columns are not enough."""
    rec = BeliefGraph._index({"relationships": [_rel("a.p", "a.q", "falsified")]})
    g = BeliefGraph.from_dict(
        {
            "nodes": [{"id": "a", "kind": "method"}, {"id": "b", "kind": "method"}],
            "claims": [{"subject": "a", "predicate": "approximates", "object": "b", "tested_by": "a.p ~ a.q"}],
        },
        recomputed=rec,
    )
    assert g.claims[0].status == "falsified"


def test_two_relationships_sharing_an_id_are_refused():
    with pytest.raises(BeliefError, match="share the id"):
        BeliefGraph._index({"relationships": [_rel("a.p", "a.q", rid="same"), _rel("a.r", "a.s", rid="same")]})
