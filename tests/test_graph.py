"""The graph of a project has to answer the questions that a reader would ask of it.

Where does a file come from, what is a claim about, and what speaks against it? The graph is in RDF, that is as facts
of the form subject, verb, object, and the data rows themselves are not in it.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

pytest.importorskip("rdflib")
from rdflib import Graph, Literal

from claimcheck.graph import build
from claimcheck.namespace import BASE
from claimcheck.namespace import NS as TL

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"
EVI = "https://w3id.org/EVI#"


@pytest.fixture(scope="module")
def g() -> Graph:
    """The graph of the example, which Snakemake runs from the start in a copy. Results that are in the folder already
    could hide a mistake."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    import os
    import tempfile

    tmp = Path(tempfile.mkdtemp()) / "example"
    shutil.copytree(EXAMPLE, tmp)
    shutil.rmtree(tmp / "results", ignore_errors=True)
    shutil.rmtree(tmp / ".snakemake", ignore_errors=True)
    r = subprocess.run(
        [*sm, "-c1"], capture_output=True, text=True, cwd=str(tmp), env={**os.environ, "PYTHONPATH": str(REPO)}
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return build(tmp)


def _ask(g: Graph, q: str) -> list:
    return list(g.query(q))


# ---------------------------------------------------------------------------
# The graph as a text file, in the format Turtle
# ---------------------------------------------------------------------------


def test_it_serialises_and_reparses_to_the_same_graph(g):
    """Nothing may be lost when the graph is written and read again."""
    again = Graph().parse(data=g.serialize(format="turtle"), format="turtle")
    assert len(again) == len(g)
    assert set(again) == set(g)


def test_every_prefix_a_reader_needs_is_bound(g):
    """With a prefix such as `sc:` a line stays short. Without one every name is a full web address, and the file and
    its `git diff` are hard to read."""
    bound = {p for p, _ in g.namespaces()}
    assert {"sc", "cr", "evi", "tl"} <= bound, bound


# ---------------------------------------------------------------------------
# What a reader may ask
# ---------------------------------------------------------------------------


def test_it_says_which_files_a_person_put_there(g):
    """Somebody who cannot tell a computed file from one that was copied in by hand would trust both alike."""
    rows = _ask(
        g,
        f"""
        PREFIX tl: <{TL}> PREFIX sc: <https://schema.org/>
        SELECT ?name ?origin ?sha WHERE {{
          ?f sc:name ?name ; tl:origin ?origin ; sc:sha256 ?sha }}""",
    )
    origins = {str(r[0]): str(r[1]) for r in rows}
    assert set(origins.values()) == {"computed", "manual"}, origins
    assert all(str(r[2]) for r in rows), "every file carries a digest"


def test_a_manual_file_carries_where_it_came_from(g):
    rows = _ask(
        g,
        f"""
        PREFIX tl: <{TL}>
        SELECT ?src ?when WHERE {{
          ?f tl:origin "manual" ; tl:manualSource ?src ; tl:retrieved ?when }}""",
    )
    assert rows, "a manual file with no stated source is the thing this refuses"
    assert str(rows[0][0]).strip() and str(rows[0][1]).strip()


def test_a_claim_reaches_a_column_in_a_file_at_a_digest(g):
    """One query leads from the source of a claim to its column, to the file with that column, and to the digest of the
    file."""
    rows = _ask(
        g,
        f"""
        PREFIX tl: <{TL}> PREFIX sc: <https://schema.org/>
        SELECT ?locator ?col ?unit ?ds ?sha WHERE {{
          ?ev  sc:identifier ?locator .
          ?rel tl:restsOn ?ev ; tl:x ?x .
          ?x   sc:name ?col ; tl:unit ?unit ; tl:inDataset ?ds ; tl:inFile ?f .
          ?f   sc:sha256 ?sha }}""",
    )
    assert rows, "no path from evidence to a column to a digest"
    for r in rows:
        assert all(str(v).strip() for v in r)


def test_a_cross_dataset_claim_carries_its_join(g):
    """When two tables are joined, some rows may find no partner, and a result for the others may hold for neither
    table. So the graph says how many rows matched."""
    rows = _ask(
        g,
        f"""
        PREFIX tl: <{TL}>
        SELECT ?key ?cov ?n WHERE {{
          ?rel tl:joinKey ?key ; tl:joinCoverage ?cov ; tl:joinMatched ?n }}""",
    )
    assert rows, "the example's cross-dataset claim lost its join report"
    key, cov, n = rows[0]
    assert str(key) == "complex_name"
    assert float(cov) == 1.0 and int(n) == 200


def test_a_refuted_claim_is_challenged_with_evi_s_own_verb(g):
    """The verb is from EVI, a published vocabulary for evidence, and not one of our own. So any program that knows EVI
    can work out what else is in doubt."""
    rows = _ask(
        g,
        f"""
        PREFIX evi: <{EVI}> PREFIX tl: <{TL}>
        SELECT ?rel WHERE {{ ?v evi:directlyChallenges ?rel .
                             ?rel tl:verdict "refuted" }}""",
    )
    assert rows, "a refuted claim with nothing challenging it"


# ---------------------------------------------------------------------------
# The data rows are not in the graph
# ---------------------------------------------------------------------------


def test_the_rows_are_not_in_the_graph(g):
    """The two files have 400 rows together, so a graph of fewer than 200 facts cannot hold them. It describes each
    column once, and whoever wants the measurements can read the files."""
    assert len(g) < 200, f"{len(g)} triples — the rows have leaked in"
    fields = _ask(g, "PREFIX cr: <http://mlcommons.org/croissant/> SELECT ?f WHERE { ?f a cr:Field }")
    assert len(fields) == 3, "three declared variables, three field nodes"


def test_no_literal_in_the_graph_is_a_data_value(g):
    """The test above only counts. This one looks for 50 of the measurements themselves."""
    import tomllib

    from claimcheck.datasets import load as load_dataset

    ctx = tomllib.loads((EXAMPLE / "context.toml").read_text())
    ds = load_dataset(EXAMPLE, ctx["datasets"][0])
    sample = {r["e_int_kcal"] for r in ds["rows"][:50]}
    literals = {str(o) for o in g.objects() if isinstance(o, Literal)}
    leaked = sample & literals
    assert not leaked, f"data values present as literals: {sorted(leaked)[:3]}"


def test_every_subject_is_a_project_iri(g):
    """The name of every subject begins with our own address. RDF also allows nodes without a name, but these would be
    different in every run, and two runs could not be compared."""
    strays = {str(s) for s in g.subjects() if not str(s).startswith(BASE)}
    assert not strays, strays
