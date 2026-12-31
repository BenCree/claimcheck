"""The claims of a project, and the columns and files they are about, as one RDF file.

    python -m claimcheck.graph <project-dir> [<out.ttl>] [--owner-root <dir>]

RDF is a way to write facts so that other people's programs can read them. One fact is a triple: a subject, a
predicate and an object, such as "this file, has the sha256, 3f2a...". Subjects are named with web addresses, called
IRIs. Two files that use the same IRI speak of the same thing, so they can be loaded together and asked as one.

The rows of a table stay in the CSV. As triples they would be huge, and they would answer nothing that the CSV does
not. The graph has one node for each column instead, and the claims hang on the columns:

    evidence --> relationship --> column --> file --> sha256

A relationship is one claim of the project, with its verdict. So you can start at a figure in a paper and walk down to
the bytes that decide whether it holds. The column is the link in the middle: Croissant (`claimcheck.croissant`)
describes each column and the file it is in, and the claims are added to that.

What belongs to one project has the project in its name: `exp/<project>/relationship/<claim id>`. Without it, two
projects would share a node such as `relationship/1`. In one store it would carry the verdicts of both, and nothing
would complain. `node/<id>` and `artefact/<name>` are shared on purpose: two projects that name `docked_pose` mean the
same thing, and that is where their graphs connect. `claimcheck.corpus` loads many graphs together and looks for nodes
that got mixed up. Every node has a name. RDF allows nodes without one, but they get a new label in every run, and then
two graphs of one project could not be compared.

A project with a `[belief]` table (see `claimcheck.belief`) also gets the map of what rests on what. It is written with
two verbs of EVI, a published vocabulary for evidence:

    verdict --directlyChallenges--> relationship --supports--> claim --supports--> node --supports--> artefact

Here a claim is one sentence of the `[belief]` table, and an artefact is a result that its `rests_on` names. A
reasoner, which is a program that draws conclusions from RDF, follows this line with the two rules in `claimcheck.evi`,
and finds what a refutation puts in doubt. It finds less than `BeliefGraph.caveats_on`, for three reasons. Nobody has
challenged an assumption that was never tested, so there is nothing to follow. A shared approximation is not written as
`supports`, because the reasoner would follow it from partner to partner, and a doubt does not travel that far. And if
another project decides a claim (`defined_in`), the relationship that settled it is in the graph of that project. All
these claims are in the file with their status.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

from claimcheck._io import atomic_write_text, command, low_and_high, read_context, read_json
from claimcheck.belief import BeliefGraph, bearers
from claimcheck.emit import needs, project_name
from claimcheck.exceptions import ProjectError
from claimcheck.namespace import BASE, NS, escaped, of_project
from claimcheck.relate import read_verdicts

with needs("graph", __name__):
    from rdflib import Graph, Literal, Namespace, URIRef
    from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD

    from claimcheck.evi import EVI_ONTOLOGY

__all__ = ["build", "render"]

#: The vocabularies: schema.org for names and digests, Croissant for files and columns, EVI for evidence, and our own.
SC = Namespace("https://schema.org/")
CR = Namespace("http://mlcommons.org/croissant/")
EVI = Namespace("https://w3id.org/EVI#")
TL = Namespace(NS)


def _seg(s: object) -> str:
    """One part of an IRI. Spaces and slashes are encoded, or the file could not be read back."""
    return quote(str(s), safe="")


def _num(v: object) -> float | None:
    """The value as a number, or None if it is none.

    A text that is marked as a number is worse than no triple at all: a query for "claimed above 0.5" leaves it out
    without an error, although the file says that something was claimed.
    """
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return None
    try:
        f = float(v)  # str included: "0.5" is a number
    except (TypeError, ValueError):
        return None
    return f


def _claim_key(r: dict, used: set[str]) -> tuple[str, bool]:
    """The id of a claim for its IRI, and whether the project gave it one.

    A claim without an id is named after a digest of what it declares. Its position would not do: one new claim at the
    top, and every name after it would mean another claim.
    """
    cid = str(r.get("id") or "").strip()
    if cid:
        return cid, True
    # The baseline joins in only if there is one. Otherwise every claim without one would get another name than it has
    # in the graphs that exist already.
    key = json.dumps(
        [r.get("kind"), r.get("method"), r.get("x"), r.get("y"), r.get("claimed"), r.get("claimed_range")]
        + ([r["baseline"]] if r.get("baseline") else []),
        sort_keys=True,
        default=str,
    )
    stem = "unnamed-" + hashlib.sha256(key.encode()).hexdigest()[:12]
    # Two claims can be declared exactly alike. The second one gets a number, or both would be one node.
    cid, n = stem, 1
    while cid in used:
        n += 1
        cid = f"{stem}-{n}"
    return cid, False


def _add_files(g: Graph, croissant: dict, proj: URIRef, E: str) -> dict[str, URIRef]:
    """Add each file with its digest. The result has the nodes under the names of the files.

    `E` is how every IRI of this project starts, see `of_project`.
    """
    files = {}
    for dist in croissant["distribution"]:
        f = URIRef(f"{E}file/{_seg(dist['name'])}")
        files[dist["name"]] = f
        g.add((f, RDF.type, CR.FileObject))
        g.add((f, SC.name, Literal(dist["name"])))
        g.add((f, SC.sha256, Literal(dist["sha256"])))
        # Did a rule make it, or did a person put it there? That says something about what its numbers are worth.
        origin = dist.get(f"{TL}origin")
        if origin:
            g.add((f, TL.origin, Literal(origin)))
        if dist.get(f"{TL}manualSource"):
            g.add((f, TL.manualSource, Literal(dist[f"{TL}manualSource"])))
            g.add((f, TL.retrieved, Literal(dist[f"{TL}retrieved"])))
        g.add((proj, SC.distribution, f))
    return files


def _add_columns(g: Graph, croissant: dict, files: dict[str, URIRef], E: str) -> dict[str, URIRef]:
    """Add each column with its unit and its file. The result has the nodes under `dataset.column`."""
    fields = {}
    for rs in croissant["recordSet"]:
        did = rs.get(f"{TL}dataset", "")
        for fld in rs["field"]:
            col = fld["name"]
            u = URIRef(f"{E}records/{_seg(did)}.{_seg(col)}")
            fields[f"{did}.{col}"] = u
            g.add((u, RDF.type, CR.Field))
            g.add((u, SC.name, Literal(col)))
            g.add((u, TL.inDataset, Literal(did)))
            g.add((u, RDFS.comment, Literal(fld.get("description", ""))))
            unit = fld.get(f"{TL}unit")
            if unit is not None:
                g.add((u, TL.unit, Literal(unit)))
                g.add((u, TL.unitSystem, Literal("UDUNITS-2")))
            src = fld.get("source", {}).get("fileObject", {}).get("@id")
            if src in files:
                g.add((u, TL.inFile, files[src]))
    return fields


def _add_result(g: Graph, rel: URIRef, r: dict) -> None:
    """Add what a relationship claims, what came out, and the verdict with its reason."""
    g.add((rel, TL.method, Literal(r["method"])))
    # The numbers. An open end of a range is infinite, and xsd:double has a word for that. Without the interval nobody
    # could ask the graph which claims could not tell their effect from zero.
    lo, hi = low_and_high(r.get("claimed_range"))
    for term, value in (
        (TL.claimed, r.get("claimed")),
        (TL.claimedLow, lo),
        (TL.claimedHigh, hi),
        (TL.estimate, r.get("estimate")),
        (TL.ciLow, r.get("ci_lo")),
        (TL.ciHigh, r.get("ci_hi")),
    ):
        number = _num(value)
        if number is not None:
            g.add((rel, term, Literal(number, datatype=XSD.double)))
    if r.get("resampling_unit"):
        g.add((rel, TL.resamplingUnit, Literal(r["resampling_unit"])))
    g.add((rel, TL.verdict, Literal(r["verdict"])))
    g.add((rel, TL.status, Literal(r["status"])))
    g.add((rel, RDFS.comment, Literal(r["why"])))
    # If the columns come from two tables, how the tables were joined and how many rows found a partner. Without that,
    # a reader cannot tell which part of the data the number describes.
    j = r.get("join")
    if j and not j.get("refused"):
        g.add((rel, TL.joinKey, Literal(j["key"])))
        g.add((rel, TL.joinCoverage, Literal(j["coverage"], datatype=XSD.double)))
        g.add((rel, TL.joinMatched, Literal(j["n_matched"], datatype=XSD.integer)))


def build(root: Path | str, owner_roots: tuple[Path, ...] = ()) -> Graph:
    """The graph of one project.

    Parameters
    ----------
    root
        The folder with `context.toml`, `results/claims.json` and `results/croissant.json`.
    owner_roots
        More folders in which to look for the projects that `defined_in` names, see `BeliefGraph.from_project`.

    Raises
    ------
    FileNotFoundError
        There are no verdicts yet.
    ProjectError
        There is no `results/croissant.json`, or something in the declaration has no meaning.
    """
    root = Path(root)
    ctx = read_context(root)
    claims = read_verdicts(root)
    described = root / "results" / "croissant.json"
    if not described.is_file():
        raise ProjectError(f"there is no {described}. Make it first: python -m claimcheck.croissant {root}")
    croissant = read_json(described)

    g = Graph()
    for pfx, n in (("sc", SC), ("cr", CR), ("evi", EVI), ("tl", TL)):
        g.bind(pfx, n)
    g.bind("owl", OWL)
    g.bind("skos", SKOS)

    # The project itself. Everything that belongs to it alone is named under E.
    name = project_name(ctx)
    E = of_project(name)

    proj = URIRef(f"{BASE}project/{_seg(name)}")
    g.add((proj, RDF.type, SC.Dataset))
    g.add((proj, SC.name, Literal(name)))

    # Its files, and the columns in them. The rows stay in the CSV.
    files = _add_files(g, croissant, proj, E)
    fields = _add_columns(g, croissant, files, E)

    # Each relationship, with its verdict. `by_name` keeps them under their id and under "x ~ y", the two ways in which
    # `tested_by` in the `[belief]` table can name one.
    by_name: dict[str, URIRef] = {}
    used: set[str] = set()
    for r in claims["relationships"]:
        cid, declared = _claim_key(r, used)
        used.add(cid)
        rel = URIRef(f"{E}relationship/{_seg(cid)}")
        by_name[cid] = by_name[f"{r['x']} ~ {r['y']}"] = rel
        g.add((rel, RDF.type, TL.Relationship))
        # The id is in the IRI already. As a value of its own, a query can ask for it by the name that people use.
        g.add((rel, TL.claimId, Literal(cid)))
        g.add((rel, TL.claimIdDeclared, Literal(declared, datatype=XSD.boolean)))
        g.add((rel, TL.inProject, proj))
        # The columns. Without the baseline, two claims that compare one score with two columns would look the same.
        for role, ref in (("x", r["x"]), ("y", r["y"]), ("baseline", r.get("baseline"))):
            if ref and ref in fields:
                g.add((rel, TL[role], fields[ref]))
        _add_result(g, rel, r)

        # Where the claim comes from, such as a figure in a paper.
        ev = r.get("evidence", {})
        if ev.get("locator"):
            e = URIRef(f"{E}evidence/{_seg(cid)}")
            g.add((e, RDF.type, EVI.Evidence))
            g.add((e, SC.identifier, Literal(ev["locator"])))
            g.add((e, RDFS.label, Literal(ev.get("source", ""))))
            g.add((e, TL.extractedBy, Literal(ev.get("extracted_by", "unknown"))))
            g.add((rel, TL.restsOn, e))
            g.add((e, EVI.directlySupports, rel))

        # A refuted claim gets a node that challenges it. That is where a reasoner starts.
        if r["verdict"] == "refuted":
            verdict_node = URIRef(f"{E}verdict/{_seg(cid)}")
            g.add((verdict_node, RDF.type, EVI.Method))
            g.add((verdict_node, RDFS.label, Literal(f"recomputed {r['method']} from the data")))
            g.add((verdict_node, EVI.directlyChallenges, rel))

    if ctx.get("belief"):
        _belief(g, root, by_name, E, owner_roots)
    return g


def _belief(g: Graph, root: Path, by_name: dict[str, URIRef], E: str, owner_roots: tuple[Path, ...] = ()) -> None:
    """Add the map of what rests on what: the nodes, the claims about them, and the results.

    If the `[belief]` table does not load, the error goes up. A graph without this part would describe the project and
    leave its doubts out.
    """
    bg = BeliefGraph.from_project(root, owner_roots=owner_roots)

    # A reasoner that follows this import finds the two rules in EVI itself. `claimcheck.evi` is for the others.
    doc = URIRef(f"{BASE}graph")
    g.add((doc, RDF.type, OWL.Ontology))
    g.add((doc, OWL.imports, EVI_ONTOLOGY))

    # The nodes. Their names have no project in them, because two projects that use the same name mean the same thing.
    nodes = {}
    for n in bg.nodes.values():
        u = URIRef(f"{BASE}node/{escaped(n.id)}")
        nodes[n.id] = u
        g.add((u, RDF.type, TL.Node))
        g.add((u, TL.nodeKind, Literal(n.kind)))
        g.add((u, RDFS.label, Literal(n.label or n.id)))

    # The claims of the table. They are numbered, so they do need the project in their name.
    for i, c in enumerate(bg.claims, 1):
        u = URIRef(f"{E}claim/{i}")
        g.add((u, RDF.type, EVI.Claim))
        g.add((u, TL.subject, nodes[c.subject]))
        g.add((u, TL.predicate, Literal(c.predicate)))
        g.add((u, TL.object, nodes[c.object]))
        g.add((u, TL.status, Literal(c.status)))
        if c.evidence:
            g.add((u, RDFS.comment, Literal(c.evidence)))
        # Not a second `rdfs:comment`: two of them have no order, and a reader could take the note for the evidence.
        if c.note:
            g.add((u, SKOS.note, Literal(c.note)))
        # A claim supports the end whose numbers need its warning, or both, see `bearers`. The relationship that
        # settled it supports the claim. So a refutation reaches the claim, the node and the result, one step after
        # the other. If another project decides the claim, `tested_by` names a relationship of that project and none of
        # ours.
        for b in bearers(c):
            g.add((u, EVI.supports, nodes[b]))
        if c.tested_by and not c.defined_in:
            g.add((by_name[c.tested_by], EVI.supports, u))

    # What rests directly on what. The reasoner does the rest of the way.
    for a, b in bg.supports_edges():
        g.add((nodes[a], EVI.supports, nodes[b]))

    # The results. Each gets a link from every node that it rests on, because it inherits the doubts of all of them.
    # A result is often a path, and `escaped` leaves its slashes as they are.
    for name, nids in sorted(bg.rests_on.items()):
        art = URIRef(f"{BASE}artefact/{escaped(name)}")
        g.add((art, RDF.type, TL.Artefact))
        g.add((art, SC.name, Literal(name)))
        for nid in nids:
            g.add((nodes[nid], EVI.supports, art))


def render(root: Path | str) -> str:
    """The text of `results/graph.ttl` for the project in the folder `root`."""
    return build(root).serialize(format="turtle")


@command
def main(argv: list[str] | None = None) -> int:
    """Write `results/graph.ttl`, and print how many triples and which kinds of nodes it has."""
    ap = argparse.ArgumentParser(prog="python -m claimcheck.graph", description=main.__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="the folder of the project (default: here)")
    ap.add_argument("out", type=Path, nargs="?", help="the file to write (default: results/graph.ttl in the project)")
    ap.add_argument(
        "--owner-root",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="a folder with more projects, for claims with `defined_in` (can be repeated)",
    )
    a = ap.parse_intermixed_args(argv)
    out = a.out or a.root / "results/graph.ttl"
    g = build(a.root, owner_roots=tuple(a.owner_root))
    atomic_write_text(out, g.serialize(format="turtle"))
    kinds = {str(o).split("#")[-1].split("/")[-1] for o in g.objects(None, RDF.type)}
    print(f"  {out}  —  {len(g)} triples, {len(kinds)} node kind(s): {', '.join(sorted(kinds))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
