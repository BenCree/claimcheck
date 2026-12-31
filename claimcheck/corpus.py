"""Join the graphs of many projects into one, and check that nothing was mixed up on the way.

`claimcheck.graph` writes one `results/graph.ttl` for each project. Some questions need many of them at once, such as
"which claims were refuted, in any project?". So this command reads all the graphs into one and asks such questions.

In RDF every thing has an IRI, a name that looks like a web address, and things with the same IRI are one thing. If two
projects use one IRI for different things, the joined graph has a single thing with the numbers of both, and no error
is raised. So the report has two lists to look at:

    shared_iris   IRIs that more than one project uses, and which projects those are. For beliefs and artefacts this
                  is meant to be so, because it links the projects.
    conflated     things with two values where there can only be one, such as two verdicts

It needs the extra `graph`. Each line of `sources.tsv` has the name of a project, a tab, and its folder.
`control_sources.tsv` lists a second set of graphs to compare with, such as older ones. Write `none` in its place if
there is no such set. The last table can be left out.

    python -m claimcheck.corpus sources.tsv control_sources.tsv corpus.ttl report.json
                                iri_ownership.csv iri_kinds.csv programmes.csv experiments.csv

A project can make claims about these tables, and `claimcheck.relate` checks them like any others.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from claimcheck._io import command
from claimcheck.emit import needs
from claimcheck.exceptions import ProjectError
from claimcheck.namespace import BASE, NS

with needs("graph", __name__):
    from rdflib import Graph, URIRef
    from rdflib.namespace import RDF

#: The beginning of the names from schema.org, and of claimcheck's own.
SC = "https://schema.org/"
TL = NS

#: What a thing can have only one of. With two different values, two things became one. The list is not complete: it
#: has the properties that would change what a reader concludes.
SINGLE_VALUED = (
    f"{TL}verdict",
    f"{TL}estimate",
    f"{TL}claimed",
    f"{TL}claimId",
    f"{TL}method",
    f"{TL}resamplingUnit",
    f"{SC}sha256",
    f"{TL}origin",
    f"{TL}inDataset",
    f"{TL}unit",
    # These two are for the things that projects share on purpose. That is only right if they agree on what the thing
    # is, and `shared_iris` cannot tell.
    f"{TL}nodeKind",
    "http://www.w3.org/2000/01/rdf-schema#label",
)

#: The kinds of things that belong to one project, and have its name in the IRI: `exp/<project>/<kind>/...`. No two
#: projects should share one of these, so these are the kinds that `kind_table` judges. A `project/<name>` is listed
#: there too, but not judged.
SCOPED_KINDS = ("relationship", "evidence", "verdict", "file", "records", "claim")

#: IRIs that projects share on purpose. A belief or an artefact of the same name is the same thing in all of them, and
#: that links their graphs.
SHARED_BY_DESIGN = (f"{BASE}node/", f"{BASE}artefact/", f"{BASE}graph")


def _kind(iri: str) -> str:
    """What kind of thing an IRI names: `exp/<project>/relationship/<id>` is a relationship, `node/<id>` is a node."""
    rest = iri[len(BASE) :] if iri.startswith(BASE) else iri
    parts = rest.split("/")
    if parts[0] == "exp" and len(parts) >= 3:
        return parts[2]
    return parts[0] or "graph"


def read_sources(path: Path | str) -> list[tuple[str, Path]]:
    """The projects on the list, as (name, folder). Lines that start with `#` are skipped.

    The list is an input, and nothing is searched for here, so whoever writes it decides what belongs to the corpus.
    Two folders with the same name count as one project.
    """
    out: list[tuple[str, Path]] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, d = line.partition("\t")
        out.append((name.strip(), Path(d.strip())))
    return out


def _n_claims(d: Path) -> int:
    """How many claims `relate` checked in this project, or -1 if `results/claims.json` cannot be read."""
    try:
        return len(json.loads((d / "results/claims.json").read_text())["relationships"])
    except Exception:
        return -1


def merge(sources: list[tuple[str, Path]]) -> tuple[Graph, dict]:
    """Read the graph of every project into one, and report on what came out.

    A project whose graph is missing or damaged is listed under `quarantined`, and the others go on without it.
    """
    merged = Graph()
    minted: dict[str, set[str]] = defaultdict(set)
    per_project: dict[str, dict] = {}
    quarantine: list[dict] = []

    # Read the graphs one by one, and remember which projects say something about which IRI.
    for name, d in sources:
        ttl = Path(d) / "results/graph.ttl"
        if not ttl.exists():
            quarantine.append({"project": name, "dir": str(d), "reason": "no results/graph.ttl"})
            continue
        one = Graph()
        try:
            one.parse(str(ttl), format="turtle")
        except Exception as exc:
            quarantine.append({"project": name, "dir": str(d), "reason": f"will not parse: {exc}"})
            continue
        for s in set(one.subjects()):
            minted[str(s)].add(name)
        rels = set(one.subjects(RDF.type, URIRef(f"{TL}Relationship")))
        per_project[name] = {
            "dir": str(d),
            "triples": len(one),
            "relationships": len(rels),
            # So many claims should be in the joined graph. Two claims with one IRI become one, and no error says so.
            "claims_json_relationships": _n_claims(Path(d)),
            # `programme_table` asks which of these still belong to this project alone once the graphs are joined.
            "relationship_iris": sorted(str(r) for r in rels),
        }
        merged += one

    # Then look at the whole: what is shared, and what got mixed up.
    shared = {i: sorted(ps) for i, ps in minted.items() if len(ps) > 1}
    report = {
        "projects": len(per_project),
        "quarantined": quarantine,
        "triples": len(merged),
        "relationships": len(set(merged.subjects(RDF.type, URIRef(f"{TL}Relationship")))),
        "per_project": per_project,
        "shared_iris": [
            {"iri": i, "kind": _kind(i), "projects": ps, "shared_by_design": i.startswith(SHARED_BY_DESIGN)}
            for i, ps in sorted(shared.items())
        ],
        "conflated": conflated(merged),
        # For the tables, so that they agree with this report. `main` takes it out before it writes the report.
        "_minted": {i: sorted(ps) for i, ps in sorted(minted.items())},
    }
    return merged, report


def conflated(g: Graph) -> list[dict]:
    """The things with two different values for one of the properties in `SINGLE_VALUED`."""
    out = []
    for p in SINGLE_VALUED:
        pu = URIRef(p)
        for s in set(g.subjects(pu, None)):
            vals = sorted({str(o) for o in g.objects(s, pu)})
            if len(vals) > 1:
                out.append({"subject": str(s), "predicate": p, "values": vals})
    return sorted(out, key=lambda r: (r["predicate"], r["subject"]))


# ---- The questions that need many projects ----

#: The abbreviations that the questions use.
PFX = f"""\
PREFIX tl: <{TL}>
PREFIX sc: <{SC}>
PREFIX evi: <https://w3id.org/EVI#>
PREFIX cr: <http://mlcommons.org/croissant/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""


def questions() -> dict[str, tuple[str, str]]:
    """The questions under their names: what each one asks, and the query in SPARQL.

    The rows of the first four name the project and the claim, so that an answer can be looked up.
    """
    return {
        "Q1_refuted_claims_by_experiment": (
            "Every refuted claim in the corpus, with its experiment and its id.",
            PFX
            + """SELECT ?project ?claim ?method ?estimate WHERE {
              ?rel tl:verdict "refuted" ; tl:claimId ?claim ;
                   tl:method ?method ; tl:inProject ?p .
              OPTIONAL { ?rel tl:estimate ?estimate }
              ?p sc:name ?project } ORDER BY ?project ?claim""",
        ),
        "Q2_intervals_that_contain_zero": (
            "Claims whose 95% interval spans zero: UNRESOLVED, not absent.",
            PFX
            + """SELECT ?project ?claim ?lo ?hi WHERE {
              ?rel tl:claimId ?claim ; tl:ciLow ?lo ; tl:ciHigh ?hi ;
                   tl:inProject ?p .
              ?p sc:name ?project .
              FILTER (?lo <= 0.0 && ?hi >= 0.0) } ORDER BY ?project ?claim""",
        ),
        "Q3_claims_on_one_column_across_experiments": (
            "Which experiments make a claim about a column of the same name, "
            "so a result quoted from one can be checked against the others.",
            PFX
            + """SELECT ?col ?project ?claim ?verdict WHERE {
              ?rel tl:claimId ?claim ; tl:verdict ?verdict ; tl:inProject ?p ;
                   tl:x ?f .
              ?f sc:name ?col . ?p sc:name ?project }
              ORDER BY ?col ?project ?claim""",
        ),
        "Q4_what_a_refutation_puts_in_doubt": (
            "The beliefs that a refuted claim puts in doubt, in its own experiment and in others.",
            # The text of a belief is its rdfs:label. With a wrong property the answer would be empty, and look like
            # "no refutation puts a belief in doubt".
            PFX
            + """SELECT DISTINCT ?project ?claim ?node WHERE {
              ?v evi:directlyChallenges ?rel .
              ?rel tl:claimId ?claim ; tl:inProject ?p .
              ?p sc:name ?project .
              ?rel evi:supports+ ?n . ?n a tl:Node ; rdfs:label ?node }
              ORDER BY ?project ?claim ?node""",
        ),
        "Q5_one_file_content_claimed_by_two_experiments": (
            "Files with the same content (the same sha256) in more than one experiment.",
            # The HAVING keeps the files of more than one project. Without it, this lists every file there is.
            PFX
            + """SELECT ?sha (COUNT(DISTINCT ?project) AS ?n_experiments)
                            (GROUP_CONCAT(DISTINCT ?project ; separator="; ")
                             AS ?experiments)
              WHERE {
              ?f sc:sha256 ?sha .
              ?p sc:distribution ?f ; sc:name ?project }
              GROUP BY ?sha
              HAVING (COUNT(DISTINCT ?project) > 1)
              ORDER BY DESC(?n_experiments) ?sha""",
        ),
        "Q6_claims_with_no_claim_id_in_the_graph": (
            "Claims without a tl:claimId. The questions above need that id and leave such a claim out, "
            "so make the graph of its experiment again.",
            PFX
            + """SELECT ?rel WHERE {
              ?rel a tl:Relationship .
              FILTER NOT EXISTS { ?rel tl:claimId ?any } } ORDER BY ?rel""",
        ),
    }


def ask(g: Graph) -> dict:
    """Ask every question. If one fails, its error stands in its place, and the others go on."""
    out = {}
    for name, (what, q) in questions().items():
        try:
            rows = [[str(v) if v is not None else "" for v in row] for row in g.query(q) if not isinstance(row, bool)]
            out[name] = {"question": what, "n_rows": len(rows), "rows": rows}
        except Exception as exc:
            out[name] = {"question": what, "error": str(exc)}
    return out


# ---- The tables that claims can be made about ----


def table(report: dict) -> list[dict]:
    """One row for each IRI: its kind, and which projects use it.

    `one_experiment_only` is 1 if a single project uses it, or if it is shared on purpose. This table is for looking
    things up. A claim about it could hardly fail, as `kind_table` explains.
    """
    rows = []
    for iri, ps in sorted(report["_minted"].items()):
        owners = set(ps)
        design = iri.startswith(SHARED_BY_DESIGN)
        rows.append(
            {
                "iri": iri,
                "kind": _kind(iri),
                "n_experiments": len(owners),
                "experiments": ";".join(sorted(owners)),
                "shared_by_design": int(design),
                "one_experiment_only": int(design or len(owners) <= 1),
            }
        )
    return rows


def _kind_counts(report: dict) -> dict[str, dict]:
    """How many IRIs there are of each kind, and how many of them are used by two projects or more.

    Those that are shared on purpose are left out.
    """
    per: dict[str, dict] = defaultdict(lambda: {"n_iris": 0, "n_shared": 0})
    for iri, owners in report["_minted"].items():
        if iri.startswith(SHARED_BY_DESIGN):
            continue
        k = per[_kind(iri)]
        k["n_iris"] += 1
        k["n_shared"] += int(len(set(owners)) > 1)
    return per


def kind_table(report: dict, control: dict | None = None) -> list[dict]:
    """One row for each kind of thing, which is the table to make claims about.

    `scoped_cleanly` is 1 if no IRI of that kind is used by two projects. `control` is the report on a second set of
    graphs, and fills the columns that end in `_control`.

    Among thousands of IRIs, one that is shared by mistake hardly changes the share of good ones, so no claim about
    that share would notice it. Among six kinds it shows. The 95% interval (Clopper-Pearson, explained in
    `docs/binomial_count.md`) is [0.541, 1] if all six are clean and [0.359, 0.996] if five are, so a claimed range of
    0.5 to 1 gets `agrees` for the first and `unverifiable` for the second.
    """
    now = _kind_counts(report)
    then = _kind_counts(control) if control else {}
    rows = []
    for kind, v in sorted(now.items()):
        scoped = kind in SCOPED_KINDS
        c = then.get(kind)
        # Leave a cell blank if there is nothing to judge: a kind that is not in `SCOPED_KINDS`, or one that the
        # control does not have. A 0 or a 1 would be a verdict about something that nobody measured. The method
        # `binomial_count` of `claimcheck.relate` leaves blanks out, and says how many there were. It refuses a -1.
        rows.append(
            {
                "kind": kind,
                "is_scoped_kind": int(scoped),
                "n_iris": v["n_iris"],
                "n_shared": v["n_shared"],
                "scoped_cleanly": int(v["n_shared"] == 0) if scoped else "",
                "n_iris_control": c["n_iris"] if c else "",
                "n_shared_control": c["n_shared"] if c else "",
                "scoped_cleanly_control": (int(c["n_shared"] == 0) if (c and scoped) else ""),
            }
        )
    return rows


def programme_table(report: dict, root: str = "projects") -> list[dict]:
    """One row for each programme: did all claims of its projects survive the join?

    A programme is the first folder below `root` in the path of a project. If `root` is not in the path, it is the
    first folder of the path, or `unknown` if the path is absolute. Projects under `quarantined` are not counted.

    As with the kinds, few rows show a loss that many would hide: the same kind of interval is [0.692, 1] for 10
    programmes of 10, and [0.555, 0.997] for 9 of 10.
    """
    minted = report["_minted"]
    per: dict[str, dict] = defaultdict(
        lambda: {"n_experiments": 0, "n_claims_json": 0, "n_in_corpus": 0, "n_mismatched": 0}
    )
    for name, info in report["per_project"].items():
        d = info["dir"]
        # The slash in front lets a relative path begin with `root`.
        after = f"/{d}".split(f"/{root}/", 1)[-1] if f"/{root}/" in f"/{d}" else d
        programme = after.split("/")[0] or "unknown"
        p = per[programme]
        p["n_experiments"] += 1
        want = info["claims_json_relationships"]
        # Count the claims that no other project shares. The graph of the project alone would always look complete,
        # because a claim only gets lost when the graphs are joined.
        got = sum(1 for iri in info["relationship_iris"] if len(minted.get(iri, [name])) == 1)
        p["n_claims_json"] += max(want, 0)
        p["n_in_corpus"] += got
        p["n_mismatched"] += int(want < 0 or want != got)
    return [{"programme": k, **v, "all_claims_in_corpus": int(v["n_mismatched"] == 0)} for k, v in sorted(per.items())]


def per_experiment_table(report: dict) -> list[dict]:
    """One row for each project: how many claims `relate` checked, and how many its own graph has.

    `counts_match` is 1 if these are the same number. A claim that got lost in the join shows in `programme_table`.
    """
    rows = []
    for name, info in sorted(report["per_project"].items()):
        want = info["claims_json_relationships"]
        got = info["relationships"]
        rows.append(
            {
                "experiment": name,
                "dir": info["dir"],
                "n_claims_json": want,
                "n_in_corpus": got,
                "counts_match": int(want >= 0 and want == got),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write the rows as a table, with the keys of the first row as the header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


@command
def main(argv: list[str] | None = None) -> int:
    """Join the graphs, ask the questions, and write the joined graph, the report and the tables."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.corpus", description="Join the graphs of many projects and ask them questions."
    )
    ap.add_argument("sources", metavar="sources.tsv", help="the graphs to join")
    ap.add_argument("control", metavar="control_sources.tsv", help="other graphs to compare with, or the word none")
    ap.add_argument("out", type=Path, metavar="out.ttl", help="the joined graph")
    ap.add_argument("report", type=Path, metavar="report.json", help="the counts and the answers")
    ap.add_argument("ownership", type=Path, metavar="iri_ownership.csv", help="which project made which name")
    ap.add_argument("kinds", type=Path, metavar="iri_kinds.csv", help="how many names there are of each kind")
    ap.add_argument("programmes", type=Path, metavar="programmes.csv", help="the totals of each programme")
    ap.add_argument("experiments", type=Path, nargs="?", metavar="experiments.csv", help="the totals of each project")
    a = ap.parse_args(argv)
    sources = read_sources(a.sources)
    for name, n in Counter(name for name, _ in sources).items():
        if n > 1:
            print(f"  WARNING: {n} folders have the name {name!r}, so they count as one project")
    out_ttl, out_json = a.out, a.report
    merged, report = merge(sources)
    if not report["_minted"]:
        raise ProjectError(
            f"no project in {a.sources} has a results/graph.ttl that can be read, so nothing was written"
        )
    report["queries"] = ask(merged)

    # The second set of graphs is only there to compare with, so its joined graph is not kept.
    control = None
    if a.control != "none":
        _, control = merge(read_sources(a.control))
        report["control"] = {k: v for k, v in control.items() if k not in ("_minted", "per_project")}

    # Write the graph and the tables.
    out_ttl.parent.mkdir(parents=True, exist_ok=True)
    merged.serialize(destination=str(out_ttl), format="turtle")

    rows = table(report)
    _write_csv(a.ownership, rows)
    _write_csv(a.kinds, kind_table(report, control))
    _write_csv(a.programmes, programme_table(report))
    if a.experiments:
        _write_csv(a.experiments, per_experiment_table(report))

    # The report is for people, so the long lists that only the tables needed stay out.
    report["n_iris"] = len(rows)
    report["n_iris_one_experiment_only"] = sum(r["one_experiment_only"] for r in rows)
    del report["_minted"]
    for info in report["per_project"].values():
        info.pop("relationship_iris", None)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=False))

    print(
        f"  {out_ttl}: {report['triples']} triples, "
        f"{report['projects']} experiments, "
        f"{report['relationships']} relationships"
    )
    print(f"  {report['n_iris_one_experiment_only']} of {report['n_iris']} IRIs belong to one experiment")
    if control:
        print(
            f"  control: {control['relationships']} relationship node(s) from "
            f"{control['projects']} experiments, "
            f"{len(control['conflated'])} conflated subject(s)"
        )
    print(
        f"  {len(report['conflated'])} conflated subject(s), {len(report['quarantined'])} quarantined directory(ies)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
