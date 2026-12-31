"""Write a project as DCAT, the format that catalogues of datasets read.

    python -m claimcheck.dcat <project> [<out.ttl>]    # without a file, the text is printed

DCAT is the W3C's vocabulary for one entry in a catalogue (https://www.w3.org/TR/vocab-dcat-3/): the title, the
publisher, the licence, the keywords, and links to the files. Portals such as data.gov and data.europa.eu and the
repositories of universities read it. It lets somebody find the dataset, and Croissant then says how to load it. The
record is written in RDF, as a list of facts that each have a subject, a verb and an object.

The links to the data start in the folder of the record. A record that is only printed is meant for the folder
`results` of the project, and from another folder its links lead nowhere.

Whatever has a place in DCAT goes there, because then a catalogue can use it without knowing claimcheck. That holds for
the digest of a file and for where the file came from. DCAT has no term for a verdict. The number of refuted claims
therefore stands under a term of our own, and not under a `dcat:` term that does not exist.

PSDI reads DCAT too, but takes no record with a term that is not on its list. The one for PSDI comes from `psdi`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from claimcheck._io import read_context, read_json
from claimcheck.croissant import refuse_shared_ids
from claimcheck.datasets import sha256
from claimcheck.emit import main as emit_main
from claimcheck.emit import needs, project_name, project_table
from claimcheck.namespace import BASE, NS, escaped, licence_address, of_project

with needs("graph", __name__):
    from rdflib import Graph, Literal, Namespace, URIRef
    from rdflib.namespace import DCTERMS, FOAF, RDF, XSD

__all__ = ["build", "readback", "render"]

# The vocabularies that the terms come from: DCAT, SPDX for the digest of a file, and our own.
DCAT = Namespace("http://www.w3.org/ns/dcat#")
SPDX = Namespace("http://spdx.org/rdf/terms#")
CC = Namespace(NS)


def _download_url(root: Path, rel: str, out_dir: Path | str | None) -> str:
    """The path to a data file from the folder where the record goes, because a reader starts from there."""
    if out_dir is None:
        # Without a folder, the record is taken to go where a project keeps its results.
        out_dir = root / "results"
    return os.path.relpath(root / rel, Path(out_dir))


def file_name(rel: str) -> str:
    """The last part of the address of a file, made from its path in the project."""
    return escaped(rel.replace("/", "_"))


def _distribution(
    g: Graph, root: Path, rel: str, dataset: dict[str, Any], out_dir: Path | str | None, own: str
) -> URIRef:
    """The address of one file in the graph, after adding what we know about it.

    DCAT calls a file that you can download a distribution. `own` is how every address of this project starts.
    """
    path = root / rel
    dist = URIRef(f"{own}distribution/{file_name(rel)}")
    g.add((dist, RDF.type, DCAT.Distribution))
    g.add((dist, DCTERMS.title, Literal(Path(rel).name)))
    g.add((dist, DCAT.downloadURL, Literal(_download_url(root, rel, out_dir))))
    g.add((dist, DCAT.mediaType, Literal("text/csv")))
    if path.is_file():
        g.add((dist, DCAT.byteSize, Literal(path.stat().st_size, datatype=XSD.nonNegativeInteger)))
        # DCAT has a term for the digest of a file, so any catalogue can check the file with it
        # (https://www.w3.org/TR/vocab-dcat-3/#Property:distribution_checksum).
        checksum = URIRef(f"{own}checksum/{file_name(rel)}")
        g.add((checksum, RDF.type, SPDX.Checksum))
        g.add((checksum, SPDX.algorithm, SPDX.checksumAlgorithm_sha256))
        g.add((checksum, SPDX.checksumValue, Literal(sha256(path))))
        g.add((dist, SPDX.checksum, checksum))
    # Where the file came from, in a sentence that a catalogue can show as it is.
    if dataset["origin"] == "manual":
        came_from = f"Manually imported. Source: {dataset.get('source')}. Retrieved: {dataset.get('retrieved')}."
    else:
        # Not every project has a rule for it, so do not promise one.
        came_from = "Computed, and not imported by hand, as the project's context.toml declares it."
    g.add((dist, DCTERMS.provenance, Literal(came_from)))
    return dist


def build(root: Path | str, out_dir: Path | str | None = None) -> Graph:
    """The catalogue record of a project, as an RDF graph.

    Parameters
    ----------
    root
        The folder with `context.toml`.
    out_dir
        The folder where you are going to save the record, by default `results`. The links to the files start there.
    """
    root = Path(root)
    ctx = read_context(root)
    proj, name = project_table(ctx), project_name(ctx)
    refuse_shared_ids(root, ctx.get("datasets", []), file_name)
    # A project that was not checked yet has no claims to count.
    claims_file = root / "results" / "claims.json"
    claims = read_json(claims_file) if claims_file.is_file() else {"relationships": []}

    g = Graph()
    for pfx, ns in (("dcat", DCAT), ("dct", DCTERMS), ("spdx", SPDX), ("foaf", FOAF), ("cc", CC)):
        g.bind(pfx, ns)

    # The project as a whole. What it does not say about itself is left out.
    ds = URIRef(f"{BASE}dataset/{escaped(name)}")
    g.add((ds, RDF.type, DCAT.Dataset))
    g.add((ds, DCTERMS.title, Literal(proj.get("title", name))))
    g.add((ds, DCTERMS.identifier, Literal(name)))
    if proj.get("context"):
        g.add((ds, DCTERMS.description, Literal(proj["context"].strip())))
    if proj.get("license"):
        # A licence without an address stays text.
        address = licence_address(str(proj["license"]))
        g.add((ds, DCTERMS.license, URIRef(address) if address else Literal(proj["license"])))
    for key, term in (("date_published", DCTERMS.issued), ("version", DCTERMS.hasVersion)):
        if proj.get(key):
            # A web address becomes a link.
            v = proj[key]
            g.add((ds, term, URIRef(v) if str(v).startswith("http") else Literal(v)))
    for kw in proj.get("keywords", []):
        g.add((ds, DCAT.keyword, Literal(kw)))
    # A publisher is an entry of its own, with a name. Projects with the same publisher share it.
    if proj.get("publisher"):
        pub = URIRef(f"{BASE}publisher/{escaped(proj['publisher'])}")
        g.add((pub, RDF.type, FOAF.Agent))
        g.add((pub, FOAF.name, Literal(proj["publisher"])))
        g.add((ds, DCTERMS.publisher, pub))

    for d in ctx.get("datasets", []):
        for rel in d["files"]:
            g.add((ds, DCAT.distribution, _distribution(g, root, rel, d, out_dir, of_project(name))))

    # How the claims came out, under our own terms.
    refuted = sum(1 for r in claims["relationships"] if r["verdict"] == "refuted")
    unver = sum(1 for r in claims["relationships"] if r["verdict"] == "unverifiable")
    g.add((ds, CC.claimsChecked, Literal(len(claims["relationships"]), datatype=XSD.integer)))
    g.add((ds, CC.claimsRefuted, Literal(refuted, datatype=XSD.integer)))
    g.add((ds, CC.claimsUnverifiable, Literal(unver, datatype=XSD.integer)))
    return g


def render(root: Path | str, out_dir: Path | str | None = None) -> str:
    """The record as Turtle, the usual text form of RDF. The parameters are those of `build`."""
    return build(root, out_dir).serialize(format="turtle")


def readback(path: Path | str) -> tuple[list[str], int]:
    """Whether somebody who has only this record finds the files that it names.

    A record can be right in every term and still point at nothing. A path in it has to lead to the file from the
    folder that the record is in, because a reader knows no other folder. Web addresses are not fetched, so that the
    answer does not depend on the network.

    Parameters
    ----------
    path
        The record, as a Turtle file.

    Returns
    -------
    tuple
        What is wrong, in sentences, and how many paths were followed. If that number is zero, nothing was checked,
        and an empty list of complaints is not good news.
    """
    path = Path(path)
    here = path.parent
    try:
        g = Graph().parse(path, format="turtle")
    except Exception as e:
        return ([f"the record will not parse — {type(e).__name__}: {e}"[:200]], 0)

    bad: list[str] = []
    n = 0
    local = 0
    for _dist, _p, o in g.triples((None, DCAT.downloadURL, None)):
        n += 1
        # A web address is not followed.
        raw = str(o)
        if isinstance(o, URIRef) or "://" in raw:
            continue
        local += 1
        if (here / raw).is_file():
            continue
        # If the path works from a folder nearby, the message names that one, and then the mistake is easy to repair.
        found = next((str(b) for b in (here.parent, here.parent.parent, Path.cwd()) if (b / raw).is_file()), None)
        bad.append(
            f"dcat:downloadURL {raw!r} does not resolve from {here}, which is "
            f"the only base a consumer holding this file has"
            + (
                f" — it resolves from {found}, and the record does not say so"
                if found
                else " — and it resolves from no nearby directory either"
            )
        )
    if not n:
        bad.append("this record names no dcat:downloadURL, so it tells a consumer where nothing is")
    return bad, local


def main(argv: list[str] | None = None) -> int:
    """The command, which is the same as `python -m claimcheck.emit dcat`."""
    a = argv if argv is not None else sys.argv[1:]
    return emit_main(["dcat", *a])


if __name__ == "__main__":
    raise SystemExit(main())
