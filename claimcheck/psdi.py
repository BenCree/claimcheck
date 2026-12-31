"""Write a project as DCAT the way PSDI wants it, and check that against PSDI's own rules.

    python -m claimcheck.psdi <project> [<out.ttl>]    # without a file, the text is printed
    python -m claimcheck.psdi --check <project>        # which of PSDI's rules the record breaks
    python -m claimcheck.psdi --selftest               # show that the check can fail

PSDI is the Physical Sciences Data Infrastructure of the UK, and its catalogue of datasets reads these records. It
publishes its rules (https://github.com/PSDI-UK/metadata) as "shapes" in SHACL, a language for what a record must and
may contain. A copy of them is in `resources/psdi`, and `pyshacl` checks a record against it.

The record from `dcat` breaks those rules, and that is why there is a second one. PSDI's shapes are closed: a term
that they do not list is an error. That holds for our digests and counts, and even for `dcat:distribution` from the
W3C.

Three of the required values cannot come from a project. PSDI itself gives out the identifier, and the logo and the
display priority are about how its catalogue shows the entry. The record leaves them out, and the check excuses that.
It does not excuse one that is there and has the wrong form.

Two more things may surprise you. There is no digest, because the shape for it says
"Currently, SHA-1 is the only supported algorithm", and ours are SHA-256. And keywords are required, but only the
author can choose them, so a project without any does not pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claimcheck._io import command, read_context
from claimcheck.croissant import refuse_shared_ids
from claimcheck.emit import install_hint, needs, project_name, project_table
from claimcheck.emit import main as emit_main
from claimcheck.exceptions import UndeclarableValue
from claimcheck.namespace import BASE, escaped, licence_address, of_project

with needs("psdi", __name__):
    from rdflib import Graph, Literal, Namespace, URIRef
    from rdflib.namespace import DCTERMS, FOAF, RDF, RDFS, SKOS, XSD
    from rdflib.term import Node

    from claimcheck.dcat import file_name

__all__ = [
    "EXEMPT",
    "EXEMPT_CONSTRAINT",
    "PROFILE",
    "SHAPES_FILE",
    "Conformance",
    "UndeclarableValue",
    "build",
    "check",
    "check_file",
    "render",
    "shapes_commit",
    "validate",
]

# The vocabularies that the terms come from.
DCAT = Namespace("http://www.w3.org/ns/dcat#")
DCMITYPE = Namespace("http://purl.org/dc/dcmitype/")
PSDIEXT = Namespace("http://metadata.psdi.ac.uk/psdi-dcat-ext#")
SH = Namespace("http://www.w3.org/ns/shacl#")
VCARD = Namespace("http://www.w3.org/2006/vcard/ns#")

#: PSDI's rules. They are inside the package, so that they are also there after a `pip install`. `PROVENANCE.json` in
#: the same folder says where they come from.
SHAPES = Path(__file__).resolve().parent / "resources" / "psdi"
SHAPES_FILE = SHAPES / "psdi-dcat-shacl.ttl"

#: The address of PSDI's rules. Every record from here names it, so that others know which rules it means to follow.
PROFILE = URIRef("http://metadata.psdi.ac.uk/psdi-dcat-shacl#")

#: The shapes that no record can satisfy before PSDI has taken it into its catalogue, each with the reason.
EXEMPT: dict[str, str] = {
    "IdentifierPropertyShape": "PSDI gives this identifier when it takes the record.",
    "LogoURLPropertyShape": "Only needed for the PSDI website.",
    "DisplayPriorityPropertyShape": "PSDI sets this for its website.",
}

#: The one kind of error that is excused for them: the value is missing. Any other kind is about a value that is there
#: and is wrong, such as an identifier that cannot be one of PSDI's.
EXEMPT_CONSTRAINT = "MinCountConstraintComponent"

#: The access rights that PSDI allows (`AccessRightsOptionalPropertyShape`), under the names that a project can use.
#: The addresses belong to COAR, the Confederation of Open Access Repositories.
_ACCESS = {
    "open": "http://purl.org/coar/access_right/c_abf2",
    "open access": "http://purl.org/coar/access_right/c_abf2",
    "restricted": "http://purl.org/coar/access_right/c_16ec",
    "embargoed": "http://purl.org/coar/access_right/c_f1cf",
    "metadata only": "http://purl.org/coar/access_right/c_14cb",
}


def _slug(text: str) -> str:
    """The text in a form that fits in a web address: small letters and digits, and a `-` for anything else."""
    return "".join(c if c.isalnum() else "-" for c in str(text).lower()).strip("-")


def _text(value: str) -> Literal:
    """A text for the graph, as a plain `xsd:string`. The shapes refuse one that is marked as English."""
    return Literal(value, datatype=XSD.string)


def _editorial(g: Graph, ds: URIRef, proj: dict[str, Any], meta: dict[str, Any]) -> None:
    """Add what only a catalogue asks for: landing page, access rights, publisher, contact and creators.

    The shapes want most of these as a web address with a type and a label or name of its own, and refuse a plain text.
    """
    if meta.get("landing_page"):
        page = URIRef(str(meta["landing_page"]))
        g.add((ds, DCAT.landingPage, page))
        g.add((page, RDF.type, FOAF.Document))
        # The label is required (`FoafDocumentNodeShape`), so without one the address is used again.
        g.add((page, RDFS.label, _text(str(meta.get("landing_page_label") or meta["landing_page"]))))

    # The access rights are one of the names in `_ACCESS`, or an address. Only the check looks whether PSDI allows that
    # address.
    if meta.get("access_rights"):
        raw = str(meta["access_rights"]).strip()
        iri = _ACCESS.get(raw.lower()) or (raw if raw.startswith("http") else None)
        if iri is None:
            raise UndeclarableValue(
                f"[psdi].access_rights = {raw!r} is not one of "
                f"{sorted(set(_ACCESS))} and is not a COAR IRI. This profile "
                f"permits four values."
            )
        node = URIRef(iri)
        g.add((ds, DCTERMS.accessRights, node))
        g.add((node, RDF.type, DCTERMS.RightsStatement))
        g.add((node, RDFS.label, _text(raw)))

    # A publisher without an address of its own gets one inside this record.
    if meta.get("publisher_url") or proj.get("publisher"):
        url = meta.get("publisher_url")
        who = URIRef(str(url)) if url else URIRef(f"{ds}#publisher")
        g.add((ds, DCTERMS.publisher, who))
        g.add((who, RDF.type, FOAF.Agent))
        # Here the name is `foaf:name`, and an `rdfs:label` beside it would be an error (`FoafAgentTargetClassShape`).
        g.add((who, FOAF.name, _text(str(proj.get("publisher") or url))))

    # The contact card has room for an email address and a web page, and not for a name (`VCardNodeShape`). With a page
    # about the person, the name is left out. Without one this stops, because the name would be lost and the author not
    # told.
    if meta.get("contact_name") and not meta.get("contact_url"):
        raise UndeclarableValue(
            "[psdi].contact_name cannot be carried: PSDI's VCardNodeShape is "
            "sh:closed and permits vcard:hasEmail and vcard:hasURL only, so a "
            "name on the card makes the record non-conformant. Put a page "
            "about the person in [psdi].contact_url, or drop the name."
        )
    if meta.get("contact_point") or meta.get("contact_url"):
        card = URIRef(f"{ds}#contact")
        g.add((ds, DCAT.contactPoint, card))
        g.add((card, RDF.type, VCARD.Kind))
        if meta.get("contact_point"):
            raw = str(meta["contact_point"]).strip()
            # The address as plain text. The shape refuses a `mailto:` link (`HasEmailPropertyShape`).
            g.add((card, VCARD.hasEmail, _text(raw.removeprefix("mailto:"))))
        if meta.get("contact_url"):
            g.add((card, VCARD.hasURL, URIRef(str(meta["contact_url"]))))

    for c in meta.get("creators", []):
        orcid, nm = c.get("orcid"), c.get("name")
        if not (orcid or nm):
            continue
        # A creator has to be a web address (`CreatorPropertyShape`), and an ORCID is one for a person. Without it the
        # creator gets one inside this record, made from the name.
        who = (
            URIRef(orcid if str(orcid).startswith("http") else f"https://orcid.org/{orcid}")
            if orcid
            else URIRef(f"{ds}#creator-{_slug(nm)}")
        )
        g.add((ds, DCTERMS.creator, who))
        g.add((who, RDF.type, FOAF.Agent))
        g.add((who, FOAF.name, _text(nm or str(who))))


def build(root: Path | str) -> Graph:
    """The PSDI record of a project, as an RDF graph.

    The main facts come from `[project]` in `context.toml`. What only a catalogue asks for, such as a contact, comes
    from `[psdi]`, which is optional. Whatever is not declared is left out and not made up.

    Parameters
    ----------
    root
        The folder with `context.toml`.

    Raises
    ------
    UndeclarableValue
        If the access rights are neither a name in `_ACCESS` nor a web address, if the contact has a name and no web
        page, or if the licence cannot be an address.
    """
    root = Path(root)
    ctx = read_context(root)
    proj, name = project_table(ctx), project_name(ctx)
    meta = ctx.get("psdi", {})
    refuse_shared_ids(root, ctx.get("datasets", []), file_name)

    g = Graph()
    for pfx, ns in (
        ("dcat", DCAT),
        ("dcterms", DCTERMS),
        ("dcmitype", DCMITYPE),
        ("psdiDcatExt", PSDIEXT),
        ("foaf", FOAF),
        ("vcard", VCARD),
        ("skos", SKOS),
    ):
        g.bind(pfx, ns)

    # The project as a whole.
    ds = URIRef(f"{BASE}dataset/{escaped(name)}")
    g.add((ds, RDF.type, DCAT.Dataset))
    # Say which rules this record means to follow. `conform` looks for this, and does not hold the record from `dcat`
    # against rules that it never promised to follow.
    g.add((ds, DCTERMS.conformsTo, PROFILE))
    g.add((PROFILE, RDF.type, DCTERMS.Standard))
    # An address alone is not enough for the shapes. It needs a label too, and may have nothing else
    # (`StandardNodeShape`).
    g.add((PROFILE, RDFS.label, _text("PSDI DCAT profile (SHACL)")))
    g.add((ds, DCTERMS.title, _text(proj.get("title") or name)))
    g.add((ds, RDFS.label, _text(name)))
    # A description is required. Without a long one, the title has to do.
    desc = (proj.get("context") or "").strip() or proj.get("title") or name
    g.add((ds, DCTERMS.description, _text(desc)))
    for kw in proj.get("keywords", []):
        g.add((ds, DCAT.keyword, _text(str(kw))))
    # What kind of thing this is, from the short list of the Dublin Core (the DCMI Type Vocabulary), with its label.
    g.add((ds, DCTERMS.type, DCMITYPE.Dataset))
    g.add((DCMITYPE.Dataset, RDF.type, SKOS.Concept))
    g.add((DCMITYPE.Dataset, SKOS.prefLabel, _text("Dataset")))
    if proj.get("license"):
        address = licence_address(str(proj["license"]))
        if address is None:
            raise UndeclarableValue(
                f"[project].license = {proj['license']!r} cannot be carried: a PSDI record names a licence by its web "
                f"address. Give that, or a short name with its version from https://spdx.org/licenses/, like CC0-1.0"
            )
        lic = URIRef(address)
        g.add((ds, DCTERMS.license, lic))
        g.add((lic, RDF.type, DCTERMS.LicenseDocument))
    if proj.get("version"):
        g.add((ds, DCAT.version, _text(str(proj["version"]))))
    if proj.get("date_published"):
        # The shape wants a time as well (`IssuedPropertyShape`), so a day becomes midnight of that day.
        # The `T` between the two is missing if the author wrote a space, or a TOML date without quotes.
        stamp = str(proj["date_published"]).replace(" ", "T")
        g.add((ds, DCTERMS.issued, Literal(stamp if "T" in stamp else stamp + "T00:00:00", datatype=XSD.dateTime)))
    _editorial(g, ds, proj, meta)

    # Each file is a distribution, which is DCAT's word for something that you can download. There is no digest here:
    # the text at the top of this file says why.
    own = of_project(name)
    for d in ctx.get("datasets", []):
        for rel in d["files"]:
            p = root / rel
            dist = URIRef(f"{own}distribution/{file_name(rel)}")
            g.add((dist, RDF.type, DCAT.Distribution))
            # The W3C links a file with `dcat:distribution`. PSDI's shape asks for `dcat:Distribution` with a capital
            # letter, which is the name of the class, so this is probably a slip (`DistributionPropertyShape`). The
            # record has to follow it all the same, and it cannot carry both, because the shape for a dataset is closed
            # (`DatasetNodeShape`).
            g.add((ds, DCAT.Distribution, dist))
            g.add((dist, DCTERMS.title, _text(Path(rel).name)))
            # The shape wants a web address and refuses a path (`DownloadURLPropertyShape`). This one names the file,
            # and there is no page behind it (see `namespace`), so nobody can download the file with it yet.
            access = URIRef(f"{own}artifact/{escaped(rel)}")
            g.add((dist, DCAT.downloadURL, access))
            g.add((access, RDF.type, RDFS.Resource))
            if p.is_file():
                g.add((dist, DCAT.byteSize, Literal(p.stat().st_size, datatype=XSD.nonNegativeInteger)))
    return g


def render(root: Path | str) -> str:
    """The record as Turtle, the usual text form of RDF."""
    return build(root).serialize(format="turtle")


@dataclass
class Conformance:
    """What the check of one record against PSDI's rules found."""

    #: No error at all, not even one of those in `EXEMPT`.
    conforms: bool
    #: The errors that `EXEMPT` excuses.
    exempt_violations: list[str] = field(default_factory=list)
    #: All other errors.
    real_violations: list[str] = field(default_factory=list)
    #: Which version of PSDI's rules was used.
    shapes_commit: str = ""
    #: The checker itself broke, so there is no answer about the record.
    crashed: bool = False
    #: What went wrong then.
    detail: str = ""

    @property
    def passed(self) -> bool:
        """The check ran to the end and found no error, other than those in `EXEMPT`."""
        return not self.crashed and not self.real_violations

    def as_dict(self) -> dict[str, Any]:
        """The result as `--check` prints it, with at most 20 errors of each kind."""
        return {
            "validator": "pyshacl against PSDI's published shapes",
            "shapes_commit": self.shapes_commit,
            "fully_conforms": self.conforms,
            "passed_excluding_exemptions": self.passed,
            "crashed": self.crashed,
            "detail": self.detail,
            "exemptions": EXEMPT,
            "exemption_scope": EXEMPT_CONSTRAINT,
            "exempt_violations": self.exempt_violations[:20],
            "real_violations": self.real_violations[:20],
        }


def shapes_commit() -> str:
    """The commit of PSDI's repository that our copy of the rules comes from (12 characters), or an empty text."""
    f = SHAPES / "PROVENANCE.json"
    if not f.is_file():
        return ""
    return str(json.loads(f.read_text()).get("upstream_commit", ""))[:12]


def _last_part(iri: Node | None) -> str:
    """The last part of a web address, such as `KeywordPropertyShape`, or `?` if there is no address."""
    return str(iri).rsplit("#", 1)[-1].rsplit("/", 1)[-1] if iri else "?"


def validate(data: Graph, exempt: dict[str, str] | None = None) -> Conformance:
    """Check a record against PSDI's rules.

    Parameters
    ----------
    data
        The record.
    exempt
        The shapes that a record may leave without a value, with the reason. By default `EXEMPT`.
    """
    # Imported here, so that writing a record works without it.
    try:
        import pyshacl
    except ImportError:
        return Conformance(
            conforms=False,
            crashed=True,
            detail=f"pyshacl is not installed. {install_hint('psdi')}",
            shapes_commit=shapes_commit(),
        )

    exempt = EXEMPT if exempt is None else exempt
    try:
        shapes = Graph().parse(SHAPES_FILE, format="turtle")
        conforms, results, _ = pyshacl.validate(data, shacl_graph=shapes, inference="none", abort_on_first=False)
    except Exception as e:
        # The checker broke. That says nothing about the record.
        return Conformance(
            conforms=False,
            crashed=True,
            detail=f"pyshacl did not reach a verdict — {type(e).__name__}: {e}"[:400],
            shapes_commit=shapes_commit(),
        )

    # Each error names the shape that it is about (`name`) and the kind of rule that was broken (`kind`).
    exempt_hits: list[str] = []
    real: list[str] = []
    for r in results.subjects(RDF.type, SH.ValidationResult):
        name = _last_part(results.value(r, SH.sourceShape))
        kind = _last_part(results.value(r, SH.sourceConstraintComponent))
        line = f"{name}: {results.value(r, SH.resultMessage)}"
        if name == "KeywordPropertyShape" and kind == EXEMPT_CONSTRAINT:
            line += "  [declare `keywords = [...]` under [project] in context.toml — this one is not invented for you]"
        # A missing value is excused for the shapes in `exempt`. A wrong one is not, and the message says so.
        waived = name in exempt and kind == EXEMPT_CONSTRAINT
        if not waived and name in exempt:
            line = (
                f"{line}  [NOT EXEMPT: the exemption for {name} covers a "
                f"missing value ({EXEMPT_CONSTRAINT}), and this is a "
                f"{kind} violation of a value that is present]"
            )
        (exempt_hits if waived else real).append(line)
    return Conformance(
        conforms=bool(conforms), exempt_violations=exempt_hits, real_violations=real, shapes_commit=shapes_commit()
    )


def check(root: Path | str) -> Conformance:
    """Make the record of a project and check it."""
    return validate(build(root))


def check_file(path: Path | str) -> Conformance:
    """Check a record that is in a Turtle file. `conform` uses this, so that it needs no RDF library itself."""
    try:
        g = Graph().parse(Path(path), format="turtle")
    except Exception as e:
        return Conformance(
            conforms=False,
            crashed=False,
            real_violations=[f"will not parse as Turtle — {type(e).__name__}: {e}"[:200]],
            shapes_commit=shapes_commit(),
        )
    return validate(g)


#: A small record that breaks no rule outside `EXEMPT`. It is written out here, so that `--selftest` needs no project.
_KNOWN_GOOD = f"""
@prefix dcat: <http://www.w3.org/ns/dcat#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix dcmitype: <http://purl.org/dc/dcmitype/> .
@prefix psdiShacl: <http://metadata.psdi.ac.uk/psdi-dcat-shacl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

<{BASE}dataset/selftest> a dcat:Dataset ;
    dcterms:title "selftest"^^xsd:string ;
    dcterms:description "a record built to prove this checker can fail"^^xsd:string ;
    rdfs:label "selftest"^^xsd:string ;
    dcat:keyword "chemistry"^^xsd:string ;
    dcterms:type dcmitype:Dataset ;
    dcterms:conformsTo psdiShacl: ;
    dcat:Distribution <{BASE}distribution/x_csv> .

psdiShacl: a dcterms:Standard ; rdfs:label "PSDI DCAT profile (SHACL)"^^xsd:string .

dcmitype:Dataset a skos:Concept ; skos:prefLabel "Dataset"^^xsd:string .

<{BASE}distribution/x_csv> a dcat:Distribution ;
    dcterms:title "x.csv"^^xsd:string ;
    dcat:downloadURL <{BASE}artifact/x.csv> .

<{BASE}artifact/x.csv> a rdfs:Resource .
"""


def _selftest() -> int:
    """Show that the check accepts a good record and refuses two bad ones, also where the tests are not installed."""
    ok = True
    good = Graph().parse(data=_KNOWN_GOOD, format="turtle")
    r = validate(good)
    print(
        f"  {'PASS' if r.passed else 'FAIL'}  a conformant record passes"
        f"{'' if r.passed else '  ' + str(r.real_violations[:3])}"
    )
    ok &= r.passed
    # A made-up identifier. The record may go without one, but this one is there and wrong.
    bad = Graph().parse(data=_KNOWN_GOOD, format="turtle")
    made_up = _text("https://resources.psdi.ac.uk/data/not-a-real-uuid")
    bad.add((URIRef(f"{BASE}dataset/selftest"), DCTERMS.identifier, made_up))
    r = validate(bad)
    caught = not r.passed and any("NOT EXEMPT" in v for v in r.real_violations)
    print(f"  {'PASS' if caught else 'FAIL'}  an invented identifier is refused by the exemption's scope")
    ok &= caught
    # No keyword.
    bare = Graph().parse(data=_KNOWN_GOOD, format="turtle")
    bare.remove((None, DCAT.keyword, None))
    r = validate(bare)
    caught = not r.passed and any("Keyword" in v for v in r.real_violations)
    print(f"  {'PASS' if caught else 'FAIL'}  a record with no keyword fails")
    ok &= caught
    print(f"\nselftest: {'PASS' if ok else 'FAIL'}  (shapes {shapes_commit() or 'unpinned'})")
    return 0 if ok else 1


@command
def main(argv: list[str] | None = None) -> int:
    """The command: write the record, check it with `--check`, or test the check with `--selftest`."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.psdi", description="Write the catalogue record of a project for PSDI, or check it."
    )
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="the folder of the project (default: here)")
    ap.add_argument("out", type=Path, nargs="?", help="the file to write (default: print it)")
    ap.add_argument("--check", action="store_true", help="check the record and write nothing")
    ap.add_argument(
        "--selftest", action="store_true", help="test the check itself, with records that it has to refuse"
    )
    a = ap.parse_intermixed_args(argv)
    if a.selftest:
        return _selftest()
    if a.check:
        r = check(a.root)
        print(json.dumps(r.as_dict(), indent=2))
        if r.crashed:
            print(
                "\npyshacl did not reach a verdict. This is a sentence about the validator, not about your record.",
                file=sys.stderr,
            )
        return 0 if r.passed else 1
    return emit_main(["psdi", str(a.root), *([str(a.out)] if a.out else [])])


if __name__ == "__main__":
    raise SystemExit(main())
