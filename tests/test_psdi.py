"""A record for the catalogue of PSDI, the UK Physical Sciences Data Infrastructure, has to pass PSDI's rules.

The rules are written in SHACL, a language that says what a linked-data record may contain. A copy of them
ships with claimcheck, so a report always means the same rules. Three required fields have no true value until
PSDI lists the record: an identifier, a logo and a display priority. Only these may be missing, and a wrong
value in one of them is still an error.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("rdflib")
pytest.importorskip("pyshacl")

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import DCTERMS, XSD

from claimcheck import conform, dcat, psdi
from claimcheck.namespace import BASE

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"


@pytest.fixture
def project(tmp_path):
    """A project declaring everything PSDI needs and nothing it forbids."""
    root = tmp_path / "proj"
    (root / "data").mkdir(parents=True)
    (root / "data" / "x.csv").write_text("a,b\n1,2\n")
    (root / "context.toml").write_text(
        "[project]\n"
        'name = "fixture"\n'
        'title = "A fixture dataset"\n'
        'context = "Built by the test suite to exercise PSDI\'s shapes."\n'
        'license = "https://spdx.org/licenses/CC0-1.0.html"\n'
        'version = "1.0"\n'
        'date_published = "2026-08-17"\n'
        'keywords = ["chemistry", "provenance"]\n'
        'publisher = "Nobody in particular"\n\n'
        "[psdi]\n"
        'access_rights = "open"\n'
        'landing_page = "https://example.org/fixture"\n'
        'contact_point = "mailto:nobody@example.org"\n'
        'creators = [{ name = "A Person", orcid = "0000-0002-1825-0097" }]\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/x.csv"]\n'
    )
    return root


# ---------------------------------------------------------------------------
# PSDI's rules, as they ship with claimcheck
# ---------------------------------------------------------------------------


def test_the_shapes_ship_inside_the_package():
    """A file beside the package would be missing after `pip install`."""
    assert psdi.SHAPES_FILE.is_file(), psdi.SHAPES_FILE
    assert psdi.SHAPES_FILE.is_relative_to(Path(psdi.__file__).parent)


def test_the_vendored_shapes_are_the_bytes_the_record_claims():
    """`PROVENANCE.json` says which version of PSDI's file this is and gives its sha256. Without this test the file
    could change and nobody would notice."""
    prov = json.loads((psdi.SHAPES / "PROVENANCE.json").read_text())
    assert prov["upstream_commit"], "the shapes are pinned to nothing"
    for name, want in prov["files"].items():
        p = psdi.SHAPES / name
        assert p.is_file(), f"{name} is recorded and not shipped"
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got == want["sha256"], (
            f"{name} is not the file PROVENANCE.json describes: recorded {want['sha256'][:12]}, on disk {got[:12]}"
        )
        assert p.stat().st_size == want["bytes"]
    assert "CC0 1.0 Universal" in (psdi.SHAPES / prov["license_file"]).read_text(), "a copy needs its licence"
    told = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert "CC0-1.0" in told["license"] and "claimcheck/resources/psdi/LICENSE" in told["license-files"]


def test_nothing_is_shipped_that_no_code_opens():
    """Only the rules are read, so only the rules are shipped."""
    prov = json.loads((psdi.SHAPES / "PROVENANCE.json").read_text())
    shipped = {p.name for p in psdi.SHAPES.iterdir() if p.suffix == ".ttl"}
    assert shipped == set(prov["files"]), (shipped, set(prov["files"]))


def test_the_vendored_subset_is_the_whole_shapes_graph():
    """PSDI publishes two more files, and claimcheck does not ship them because they do not change a report.

    To test this, set `PSDI_UPSTREAM` to a folder with PSDI's own files. Without them the test is skipped.
    """
    import pyshacl

    env = os.environ.get("PSDI_UPSTREAM")
    upstream = Path(env) if env else Path(__file__).parent / "psdi_upstream"
    extra = [upstream / "psdi-dcat-ext.ttl", upstream / "psdi-voc.ttl"]
    if not all(p.is_file() for p in extra):
        pytest.skip(
            f"no upstream copy at {upstream} to compare against — set PSDI_UPSTREAM to a checkout of PSDI's own graphs"
        )
    data = psdi.build(EXAMPLE)

    def violations(paths):
        s = Graph()
        for f in paths:
            s.parse(f, format="turtle")
        _c, results, _t = pyshacl.validate(data, shacl_graph=s, inference="none", abort_on_first=False)
        return len(results)

    assert violations([psdi.SHAPES_FILE]) == violations([psdi.SHAPES_FILE, *extra])


# ---------------------------------------------------------------------------
# the record, and the three fields that may be missing
# ---------------------------------------------------------------------------


def test_a_fully_declared_project_conforms(project):
    r = psdi.check(project)
    assert not r.crashed, r.detail
    assert r.passed, r.real_violations
    assert len(r.exempt_violations) == 3, r.exempt_violations


def test_the_exemptions_are_exactly_the_three_psdi_issues(project):
    r = psdi.check(project)
    named = {v.split(":", 1)[0] for v in r.exempt_violations}
    assert named == set(psdi.EXEMPT), (named, set(psdi.EXEMPT))
    assert not r.conforms, (
        "the record fully conforms, so the three exemptions are describing "
        "nothing — check whether PSDI now issues identifiers differently"
    )


def test_removing_an_exemption_turns_it_into_a_real_failure(project):
    """An exemption that changes nothing would not be needed."""
    kept = {k: v for k, v in psdi.EXEMPT.items() if k != "IdentifierPropertyShape"}
    r = psdi.validate(psdi.build(project), exempt=kept)
    assert not r.passed
    assert any("Identifier" in v for v in r.real_violations), r.real_violations


def test_an_invented_identifier_is_not_covered_by_the_exemption(project):
    """PSDI gives out the identifiers. Having none yet is allowed, and making one up is not."""
    g = psdi.build(project)
    g.add(
        (
            URIRef(f"{BASE}dataset/fixture"),
            DCTERMS.identifier,
            Literal("https://resources.psdi.ac.uk/data/definitely-not-a-uuid", datatype=XSD.string),
        )
    )
    r = psdi.validate(g)
    assert not r.passed, "a fabricated identifier passed as exempt"
    assert any("NOT EXEMPT" in v for v in r.real_violations), r.real_violations
    assert psdi.EXEMPT_CONSTRAINT == "MinCountConstraintComponent"


def test_a_missing_keyword_is_a_real_failure_with_the_fix_in_it(project):
    """PSDI asks for keywords. claimcheck makes none up, because they would say something about the data that
    nobody said. The message names the file where they belong."""
    ctx = project / "context.toml"
    ctx.write_text(ctx.read_text().replace('keywords = ["chemistry", "provenance"]\n', ""))
    r = psdi.check(project)
    assert not r.passed
    hit = [v for v in r.real_violations if "Keyword" in v]
    assert hit and "context.toml" in hit[0], hit


def test_an_undeclarable_access_right_is_refused_not_dropped(project):
    """If the value were left out in silence, the record would be valid and the author would not learn that the
    field is missing."""
    ctx = project / "context.toml"
    ctx.write_text(ctx.read_text().replace('access_rights = "open"', 'access_rights = "public"'))
    with pytest.raises(psdi.UndeclarableValue, match="permits four values"):
        psdi.build(project)


def test_a_contact_name_is_refused_because_the_card_cannot_carry_one(project):
    """PSDI's contact card has room for an email address and a URL. A name would break the record, and leaving it
    out in silence would let the author think that it was published."""
    ctx = project / "context.toml"
    ctx.write_text(
        ctx.read_text().replace(
            'contact_point = "mailto:nobody@example.org"',
            'contact_point = "mailto:nobody@example.org"\ncontact_name = "Nobody"',
        )
    )
    with pytest.raises(psdi.UndeclarableValue, match="sh:closed"):
        psdi.build(project)


def test_the_record_declares_the_profile_it_claims(project):
    g = psdi.build(project)
    assert (None, DCTERMS.conformsTo, psdi.PROFILE) in g, (
        "a record that does not name its profile can only be guessed at"
    )


def test_no_checksum_is_emitted_and_the_reason_is_in_the_file():
    """PSDI allows SHA-1 only, and claimcheck computes SHA-256. To give one the name of the other would be false."""
    text = psdi.render(EXAMPLE)
    assert "checksum" not in text.lower(), "a checksum reached a PSDI record, whose profile permits SHA-1 only"
    assert "SHA-1 is the only" in Path(psdi.__file__).read_text(), (
        "the reason is not written down where the next reader will look"
    )


# ---------------------------------------------------------------------------
# why this is not the same record as the plain DCAT one
# ---------------------------------------------------------------------------


def test_plain_dcat_cannot_be_made_to_conform():
    """In PSDI's rules every term that is not listed is an error. The plain DCAT record has terms of our own, so one
    record cannot serve both."""
    r = psdi.validate(dcat.build(EXAMPLE))
    assert not r.passed
    # There are 23 with pyshacl 0.40.2. The limit is lower, because another version may count them differently.
    assert len(r.real_violations) >= 15, len(r.real_violations)
    assert any("is closed" in v for v in r.real_violations), (
        "no sh:closed violation, so plain DCAT's extra terms are being ignored "
        "rather than rejected — the two records could then be one"
    )


def test_the_example_names_exactly_what_it_still_needs():
    """The example project declares no keywords, and this is the one complaint about it."""
    r = psdi.check(EXAMPLE)
    assert not r.passed
    assert len(r.real_violations) == 1, r.real_violations
    assert "Keyword" in r.real_violations[0]


# ---------------------------------------------------------------------------
# a crash is not a verdict
# ---------------------------------------------------------------------------


def test_without_pyshacl_the_check_says_how_to_install_it(monkeypatch, project, capsys):
    """`conform` says the same, and still looks whether the record can be read."""
    monkeypatch.setitem(sys.modules, "pyshacl", None)
    assert psdi.main(["--check", str(project)]) == 1
    assert "pip install" in json.loads(capsys.readouterr().out)["detail"]
    record = project / "psdi.ttl"
    record.write_text(psdi.render(project))
    f = conform.check_one(record)
    assert f.status == conform.UNKNOWN and "pip install" in f.issues[0] and "absolute IRI" in f.detail


def test_a_licence_that_cannot_be_an_address_is_refused_by_name(project):
    context = project / "context.toml"
    context.write_text(context.read_text().replace("https://spdx.org/licenses/CC0-1.0.html", "CC BY 4.0"))
    with pytest.raises(psdi.UndeclarableValue, match=r"license = 'CC BY 4.0'"):
        psdi.build(project)


@pytest.mark.parametrize("written", ["2026-01-02T10:00:00", '"2026-01-02 10:00:00"', '"2026-01-02T10:00:00"'])
def test_a_date_with_a_time_stays_one(project, written):
    context = project / "context.toml"
    context.write_text(context.read_text().replace('"2026-08-17"', written))
    issued = next(psdi.build(project).objects(None, DCTERMS.issued))
    assert str(issued) == "2026-01-02T10:00:00"


def test_a_validator_crash_is_never_a_pass(monkeypatch, project):
    """If the validator crashes, nothing is known about the record, and the report has to say so."""
    monkeypatch.setattr(psdi, "SHAPES_FILE", Path("/no/such/shapes.ttl"))
    r = psdi.validate(psdi.build(project))
    assert r.crashed and not r.passed
    assert "did not reach a verdict" in r.detail
    assert r.as_dict()["crashed"] is True


def test_the_selftest_passes():
    assert psdi.main(["--selftest"]) == 0


def test_the_emitter_is_registered():
    from claimcheck import emit

    assert "psdi" in emit.available()
    if emit.available()["psdi"]:
        pytest.skip(emit.available()["psdi"])
    text = emit.emit("psdi", EXAMPLE)
    assert Graph().parse(data=text, format="turtle")
