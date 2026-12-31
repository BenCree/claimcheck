"""RO-Crate: a folder packed together with a description of every file in it (`claimcheck.rocrate`).

Three things can go wrong here without an error. The library writes a newer version of the format
unless it is told which one. RO-Crate 1.1 has no term for a checksum, so readers drop `sha256` unless
the crate defines it. And file names count from the folder that holds `ro-crate-metadata.json`, so a
crate stored one folder deeper names files that are not there.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("rocrate")

from claimcheck import rocrate

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"
CONTEXTS = REPO / "tests" / "fixtures" / "contexts"


@pytest.fixture
def project(tmp_path):
    """A small project with a licence, which RO-Crate 1.1 requires."""
    root = tmp_path / "proj"
    (root / "data").mkdir(parents=True)
    (root / "data" / "x.csv").write_text("a,b\n1,2\n3,4\n")
    (root / "context.toml").write_text(
        '[project]\nname = "fixture"\ntitle = "A fixture"\n'
        'license = "https://spdx.org/licenses/CC0-1.0.html"\n'
        'date_published = "2026-08-17"\n\n'
        '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/x.csv"]\n'
    )
    return root


# ---------------------------------------------------------------------------
# the version
# ---------------------------------------------------------------------------


def test_the_crate_is_1_1_and_says_so(project):
    """A plain `ROCrate()` writes a newer version (1.3 in ro-crate-py 0.17.0), so claimcheck names the version."""
    assert rocrate.RO_CRATE_VERSION == "1.1"
    doc = rocrate.build(project)
    desc = next(e for e in doc["@graph"] if e["@id"] == "ro-crate-metadata.json")
    assert desc["conformsTo"]["@id"] == "https://w3id.org/ro/crate/1.1"


def test_the_default_version_really_is_something_else(project):
    """If the library wrote 1.1 by itself, the test above would show nothing."""
    from rocrate.rocrate import ROCrate

    bare = ROCrate()
    doc = bare.metadata.generate()
    desc = next(e for e in doc["@graph"] if e["@id"] == "ro-crate-metadata.json")
    assert desc["conformsTo"]["@id"] != "https://w3id.org/ro/crate/1.1", (
        "the library's default is now 1.1, so passing the version explicitly no "
        "longer changes anything — check whether this module should move too"
    )


def test_the_stored_context_is_the_published_one():
    """The tests read every crate with this copy of the RO-Crate terms, so that they need no network
    (see `conftest.py`). A changed byte in it would change what the crates mean."""
    record = json.loads((CONTEXTS / "PROVENANCE.json").read_text())
    ((name, want),) = record["files"].items()
    body = (CONTEXTS / name).read_bytes()
    assert hashlib.sha256(body).hexdigest() == want["sha256"] and len(body) == want["bytes"]
    says = json.loads(body)
    assert says["@id"] == record["source"] and says["version"] == record["version"]


# ---------------------------------------------------------------------------
# the checksums
# ---------------------------------------------------------------------------


def test_sha256_is_declared_in_the_context(project):
    doc = rocrate.build(project)
    ctx = doc["@context"]
    assert isinstance(ctx, list), (
        "extra_terms should have made @context an array with a local mapping "
        "appended; a bare string means nothing was declared"
    )
    assert any(isinstance(c, dict) and "sha256" in c for c in ctx), ctx


def test_an_undeclared_sha256_expands_to_nothing(project):
    """`json.loads` shows `sha256` whether the crate defines it or not. A reader of JSON-LD first
    replaces each short name by its full address, and a name without a definition is gone after that.
    """
    rdflib = pytest.importorskip("rdflib")
    published = json.loads((CONTEXTS / "ro-crate-1.1.context.jsonld").read_text())["@context"]

    def expand(crate: dict):
        """Read the crate as JSON-LD, with the stored terms in place of the address they come from."""
        context = [published if c == "https://w3id.org/ro/crate/1.1/context" else c for c in crate["@context"]]
        return rdflib.Graph().parse(data=json.dumps({**crate, "@context": context}), format="json-ld")

    doc = rocrate.build(project)
    good = expand(doc)
    n_good = sum(1 for _ in good.triples((None, rdflib.URIRef("http://spdx.org/rdf/terms#checksumValue"), None)))
    assert n_good >= 1, "the declared digest did not survive expansion"

    stripped = json.loads(json.dumps(doc))
    stripped["@context"] = [c for c in stripped["@context"] if not isinstance(c, dict)]
    bad = expand(stripped)
    n_bad = sum(1 for _ in bad.triples((None, rdflib.URIRef("http://spdx.org/rdf/terms#checksumValue"), None)))
    assert n_bad == 0, (
        "an undeclared `sha256` survived expansion, so declaring it in "
        "@context is protecting nothing and this test proves nothing"
    )


def test_every_file_carries_a_real_digest(project):
    doc = rocrate.build(project)
    files = [e for e in doc["@graph"] if e.get("@type") == "File"]
    assert files, "the crate describes no file"
    from claimcheck.croissant import sha256

    for e in files:
        assert len(e["sha256"]) == 64
        assert e["sha256"] == sha256(project / e["@id"])


# ---------------------------------------------------------------------------
# the folder that a crate describes
# ---------------------------------------------------------------------------


def test_a_crate_written_at_its_root_reads_back(project):
    out = rocrate.write(project)
    assert out == project / "ro-crate-metadata.json"
    complaints, n = rocrate.readable(out)
    assert not complaints, complaints
    assert n >= 1, "nothing was dereferenced, so this passed over zero checks"


def test_writing_a_crate_away_from_its_root_is_refused(project):
    (project / "results").mkdir()
    with pytest.raises(rocrate.CrateError, match="IS the crate root"):
        rocrate.write(project, project / "results" / "ro-crate-metadata.json")


def test_a_misplaced_crate_is_caught_by_reading_it(project):
    """The same crate, put there by hand. Reading it back has to show that its files are not found."""
    doc = rocrate.build(project)
    (project / "results").mkdir()
    moved = project / "results" / "ro-crate-metadata.json"
    moved.write_text(json.dumps(doc, indent=2))
    complaints, _n = rocrate.readable(moved)
    assert any("denotes nothing" in c for c in complaints), complaints


def test_a_wrong_digest_is_caught_at_read_time(project):
    """The required rules of RO-Crate 1.1 do not compare checksums, so a validator would not notice."""
    out = rocrate.write(project)
    doc = json.loads(out.read_text())
    for e in doc["@graph"]:
        if e.get("sha256"):
            e["sha256"] = "0" * 64
    out.write_text(json.dumps(doc))
    complaints, _n = rocrate.readable(out)
    assert any("sha256" in c for c in complaints), complaints


def test_a_wrong_size_is_caught_at_read_time(project):
    out = rocrate.write(project)
    doc = json.loads(out.read_text())
    for e in doc["@graph"]:
        if e.get("contentSize"):
            e["contentSize"] = 999999
    out.write_text(json.dumps(doc))
    complaints, _n = rocrate.readable(out)
    assert any("contentSize" in c for c in complaints), complaints


def test_a_space_in_a_file_name_does_not_make_our_own_crate_unreadable(project):
    """The library writes the space as `%20`, as in any web address."""
    (project / "data" / "my x.csv").write_text("a\n1\n")
    assert rocrate.readable(rocrate.write(project)) == ([], 3)


def test_a_size_in_words_is_not_compared(project):
    """Other programs write sizes such as `3 KB`. The digest still says whether the file is the right one."""
    out = rocrate.write(project)
    doc = json.loads(out.read_text())
    for entry in rocrate._file_entries(doc):
        entry["contentSize"] = "3 KB"
    out.write_text(json.dumps(doc))
    assert rocrate.readable(out) == ([], 2)


def test_the_british_licence_reaches_the_crate(project):
    context = project / "context.toml"
    context.write_text(context.read_text().replace("license =", "licence ="))
    licence = rocrate.root_dataset(rocrate.build(project))["license"]
    assert licence == {"@id": "https://spdx.org/licenses/CC0-1.0.html"}


def test_a_crate_that_names_no_file_is_not_a_pass(tmp_path):
    """With nothing to check there is nothing to complain about, and that must not look like a pass."""
    (tmp_path / "ro-crate-metadata.json").write_text(
        json.dumps(
            {"@context": "https://w3id.org/ro/crate/1.1/context", "@graph": [{"@id": "./", "@type": "Dataset"}]}
        )
    )
    complaints, n = rocrate.readable(tmp_path / "ro-crate-metadata.json")
    assert n == 0
    assert any("nothing in it" in c for c in complaints), complaints


# ---------------------------------------------------------------------------
# roc-validator, a program that checks a crate against the specification
# ---------------------------------------------------------------------------


def test_roc_validator_passes_a_crate_we_built(project):
    pytest.importorskip("rocrate_validator")
    rocrate.write(project)
    r = rocrate.validate(project)
    assert not r.crashed, r.issues
    assert r.checks_run > 0, "no check ran, so nothing agreed to anything"
    assert r.passed, r.issues


def test_roc_validator_really_refuses_a_bad_crate(project):
    """A crate has to name a licence. Without one it breaks a rule, although the file is sound JSON."""
    pytest.importorskip("rocrate_validator")
    out = rocrate.write(project)
    doc = json.loads(out.read_text())
    for e in doc["@graph"]:
        e.pop("license", None)
    doc["@graph"] = [e for e in doc["@graph"] if "spdx.org/licenses" not in str(e.get("@id", ""))]
    out.write_text(json.dumps(doc, indent=2))
    r = rocrate.validate(project)
    assert not r.crashed, r.issues
    assert not r.passed, "roc-validator passed a crate with no licence"
    assert any("license" in i.lower() for i in r.issues), r.issues


def test_a_crash_is_reported_as_a_crash_and_never_as_a_pass(tmp_path):
    """A validator that stops with an error has said nothing about the crate. Without `crashed` the
    report would read as a bad crate."""
    r = rocrate.validate(tmp_path / "nothing-here")
    assert r.crashed and not r.passed and r.checks_run == 0
    assert r.as_dict()["crashed"] is True


# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------


def test_the_selftest_passes():
    assert rocrate.main(["--selftest"]) == 0


def test_the_emitter_is_registered_and_renders():
    from claimcheck import emit

    assert "rocrate" in emit.available()
    if emit.available()["rocrate"]:
        pytest.skip(emit.available()["rocrate"])
    text = emit.emit("rocrate", EXAMPLE)
    assert json.loads(text)["@graph"]


def test_the_example_crate_names_its_missing_licence(tmp_path):
    """The example in this repository declares no licence, and RO-Crate 1.1 requires one, so its crate
    does not pass. When the example gets a licence, this test can go."""
    pytest.importorskip("rocrate_validator")
    import shutil

    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    rocrate.write(work)
    r = rocrate.validate(work)
    assert not r.crashed and r.checks_run > 0
    assert not r.passed
    assert any("license" in i.lower() for i in r.issues), r.issues
