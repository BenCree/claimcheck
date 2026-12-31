"""Tests of `conform`, which checks the published descriptions of the data in a folder.

A description can be valid and still not lead anybody to the data, for example when the path in it is wrong. So
`conform` gives two answers, whether the description is valid and whether the data can be read with it, and it does not
call anything a pass that it has not opened.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from claimcheck import conform
from claimcheck.emit import install_hint

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"

mlc = pytest.importorskip("mlcroissant")


@pytest.fixture
def tree(tmp_path):
    """A project with a Croissant file beside its data, and a copy of that file in `results/`. Croissant is a format
    for describing a dataset. Its paths start from the folder that the file is in, so the copy points at nothing."""
    root = tmp_path / "proj"
    (root / "data").mkdir(parents=True)
    (root / "data" / "x.csv").write_text("a,b\n1,2\n3,4\n")
    doc = conform._croissant_stub(root, "data/x.csv")
    (root / "croissant.json").write_text(json.dumps(doc, indent=2))
    (root / "results").mkdir()
    shutil.copy(root / "croissant.json", root / "results" / "croissant.json")
    return root


# ---------------------------------------------------------------------------
# Two answers, kept apart
# ---------------------------------------------------------------------------


def test_a_document_that_validates_and_cannot_be_read_is_a_visible_line(tree):
    f = conform.check_one(tree / "results" / "croissant.json")
    assert f.validates == conform.PASS, "the manifest should still validate"
    assert f.reads == conform.FAIL
    assert f.status == conform.FAIL
    assert any("contentUrl" in u for u in f.unreadable), f.unreadable


def test_the_same_document_beside_its_data_reads(tree):
    """Without this, the test above would pass on a checker that calls no file readable."""
    f = conform.check_one(tree / "croissant.json")
    assert (f.validates, f.reads, f.status) == (conform.PASS, conform.PASS, conform.PASS)
    assert not f.unreadable


def test_the_sweep_counts_validated_but_unreadable_separately(tree):
    """If `conform` only checked whether a description is valid, the copy in `results/` would pass. The count of such
    files stands at the end of the report, because many people read only that."""
    rep = conform.sweep(tree)
    assert rep["validated_but_unreadable"] == 1, rep["by_status"]
    assert rep["by_status"] == {"FAIL": 1, "PASS": 1}, rep["by_status"]
    assert "VALIDATE AND CANNOT BE READ" in conform.format_report(rep)


def test_a_croissant_whose_digest_does_not_describe_the_bytes_fails_to_read(tree):
    """`mlcroissant` compares the `sha256` with the file when it reads the data, and not when it checks the
    description."""
    p = tree / "croissant.json"
    doc = json.loads(p.read_text())
    doc["distribution"][0]["sha256"] = "0" * 64
    p.write_text(json.dumps(doc))
    f = conform.check_one(p)
    assert f.validates == conform.PASS and f.reads == conform.FAIL


# ---------------------------------------------------------------------------
# A check that has looked at nothing is no pass
# ---------------------------------------------------------------------------


def test_a_readback_that_dereferenced_nothing_is_unknown(tmp_path):
    """The only data file of this crate is on another server, and `conform` does not fetch it. There is nothing to
    complain about, but nothing has been looked at either."""
    crate = tmp_path / "ro-crate-metadata.json"
    crate.write_text(
        json.dumps(
            {
                "@context": "https://w3id.org/ro/crate/1.1/context",
                "@graph": [
                    {
                        "@id": "ro-crate-metadata.json",
                        "@type": "CreativeWork",
                        "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
                        "about": {"@id": "./"},
                    },
                    {"@id": "./", "@type": "Dataset"},
                    {"@id": "https://example.org/remote.csv", "@type": "File"},
                ],
            }
        )
    )
    f = conform.check_one(crate)
    assert not f.unreadable
    assert f.reads == conform.UNKNOWN, "an empty complaint list over zero dereferences was reported as a pass"
    assert "nothing local was opened" in f.detail


def test_a_reads_pass_says_how_many_files_it_opened(tree):
    f = conform.check_one(tree / "croissant.json")
    assert f.reads == conform.PASS
    assert "record set(s) read" in f.detail


# ---------------------------------------------------------------------------
# `UNKNOWN` is no pass, and a crash is no `FAIL`
# ---------------------------------------------------------------------------


def test_a_file_that_will_not_parse_is_counted_not_skipped(tmp_path):
    """A description that is cut off in the middle is one that somebody has to be told about. If it were skipped, the
    report would say that the folder has no descriptions."""
    (tmp_path / "broken.json").write_text('{"recordSet": [')
    f = conform.check_one(tmp_path / "broken.json")
    assert f.status == conform.UNKNOWN
    assert "will not parse" in f.detail
    rep = conform.sweep(tmp_path)
    assert rep["metadata_documents"] == 1, rep


def test_ordinary_json_is_skipped_and_says_so(tmp_path):
    (tmp_path / "config.json").write_text('{"threads": 4}')
    f = conform.check_one(tmp_path / "config.json")
    assert f.status == conform.SKIP
    rep = conform.sweep(tmp_path)
    assert rep["metadata_documents"] == 0 and rep["skipped_not_metadata"] == 1
    assert "not a metadata document" in conform.format_report(rep)


def test_an_empty_sweep_does_not_report_health(tmp_path):
    """A line with "0 documents" would read as if all were well."""
    rep = conform.sweep(tmp_path / "nothing")
    assert "NOTHING WAS EXAMINED" in conform.format_report(rep)


def test_one_unreadable_file_does_not_end_the_sweep(tmp_path):
    """Python refuses to read a whole number with more than 4,300 digits. The other file has to be looked at all the
    same."""
    (tmp_path / "huge.json").write_text("1" + "0" * 5000)
    (tmp_path / "config.json").write_text('{"threads": 4}')
    rep = conform.sweep(tmp_path)
    assert rep["files_seen"] == 2


def test_a_named_file_is_always_a_candidate(tree):
    """Searching for files below a file finds nothing, and the report would then say nothing about the one file that
    somebody asked about."""
    rep = conform.sweep(tree / "croissant.json")
    assert rep["target"] == "file" and rep["metadata_documents"] == 1


def test_a_validator_crash_is_unknown_and_not_fail(tmp_path, monkeypatch):
    """`mlcroissant` 1.1 breaks down with this `KeyError` when the `@context` has no `@language`. `FAIL` would send the
    reader to look for a mistake in the description, although no check has finished."""
    p = tmp_path / "croissant.json"
    p.write_text(json.dumps({"conformsTo": "http://mlcommons.org/croissant/1.1", "recordSet": []}))

    class Boom:
        def __init__(self, *a, **k):
            raise KeyError("@language")

    monkeypatch.setattr(mlc, "Dataset", Boom)
    f = conform.check_one(p)
    assert f.status == conform.UNKNOWN, (f.status, f.detail)
    assert "did not reach a verdict" in f.detail
    assert "UNKNOWN is not a pass" in conform.format_report(conform.sweep(p))


@pytest.mark.parametrize(
    "missing, extra",
    [("mlcroissant", "conform"), ("rdflib", "graph"), ("pyshacl", "psdi"), ("rocrate_validator", "rocrate")],
)
def test_the_report_says_in_full_how_to_install_a_missing_checker(missing, extra, tmp_path, monkeypatch):
    (tmp_path / "a.json").write_text('{"conformsTo": "http://mlcommons.org/croissant/1.1"}')
    (tmp_path / "b.ttl").write_text("# http://www.w3.org/ns/dcat# metadata.psdi.ac.uk\n")
    (tmp_path / "ro-crate-metadata.json").write_text('{"@graph": [{"@id": "ro-crate-metadata.json"}]}')
    if missing == "rdflib":
        # `dcat` may be loaded already, and has to be imported again to miss it.
        monkeypatch.delitem(sys.modules, "claimcheck.dcat", raising=False)
        monkeypatch.delattr("claimcheck.dcat", raising=False)
    monkeypatch.setitem(sys.modules, missing, None)
    assert install_hint(extra) in conform.format_report(conform.sweep(tmp_path))


# ---------------------------------------------------------------------------
# A description is known by what is in it, not by its name
# ---------------------------------------------------------------------------


def test_a_manifest_is_found_whatever_it_is_called(tree):
    odd = tree / "metadata-for-people.jsonld"
    shutil.copy(tree / "croissant.json", odd)
    kind, version = conform.classify(odd)
    assert kind == conform.CROISSANT and version == "1.1"


def test_a_crate_is_recognised_by_its_descriptor(tmp_path):
    (tmp_path / "anything.json").write_text(
        json.dumps(
            {"@graph": [{"@id": "ro-crate-metadata.json", "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"}}]}
        )
    )
    assert conform.classify(tmp_path / "anything.json") == ("ro-crate", "1.1")


def test_the_version_is_found_in_a_list_of_standards(tmp_path):
    """Croissant RAI is an addition to Croissant with a version of its own, and a file can follow both."""
    base = "http://mlcommons.org/croissant/"
    for both in ([base + "1.1", base + "RAI/1.0"], [{"@id": base + "RAI/1.0"}, {"@id": base + "1.1"}]):
        (tmp_path / "x.json").write_text(json.dumps({"conformsTo": both}))
        assert conform.classify(tmp_path / "x.json") == ("croissant", "1.1")


def test_without_roc_validator_the_report_says_how_to_install_it(tmp_path, monkeypatch):
    """The files of the crate are compared all the same, because that needs no extra package."""
    monkeypatch.setitem(sys.modules, "rocrate_validator", None)
    (tmp_path / "x.csv").write_text("a\n1\n")
    crate = tmp_path / "ro-crate-metadata.json"
    crate.write_text(json.dumps({"@graph": [{"@id": crate.name}, {"@id": "x.csv", "@type": "File"}]}))
    f = conform.check_one(crate)
    assert (f.validates, f.reads) == (conform.UNKNOWN, conform.PASS)
    assert "pip install" in f.issues[0]


def test_a_folder_that_is_not_there_is_a_mistake_and_not_a_clean_result(tmp_path, capsys):
    assert conform.main([str(tmp_path / "typo")]) == 2
    assert "there is no" in capsys.readouterr().err


def test_turtle_without_dcat_is_not_a_catalogue_record(tmp_path):
    (tmp_path / "claims.ttl").write_text("@prefix ex: <https://example.org/> .\nex:a ex:b ex:c .\n")
    assert conform.classify(tmp_path / "claims.ttl")[0] == conform.NOTHING


# ---------------------------------------------------------------------------
# DCAT, a format for the entries of a data catalogue. A profile is a stricter set of rules, and it is checked only when
# the entry names one.
# ---------------------------------------------------------------------------


@pytest.fixture
def published(tmp_path):
    """The example, with its DCAT entry written here. Git does not keep the results of the example, so a test that
    reads them would pass only where somebody has run the workflow."""
    pytest.importorskip("rdflib")
    from claimcheck import dcat

    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work, ignore=shutil.ignore_patterns("results", ".snakemake", ".tests"))
    (work / "results").mkdir()
    (work / "results" / "dcat.ttl").write_text(dcat.render(work))
    return work


def test_plain_dcat_is_not_accused_of_failing_a_profile_it_never_claimed(published):
    """PSDI is a catalogue with rules of its own. A plain entry does not say that it follows them, so it cannot break
    them, and the answer is `UNKNOWN` with the reason."""
    f = conform.check_one(published / "results" / "dcat.ttl")
    assert f.validates == conform.UNKNOWN
    assert "no official rules" in f.detail
    assert f.declared_version == "plain"


def test_a_psdi_record_is_checked_against_psdi(tmp_path):
    pytest.importorskip("pyshacl")
    from claimcheck import psdi

    p = tmp_path / "psdi.ttl"
    p.write_text(psdi.render(EXAMPLE))
    f = conform.check_one(p)
    assert f.declared_version == "psdi"
    assert "PSDI shapes @" in f.detail


def test_the_shipped_dcat_record_now_resolves_from_where_it_sits(published):
    """The entry is in `results/`, and its paths have to start from there. Whoever has only this file has no other
    place to start from."""
    from claimcheck import dcat

    complaints, n = dcat.readback(published / "results" / "dcat.ttl")
    assert n == 2, "nothing was dereferenced, so this test checks nothing"
    assert not complaints, complaints


def test_dcat_download_url_follows_the_output_directory(tmp_path):
    """The same project written to two places needs two different paths. A fixed `../` would pass the test above and be
    wrong at the top of the project."""
    pytest.importorskip("rdflib")
    from claimcheck import dcat

    shutil.copytree(EXAMPLE, tmp_path / "e")
    root = tmp_path / "e"

    at_root = dcat.render(root, out_dir=root)
    in_results = dcat.render(root, out_dir=root / "results")
    assert at_root != in_results, "the destination must change the bytes, or the path is not relative to it"
    assert 'downloadURL "data/' in at_root, at_root[:400]
    assert 'downloadURL "../data/' in in_results, in_results[:400]


def test_a_dcat_record_beside_its_data_reads(tmp_path):
    """An entry at the top of the project. `out_dir` says where it will be, because its paths start from there."""
    pytest.importorskip("rdflib")
    from claimcheck import dcat

    shutil.copytree(EXAMPLE, tmp_path / "e")
    out = tmp_path / "e" / "dcat.ttl"
    out.write_text(dcat.render(tmp_path / "e", out_dir=out.parent))
    complaints, n = dcat.readback(out)
    assert n == 2 and not complaints, complaints


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def test_the_selftest_passes():
    assert conform.main(["--selftest"]) == 0


def test_the_command_exits_non_zero_when_something_is_wrong(tree, capsys):
    assert conform.main([str(tree)]) == 1
    assert conform.main([str(tree / "croissant.json")]) == 0
    capsys.readouterr()


def test_the_json_report_carries_both_verdicts(tree, capsys):
    conform.main(["--json", str(tree)])
    rep = json.loads(capsys.readouterr().out)
    assert {"validates", "reads"} <= set(rep["findings"][0])
