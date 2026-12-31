"""The two ways to extend claimcheck: a new statistic and a new output format.

Both are chosen by name. The statistic that a claim names has to be the one that is computed, and a format from another
package has to work without a change here.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from claimcheck import emit
from claimcheck.exceptions import ProjectError
from claimcheck.relate import ESTIMATORS, check, pearson, spearman

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_the_declared_estimator_is_the_one_that_runs(tmp_path):
    """If the name were ignored, both runs would give the same number."""
    work = tmp_path / "e"
    shutil.copytree(EXAMPLE, work)
    ctx = work / "context.toml"
    original = ctx.read_text()

    p = check(work)["relationships"][0]["estimate"]
    ctx.write_text(original.replace('method = "pearson"', 'method = "spearman"'))
    s = check(work)["relationships"][0]["estimate"]
    assert p != s, "the estimator was declared and ignored"
    assert abs(p - s) > 0.01, (p, s)


def test_an_unknown_estimator_is_refused_with_the_list(tmp_path):
    work = tmp_path / "e"
    shutil.copytree(EXAMPLE, work)
    ctx = work / "context.toml"
    ctx.write_text(ctx.read_text().replace('method = "pearson"', 'method = "somers_d"'))  # no method has this name
    got = check(work)["relationships"][0]
    assert got["verdict"] == "unverifiable"
    assert "unknown method 'somers_d'" in got["why"]
    from claimcheck.relate import ESTIMATORS

    # The message lists every method that there is.
    assert all(name in got["why"] for name in ESTIMATORS), "say what IS available"


def test_a_method_that_does_not_implement_the_declared_kind_is_refused(tmp_path):
    """A claim that calls itself a difference must not be judged by a correlation."""
    work = tmp_path / "e"
    shutil.copytree(EXAMPLE, work)
    ctx = work / "context.toml"
    ctx.write_text(ctx.read_text().replace('kind = "correlation"', 'kind = "difference"', 1))
    got = check(work)["relationships"][0]
    assert got["verdict"] == "unverifiable"
    assert "computes a correlation" in got["why"]


def test_spearman_is_pearson_on_ranks_and_handles_ties():
    """Spearman is 1 for every curve that only rises, Pearson only for a straight line. Equal values share the average
    of their ranks, because any order between them would be made up."""
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [1.0, 4.0, 9.0, 16.0, 25.0]  # always rising, but no straight line
    assert spearman(xs, ys) == pytest.approx(1.0)
    assert pearson(xs, ys) < 0.99
    tied = spearman([1.0, 1.0, 2.0], [5.0, 5.0, 9.0])
    assert tied is not None and tied == pytest.approx(1.0)


def test_every_estimator_declares_the_kind_it_implements():
    for name, (fn, kind) in ESTIMATORS.items():
        assert callable(fn) and isinstance(kind, str) and kind, name


# ---------------------------------------------------------------------------
# Output formats
# ---------------------------------------------------------------------------


@pytest.fixture
def without_rdflib(monkeypatch):
    """Only rdflib is hidden, so what a test sees is the sentence that claimcheck itself writes."""
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "rdflib" else find_spec(name, *a)
    )


def test_listing_formats_works_even_when_one_is_uninstalled(without_rdflib):
    """Somebody who has not installed everything needs this list most. Croissant can always be used, because it needs
    no other package."""
    got = emit.available()
    assert got["croissant"] is None, "croissant needs nothing"
    assert "needs the 'graph' extra" in got["graph"] and "needs the 'graph' extra" in got["dcat"]


@pytest.fixture(scope="module")
def judged(tmp_path_factory):
    """The example with its verdicts and its Croissant file, which some of the formats are made from."""
    from claimcheck import croissant, relate

    work = tmp_path_factory.mktemp("judged") / "example"
    shutil.copytree(EXAMPLE, work)
    assert relate.main([str(work)]) == 0
    assert croissant.main([str(work)]) == 0
    return work


@pytest.mark.parametrize("name", emit._BUILTIN)
def test_every_builtin_format_renders_text(judged, name):
    if why := emit.available()[name]:
        pytest.skip(f"{name}: {why}")
    text = emit.emit(name, judged)
    assert isinstance(text, str) and text.strip()


def test_an_unknown_format_is_refused_with_the_list():
    with pytest.raises(emit.EmitError, match="no format named 'parquet'"):
        emit.emit("parquet", EXAMPLE)


def test_a_missing_extra_is_a_sentence_not_a_traceback(without_rdflib):
    """Somebody who asks for `graph` without rdflib is told what to install. That is not claimcheck with an extra: pip
    would put its own copy over the one that conda has installed."""
    with pytest.raises(emit.EmitError) as refused:
        emit.get("graph")
    assert str(refused.value) == "the 'graph' format needs the 'graph' extra — pip install rdflib"


#: `pip install NAME` as people write it, without `@ <address>` after the name. pip then takes the project of that name
#: from PyPI. For claimcheck that is another one, and pyclaimcheck is not there. The command is not written out here,
#: because the test below reads this file too.
_BARE = re.compile(
    r"""\b(?:pip3?|pipx|uv)\s+(?:pip\s+)?(?:install|add)\b[^\n;|&#`,()]*?[\s'"]"""
    r"""(?:py)?claimcheck(?![\w./-])(?!(?:\[[^\]]*\])?\s*@)"""
)

#: The same in a conda environment or a requirements file, where the name stands on a line of its own.
_BARE_LINE = re.compile(r"""^\s*(?:-\s+)?["']?(?:py)?claimcheck\s*(?:\[[^\]]*\])?\s*(?:[=<>~!;#].*)?["']?\s*$""", re.M)


def _bare_forms(name: str, text: str) -> list[str]:
    patterns = [_BARE, _BARE_LINE] if name.endswith((".yml", ".yaml", ".txt")) else [_BARE]
    return [m.group().strip() for p in patterns for m in p.finditer(text)]


@pytest.mark.parametrize(
    "name, line, bare",
    [
        ("a.md", "pip install NAME", True),
        ("a.md", "pip install 'NAME[graph]'   # + rdflib", True),
        ("a.md", "python -m pip install -U NAME==0.1.0", True),
        ("a.md", 'uv pip install "NAME[psdi,rocrate]"', True),
        ("a.py", "f\"pip install 'NAME[{extra}]'\"", True),
        ("a.yml", "  - pip:\n      - NAME\n", True),
        ("a.txt", "NAME[graph]>=0.1", True),
        ("a.md", 'pip install "NAME[graph] @ git+https://github.com/BenCree/NAME"', False),
        ("a.md", "pip install git+https://github.com/BenCree/NAME", False),
        ("a.md", 'pip install -e ".[dev]" && NAME --list', False),
        ("a.md", "NAME <format> <project-dir>     # same command, after pip install", False),
        ("a.yml", "name: NAME\ndependencies:\n  - pip:\n      - NAME @ git+https://github.com/BenCree/NAME\n", False),
    ],
)
def test_the_bare_install_form_is_recognised(name, line, bare):
    for package in ("claimcheck", "pyclaimcheck"):
        assert bool(_bare_forms(name, line.replace("NAME", package))) is bare


def test_nobody_is_told_to_install_the_other_claimcheck():
    """On PyPI the name claimcheck belongs to another project, and pyclaimcheck to nobody yet. Every file in git is
    read, also notebooks and environment files."""
    if not (REPO / ".git").exists() or shutil.which("git") is None:
        pytest.skip("not a git checkout, so there is no list of tracked files")
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    assert "README.md" in tracked, "the list is wrong, so an empty answer would mean nothing"
    told = [
        f"{name}: {form}"
        for name in tracked
        if (REPO / name).is_file()
        for form in _bare_forms(name, (REPO / name).read_text(errors="ignore"))
    ]
    assert not told, told


def test_a_third_party_emitter_is_discovered(tmp_path, monkeypatch):
    """A format of another package is listed and used like our own. The folder here looks like an installed package
    that registers one, as CONTRIBUTING.md describes it."""
    (tmp_path / "their_format.py").write_text("def render(root):\n    return 'x'\n")
    info = tmp_path / "their_format-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: their-format\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[claimcheck.emitters]\nparquet = their_format:render\n")
    monkeypatch.syspath_prepend(tmp_path)
    assert emit.available()["parquet"] is None
    assert emit.emit("parquet", EXAMPLE) == "x"


def test_a_format_that_cannot_be_imported_does_not_stop_the_others(monkeypatch, capsys):
    """The list names the reason beside the broken format, and all other formats still work."""
    broken = importlib.metadata.EntryPoint("parquet", "no_such_package:render", emit.ENTRY_POINT_GROUP)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [broken])
    assert emit.main(["--list"]) == 0
    assert "No module named 'no_such_package'" in capsys.readouterr().out
    assert emit.emit("croissant", EXAMPLE)
    with pytest.raises(emit.EmitError, match="no_such_package"):
        emit.get("parquet")


def _project(root: Path, about: str, *files: str) -> Path:
    """A project with one computed dataset. `about` goes under `[project]`."""
    for rel in files:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("a\n1\n")
    (root / "context.toml").write_text(
        f'[project]\n{about}\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = {list(files)}\n'
        '[[variables]]\ndataset = "d"\nname = "a"\nunit = "1"\n'
    )
    return root


@pytest.mark.parametrize("name", ["croissant", "dcat"])
def test_the_links_fit_the_folder_that_the_file_is_written_to(name, tmp_path):
    pytest.importorskip("rdflib")
    root = _project(tmp_path, 'name = "p"', "data/x.csv")
    for out, link in (("results/deep/a.out", '"../../data/x.csv"'), ("b.out", '"data/x.csv"')):
        assert emit.main([name, str(root), str(root / out)]) == 0
        assert link in (root / out).read_text()


@pytest.mark.parametrize("name", ["dcat", "psdi"])
def test_a_space_in_a_name_or_a_path_gives_a_valid_record(name, tmp_path):
    pytest.importorskip("pyshacl")
    from rdflib import Graph

    text = emit.emit(name, _project(tmp_path, 'name = "my project"', "data/my x.csv"))
    addresses = {str(s) for s in Graph().parse(data=text, format="turtle").subjects()}
    assert any(a.endswith("dataset/my%20project") for a in addresses), addresses
    assert any(a.endswith("distribution/data_my%20x.csv") for a in addresses), addresses


@pytest.mark.parametrize("name", ["dcat", "psdi"])
@pytest.mark.parametrize(
    "written, address",
    [
        ("CC-BY-4.0", "https://spdx.org/licenses/CC-BY-4.0"),
        ("https://spdx.org/licenses/MIT.html", "https://spdx.org/licenses/MIT.html"),
    ],
)
def test_a_licence_becomes_a_web_address(name, written, address, tmp_path):
    """A reader takes a short name inside `<>` for a file on its own disk."""
    pytest.importorskip("pyshacl")
    text = emit.emit(name, _project(tmp_path, f'name = "p"\nlicense = "{written}"', "data/x.csv"))
    assert f"license <{address}>" in text


@pytest.mark.parametrize("written", ["proprietary", "unknown", "CC-BY", "LICENSE.txt"])
def test_no_address_is_made_up_for_a_licence_that_spdx_does_not_know(written, tmp_path):
    """The page behind such an address would not exist. `dcat` can say it as text. `psdi` cannot, so it asks for more."""
    pytest.importorskip("pyshacl")
    root = _project(tmp_path, f'name = "p"\nlicense = "{written}"', "data/x.csv")
    assert f'dct:license "{written}"' in emit.emit("dcat", root)
    with pytest.raises(ProjectError, match="a short name with its version"):
        emit.emit("psdi", root)


@pytest.mark.parametrize("name", ["croissant", "dcat", "psdi", "graph", "jobs"])
@pytest.mark.parametrize("about", ["", 'name = ""'])
def test_a_project_without_a_name_is_refused(name, about, tmp_path):
    """The name is what keeps the addresses of two projects apart."""
    pytest.importorskip("pyshacl")
    root = _project(tmp_path, f'{about}\n[jobs]\nrecords = "jobs.jsonl"', "data/x.csv")
    (root / "jobs.jsonl").write_text('{"id": "1", "question": "q", "check": "c", "verdict": "refuted"}\n')
    (root / "results").mkdir()
    (root / "results/claims.json").write_text('{"relationships": []}')
    (root / "results/croissant.json").write_text("{}")
    with pytest.raises(ProjectError, match="has no `name` under"):
        emit.emit(name, root)


@pytest.mark.parametrize("name", ["dcat", "psdi", "jobs"])
def test_two_projects_in_one_store_share_no_file_and_no_job(name, tmp_path):
    """A catalogue holds the records of many projects. Here both have a `data/x.csv` with other data in it, a job 1
    and a publisher, and nothing in the store may get two sizes, two digests or two names."""
    pytest.importorskip("pyshacl")
    from rdflib import Graph

    store = Graph()
    for project in ("one", "two"):
        about = f'name = "{project}"\npublisher = "Lab {project}"\n[jobs]\nrecords = "jobs.jsonl"'
        root = _project(tmp_path / project, about, "data/x.csv")
        (root / "data/x.csv").write_text("a\n1\n" + "2\n" * (project == "two"))
        (root / "jobs.jsonl").write_text(
            f'{{"id": "1", "question": "why {project}?", "check": "c {project}", "verdict": "refuted", '
            '"generated": ["data/x.csv"]}\n'
        )
        store.parse(data=emit.emit(name, root), format="turtle")
    single = ("byteSize", "checksumValue", "foaf/0.1/name", "title", "description", "wasGeneratedBy")
    seen = 0
    for subject, verb in set(store.subject_predicates()):
        if str(verb).endswith(single):
            seen += 1
            assert len(set(store.objects(subject, verb))) == 1, f"{subject} has two of {verb}"
    assert seen >= 4


@pytest.mark.parametrize("name", ["croissant", "dcat", "psdi"])
def test_two_files_that_would_share_an_address_are_refused(name, tmp_path):
    pytest.importorskip("pyshacl")
    with pytest.raises(ProjectError, match=r"'data/x.csv' and 'data_x.csv'"):
        emit.emit(name, _project(tmp_path, 'name = "p"', "data/x.csv", "data_x.csv"))


# ---------------------------------------------------------------------------
# DCAT, a format for the entries of a data catalogue
# ---------------------------------------------------------------------------


def test_dcat_puts_the_digest_in_the_standard_checksum_slot():
    """The digest goes to `spdx:checksum`, the standard place for it, so a catalogue that knows nothing about
    claimcheck can read it."""
    pytest.importorskip("rdflib")
    from rdflib import Graph

    g = Graph().parse(data=emit.emit("dcat", EXAMPLE), format="turtle")
    rows = list(
        g.query("""
        PREFIX spdx: <http://spdx.org/rdf/terms#>
        PREFIX dcat: <http://www.w3.org/ns/dcat#>
        SELECT ?dist ?v WHERE {
          ?dist a dcat:Distribution ; spdx:checksum ?c .
          ?c spdx:algorithm spdx:checksumAlgorithm_sha256 ; spdx:checksumValue ?v }""")
    )
    assert len(rows) == 2, "both files need a checksum"
    assert all(len(str(r[1])) == 64 for r in rows)


def test_dcat_records_a_manual_import_in_dct_provenance():
    """`dct:provenance` is a standard term, so every catalogue can show where a file came from that somebody brought in
    by hand."""
    pytest.importorskip("rdflib")
    from rdflib import Graph

    g = Graph().parse(data=emit.emit("dcat", EXAMPLE), format="turtle")
    prov = [str(o) for o in g.objects(None, __import__("rdflib").namespace.DCTERMS.provenance)]
    assert any("Manually imported" in p for p in prov), prov
    # Of the computed file it says only that. The example has no rule that makes it, so naming one would be wrong.
    assert any(p.startswith("Computed") and "rule" not in p for p in prov), prov


def test_dcat_does_not_invent_standard_terms_for_units_or_claims():
    """DCAT has no word for a unit or a refuted claim. A made-up `dcat:refuted` would look like part of the standard,
    so such words stay in our own namespace."""
    pytest.importorskip("rdflib")
    from rdflib import Graph

    text = emit.emit("dcat", EXAMPLE)
    g = Graph().parse(data=text, format="turtle")
    dcat_terms = {str(p) for p in g.predicates() if str(p).startswith("http://www.w3.org/ns/dcat#")}
    for invented in ("refuted", "unit", "claim", "verdict"):
        assert not any(invented in t.lower() for t in dcat_terms), t_bad(invented)
    assert "cc:claimsRefuted" in text, "ours, clearly ours"


def t_bad(term: str) -> str:
    return f"a dcat: term containing {term!r} was minted; DCAT defines no such thing"
