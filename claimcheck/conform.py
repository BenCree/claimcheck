"""Find the metadata files in a folder, check them with the official tools, and see if they lead to the data.

    python -m claimcheck.conform <folder or file>
    python -m claimcheck.conform --json <folder>
    python -m claimcheck.conform --selftest          # show that the check can fail

It knows Croissant, RO-Crate and DCAT, whoever wrote the files. `mlcroissant` checks the first, and `roc-validator` the
second, which needs the network. DCAT itself has no official rules that a program could check. PSDI has some, so only a
record that was written for PSDI is held against rules.

Every file gets two answers. `validates` says whether the tool accepts it. `reads` says whether somebody who has the
file gets the data with it. They stay apart, because a file can be right in every detail and still give a path to the
data that leads nowhere. Together they make one of four words:

    PASS       both answers are good
    FAIL       one of them is bad
    UNKNOWN    an answer is missing: the file cannot be read, a tool is not installed or broke, or there are no rules
               for this file or no data beside it to look for
    SKIP       the file is not metadata

UNKNOWN is counted on its own and is not a pass. It is not a FAIL either: a tool that breaks says nothing about the
file. The exit status is 1 if anything is FAIL or UNKNOWN. Otherwise it is 0, also if there was no file to check. It
is 2 if there is no such folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claimcheck._croissant_context import CONTEXT
from claimcheck._io import command
from claimcheck.croissant import sha256
from claimcheck.emit import install_hint
from claimcheck.exceptions import ProjectError, Unreadable

__all__ = [
    "CANDIDATE_SUFFIXES",
    "CROISSANT",
    "DCAT",
    "FAIL",
    "NOTHING",
    "PASS",
    "ROCRATE",
    "SKIP",
    "UNKNOWN",
    "Finding",
    "Unreadable",
    "check_one",
    "classify",
    "format_report",
    "sweep",
]

PASS, FAIL, UNKNOWN, SKIP = "PASS", "FAIL", "UNKNOWN", "SKIP"

#: The kinds of file. The last one stands for everything that is not metadata, or that cannot be made out.
CROISSANT, ROCRATE, DCAT, NOTHING = "croissant", "ro-crate", "dcat", "?"

#: The endings of the files that are opened in a folder. Croissant is JSON-LD, so it can also be called `.jsonld`.
CANDIDATE_SUFFIXES = (".json", ".jsonld", ".ttl")


@dataclass
class Finding:
    """What was found out about one file."""

    path: str
    kind: str
    #: The version of the standard that the file says it follows. For DCAT it is `psdi` or `plain`.
    declared_version: str
    #: The two answers that the text at the top of this file explains.
    validates: str = UNKNOWN
    reads: str = UNKNOWN
    #: How the answers came about.
    detail: str = ""
    #: What the tool does not like about the file.
    issues: list[str] = field(default_factory=list)
    #: Why the data cannot be read with it.
    unreadable: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        """The two answers in one word. A FAIL counts before an UNKNOWN, and an UNKNOWN before a PASS."""
        # A file that is cut off in the middle also has the kind `?`, and somebody has to hear about that one. So the
        # kind does not make a file SKIP. Only `check_one` does, when it has read the file.
        if SKIP in (self.validates, self.reads):
            return SKIP
        if FAIL in (self.validates, self.reads):
            return FAIL
        if UNKNOWN in (self.validates, self.reads):
            return UNKNOWN
        return PASS

    def as_dict(self) -> dict[str, Any]:
        """The finding as `--json` prints it, with at most 10 complaints of each kind."""
        return {
            "path": self.path,
            "kind": self.kind,
            "declared_version": self.declared_version,
            "status": self.status,
            "validates": self.validates,
            "reads": self.reads,
            "detail": self.detail,
            "issues": self.issues[:10],
            "unreadable": self.unreadable[:10],
        }


def _load_json(p: Path) -> Any:
    """The content of a JSON file. If it cannot be read, that is an error, and not a file without metadata."""
    # `json` also gives up on a number with more than 4300 digits (ValueError) and on very deep nesting.
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError, RecursionError, UnicodeDecodeError) as e:
        raise Unreadable(f"{type(e).__name__}: {e}"[:160]) from None


def _conforms_to(value: Any) -> list[str]:
    """The addresses under a `conformsTo`, which holds one or a list of them, each alone or as an `@id`."""
    entries = value if isinstance(value, list) else [value]
    return [str(e.get("@id", "") if isinstance(e, dict) else e or "") for e in entries]


def _version(addresses: list[str]) -> str:
    """The version in the first address, which is the last part of it."""
    return addresses[0].rstrip("/").rsplit("/", 1)[-1] if addresses else ""


def classify(p: Path) -> tuple[str, str]:
    """What kind of metadata is in a file, and which version of its standard it says it follows.

    Only the content counts. The name decides no more than how to read it: as Turtle if it ends in `.ttl`, and
    otherwise as JSON.

    Returns
    -------
    tuple
        `CROISSANT`, `ROCRATE`, `DCAT` or `NOTHING`, and the version, which is empty if there is none. A Croissant file
        without one gets `(undeclared)`, and one in the expanded form `(expanded)`.

    Raises
    ------
    Unreadable
        If the file cannot be read.
    """
    if p.suffix.lower() == ".ttl":
        try:
            text = p.read_text(errors="replace")
        except OSError as e:
            raise Unreadable(f"{type(e).__name__}: {e}"[:160]) from None
        # Every DCAT record has the address of DCAT's terms in it. Looking for that needs no RDF library.
        if "http://www.w3.org/ns/dcat#" in text:
            return DCAT, ""
        return NOTHING, ""

    d = _load_json(p)
    if isinstance(d, list):
        # JSON-LD can also be a list, where every key is written out as a web address (its expanded form).
        for node in d:
            if isinstance(node, dict) and any("mlcommons.org/croissant" in str(v) for v in node.values()):
                return CROISSANT, "(expanded)"
        return NOTHING, ""
    if not isinstance(d, dict):
        return NOTHING, ""
    # Every RO-Crate has an entry about its own metadata file, and that one gives the version.
    graph = d.get("@graph")
    if isinstance(graph, list):
        for node in graph:
            if isinstance(node, dict) and node.get("@id") == "ro-crate-metadata.json":
                return ROCRATE, _version(_conforms_to(node.get("conformsTo")))
    # A Croissant file says which version it follows. If it does not, its tables still give it away.
    croissant = [
        a for a in _conforms_to(d.get("dct:conformsTo") or d.get("conformsTo")) if "mlcommons.org/croissant" in a
    ]
    if croissant:
        # Croissant RAI is an addition to the standard, with a version of its own.
        return CROISSANT, _version([a for a in croissant if "/RAI/" not in a] or croissant)
    if "recordSet" in d or "cr:recordSet" in d:
        return CROISSANT, "(undeclared)"
    return NOTHING, ""


def _check_croissant(p: Path) -> Finding:
    """Check a Croissant file with `mlcroissant`, and read the first row of every table with it."""
    f = Finding(str(p), CROISSANT, "", detail="mlcroissant")
    try:
        import mlcroissant as mlc
    except ImportError:
        f.detail = "mlcroissant is not installed — no verdict reached. " + install_hint("conform")
        return f
    try:
        ds = mlc.Dataset(jsonld=str(p))
    except Exception as e:
        # A ValidationError means that `mlcroissant` does not accept the file. With any other error it broke, for
        # example on a file without `@language`, and then there is no answer.
        msg = f"{type(e).__name__}: {e}"[:300]
        if "ValidationError" in type(e).__name__:
            f.validates, f.detail = FAIL, "mlcroissant refused the manifest"
            f.issues = [msg]
        else:
            f.detail = f"mlcroissant did not reach a verdict — {msg}"
        return f
    f.validates = PASS

    # The file is accepted. Now see whether any data comes out.
    sets = list(ds.metadata.record_sets)
    if not sets:
        f.reads = FAIL
        f.unreadable = [
            "the manifest validates and declares no recordSet, so there is nothing in it for a consumer to load"
        ]
        return f
    try:
        empty = [rs.id for rs in sets if not next(iter(ds.records(record_set=rs.id)), None)]
    except Exception as e:
        f.reads = FAIL
        f.unreadable = [
            f"the manifest validates and a consumer cannot read it — {type(e).__name__}: {e}"[:300],
            "check contentUrl is relative to the JSON-LD, not the project root",
        ]
        return f
    if empty:
        f.reads = FAIL
        f.unreadable = [f"record set {rid!r} validates and yields no rows" for rid in empty]
        return f
    f.reads = PASS
    f.detail = f"mlcroissant, {len(sets)} record set(s) read"
    return f


def _check_rocrate(p: Path) -> Finding:
    """Check a crate with `roc-validator`, and compare the files that it names with those in the folder."""
    f = Finding(str(p), ROCRATE, "", detail="roc-validator")
    from claimcheck import rocrate

    # The crate is the whole folder, and not only this file.
    r = rocrate.validate(p.parent)
    f.issues = r.issues[:10]
    if r.crashed:
        f.detail = "roc-validator reached no verdict"
    else:
        f.validates = PASS if r.passed else FAIL
        f.detail = f"roc-validator, {r.checks_run} checks"
    f.unreadable, n = rocrate.readable(p)
    f.reads = _verdict(f, f.unreadable, n, "every entity in this crate is a remote URI, so nothing local was opened")
    return f


def _verdict(f: Finding, complaints: list[str], dereferenced: int, why: str) -> str:
    """The answer for `reads`: FAIL with a complaint, UNKNOWN if no file was looked for, and otherwise PASS.

    Without a complaint, `f.detail` also gets a sentence about how many files that were, or why there was none.
    """
    if complaints:
        return FAIL
    if not dereferenced:
        f.detail = f"{f.detail}; not read — {why}".lstrip("; ")
        return UNKNOWN
    f.detail = f"{f.detail}; {dereferenced} file(s) really opened".lstrip("; ")
    return PASS


#: What gives away a DCAT record that was written for PSDI. Only those are checked against PSDI's rules. Any other
#: would break rules that its author never said it follows.
_PSDI_MARKERS = ("metadata.psdi.ac.uk", "psdiDcatExt")


def _check_dcat(p: Path) -> Finding:
    """Check a DCAT record against PSDI's rules if it was written for PSDI, and look for the files that it names."""
    # Do not import an RDF library in this module, because it also has to run where there is none. `dcat` and `psdi`
    # read the record for it.
    f = Finding(str(p), DCAT, "plain", detail="")
    try:
        from claimcheck import dcat
    except ImportError as e:
        f.detail = f"rdflib is not installed ({e}). {install_hint('graph')}"
        return f

    text = p.read_text(errors="replace")
    if any(m in text for m in _PSDI_MARKERS):
        f.declared_version = "psdi"
        from claimcheck import psdi

        r = psdi.check_file(p)
        if r.crashed:
            f.detail = "pyshacl reached no verdict"
            f.issues = [r.detail]
        else:
            f.validates = PASS if r.passed else FAIL
            f.detail = f"PSDI shapes @{r.shapes_commit or 'unpinned'}, {len(r.exempt_violations)} exempt"
            f.issues = r.real_violations[:10]
    else:
        # There are no official rules for this record. Nobody has accepted it, so `validates` stays UNKNOWN.
        f.detail = "plain DCAT has no official rules to check against. `claimcheck.emit psdi` writes one that has"
    # Something that is not even Turtle is wrong, whichever rules it follows.
    f.unreadable, n = dcat.readback(p)
    if any("will not parse" in u for u in f.unreadable):
        f.validates = FAIL

    f.reads = _verdict(f, f.unreadable, n, "every dcat:downloadURL here is an absolute IRI, so nothing was fetched")
    return f


#: The function that checks each kind of file.
_CHECKERS = {CROISSANT: _check_croissant, ROCRATE: _check_rocrate, DCAT: _check_dcat}


def check_one(p: Path) -> Finding:
    """Find out what kind of file this is, and check it.

    A file that cannot be read, or one that a tool breaks on, comes back as UNKNOWN and not as an error. So one bad
    file does not keep the others from being checked.
    """
    try:
        kind, version = classify(p)
    except Unreadable as e:
        return Finding(str(p), NOTHING, "", detail=f"looks like metadata and will not parse — {e}")
    if kind == NOTHING:
        return Finding(str(p), NOTHING, "", validates=SKIP, reads=SKIP, detail="not a metadata document")
    try:
        f = _CHECKERS[kind](p)
    except Exception as e:
        return Finding(str(p), kind, version, detail=f"{type(e).__name__}: {e}"[:200])
    f.declared_version = version or f.declared_version
    return f


def sweep(root: Path | str, suffixes: Iterable[str] | None = None) -> dict[str, Any]:
    """Check every metadata file in a folder.

    Parameters
    ----------
    root
        The folder, or one file. A file that is named here is always opened, whatever it is called.
    suffixes
        The endings of the files to open in a folder, by default `CANDIDATE_SUFFIXES`.

    Returns
    -------
    dict
        How many files were opened, how many metadata files got which status, and the finding for each of those.
        `validated_but_unreadable` counts the ones that a tool accepts and that do not lead to the data.
    """
    root = Path(root)
    suffixes = tuple(suffixes) if suffixes else CANDIDATE_SUFFIXES
    if root.is_file():
        cands = [root]
    else:
        # The three folders at the end belong to Snakemake, git and Python, and not to the project.
        cands = sorted(
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in suffixes
            and not set(p.parts) & {".snakemake", ".git", "__pycache__"}
        )
    findings = [check_one(p) for p in cands]
    # Count the metadata files by status, and by the version of the standard that they follow.
    considered = [f for f in findings if f.status != SKIP]
    counts: dict[str, int] = {}
    versions: dict[str, int] = {}
    for f in considered:
        counts[f.status] = counts.get(f.status, 0) + 1
        key = f"{f.kind} {f.declared_version}"
        versions[key] = versions.get(key, 0) + 1
    return {
        "root": str(root),
        "target": "file" if root.is_file() else "directory",
        "files_seen": len(findings),
        "metadata_documents": len(considered),
        "skipped_not_metadata": len(findings) - len(considered),
        "by_status": dict(sorted(counts.items())),
        "validated_but_unreadable": sum(1 for f in considered if f.validates == PASS and f.reads == FAIL),
        "by_declared_version": dict(sorted(versions.items())),
        "findings": [f.as_dict() for f in considered],
        # Files that are not metadata. If there is nothing else, the report names a few of them.
        "skipped": [f.as_dict() for f in findings if f.status == SKIP][:20],
    }


#: Where a line of the report is cut. The sentence that says how to install a missing checker has to fit.
_WIDTH = 240


def format_report(rep: dict[str, Any]) -> str:
    """What `sweep` returns, as text for the screen. Long lines and long lists are cut."""
    # Each file with the first two complaints of each kind.
    lines = []
    for f in rep["findings"]:
        lines.append(
            f"{f['status']:<7} {f['kind']:<9} validates={f['validates']:<7} reads={f['reads']:<7} {f['path']}"
        )
        if f["detail"]:
            lines.append(f"          {f['detail'][:_WIDTH]}")
        for i in f["issues"][:2]:
            lines.append(f"          ! {i[:_WIDTH]}")
        for u in f["unreadable"][:2]:
            lines.append(f"          UNREADABLE {u[:_WIDTH]}")
    # Then the totals. A folder without a single file to open must not look like good news.
    lines.append("")
    if not rep["files_seen"]:
        lines.append(f"NOTHING WAS EXAMINED under {rep['root']} — no files were opened, so nothing here is a pass.")
        return "\n".join(lines)
    lines.append(
        f"{rep['metadata_documents']} metadata document(s) of {rep['files_seen']} file(s) — {rep['by_status']}"
    )
    if not rep["metadata_documents"]:
        for s in rep.get("skipped", [])[:5]:
            lines.append(f"        not a metadata document: {s['path']}")
    lines.append(f"declared versions: {rep['by_declared_version']}")
    if rep["validated_but_unreadable"]:
        lines.append(
            f"{rep['validated_but_unreadable']} document(s) VALIDATE AND CANNOT BE READ. The form is right, but a "
            f"program that opens them gets no data. A validator alone does not see that."
        )
    if rep["by_status"].get(UNKNOWN):
        lines.append("UNKNOWN is not a pass: those files could not be checked in full. --json gives the full reason.")
    return "\n".join(lines)


def _croissant_stub(root: Path, rel: str) -> dict[str, Any]:
    """A small Croissant file for one table, so that `--selftest` needs no project.

    The digest has to be the right one, because `mlcroissant` compares it when it reads the table.
    """
    return {
        "@context": {**CONTEXT, "@language": "en"},
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.1",
        "name": "selftest",
        "description": "built to prove this can fail",
        "distribution": [
            {
                "@type": "cr:FileObject",
                "@id": "x_csv",
                "name": "x_csv",
                "contentUrl": rel,
                "encodingFormat": "text/csv",
                "sha256": sha256(root / rel),
            }
        ],
        "recordSet": [
            {
                "@type": "cr:RecordSet",
                "@id": "rows",
                "name": "rows",
                "field": [
                    {
                        "@type": "cr:Field",
                        "@id": "rows/a",
                        "name": "a",
                        "dataType": "sc:Integer",
                        "source": {"fileObject": {"@id": "x_csv"}, "extract": {"column": "a"}},
                    }
                ],
            }
        ],
    }


def _selftest() -> int:
    """Show that a good file passes, that one which leads nowhere fails, and that a broken one is not a pass."""
    ok = True
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "proj"
        (root / "data").mkdir(parents=True)
        (root / "data" / "x.csv").write_text("a,b\n1,2\n3,4\n")

        # A good file.
        good = _croissant_stub(root, "data/x.csv")
        (root / "croissant.json").write_text(json.dumps(good))
        f = check_one(root / "croissant.json")
        hit = f.validates == PASS and f.reads == PASS
        print(
            f"  {'PASS' if hit else 'FAIL'}  a Croissant whose data is where "
            f"it says reads  ({f.validates}/{f.reads}) {f.unreadable[:1]}"
        )
        ok &= hit

        # The same file one folder down. It is as valid as before, and its path to the data leads nowhere.
        (root / "results").mkdir()
        shutil.copy(root / "croissant.json", root / "results" / "croissant.json")
        f = check_one(root / "results" / "croissant.json")
        hit = f.validates == PASS and f.reads == FAIL
        print(
            f"  {'PASS' if hit else 'FAIL'}  the same Croissant one directory "
            f"away VALIDATES AND CANNOT BE READ  ({f.validates}/{f.reads})"
        )
        ok &= hit

        # A file that is cut off in the middle, and one that has nothing to do with metadata.
        (root / "truncated.json").write_text('{"recordSet": [')
        f = check_one(root / "truncated.json")
        hit = f.status == UNKNOWN and f.kind == NOTHING
        print(f"  {'PASS' if hit else 'FAIL'}  a truncated document is UNKNOWN, not silently skipped  ({f.status})")
        ok &= hit

        (root / "notes.json").write_text('{"hello": "world"}')
        f = check_one(root / "notes.json")
        hit = f.status == SKIP
        print(f"  {'PASS' if hit else 'FAIL'}  ordinary JSON is SKIP, not a pass  ({f.status})")
        ok &= hit

        # All of them at once, and then a folder that is not there.
        rep = sweep(root)
        hit = rep["validated_but_unreadable"] == 1 and rep["files_seen"] >= 4
        print(
            f"  {'PASS' if hit else 'FAIL'}  the sweep counts the "
            f"validates-but-unreadable case separately "
            f"({rep['validated_but_unreadable']} of "
            f"{rep['metadata_documents']})"
        )
        ok &= hit

        rep = sweep(Path(td) / "empty-tree")
        hit = "NOTHING WAS EXAMINED" in format_report(rep)
        print(f"  {'PASS' if hit else 'FAIL'}  an empty sweep says nothing was examined rather than reporting health")
        ok &= hit
    print(f"\nselftest: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


@command
def main(argv: list[str] | None = None) -> int:
    """The command: check a folder or a file. The exit status is 1 if anything is FAIL or UNKNOWN, and otherwise 0."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.conform",
        description="Check the metadata files in a folder: are they valid, and can they be read?",
    )
    ap.add_argument("path", type=Path, nargs="?", default=Path.cwd(), help="a folder or one file (default: here)")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument(
        "--selftest", action="store_true", help="test the checks themselves, with files that they have to refuse"
    )
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if not a.path.exists():
        raise ProjectError(f"there is no {a.path}")
    rep = sweep(a.path)
    print(json.dumps(rep, indent=2) if a.json else format_report(rep))
    bad = rep["by_status"].get(FAIL, 0) + rep["by_status"].get(UNKNOWN, 0)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
