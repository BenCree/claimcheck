"""Write a project as an RO-Crate, the format for handing over a whole folder, and check one.

    python -m claimcheck.rocrate <project>            # writes ro-crate-metadata.json into the project
    python -m claimcheck.rocrate --check <crate>      # runs roc-validator, and that needs the network
    python -m claimcheck.rocrate --selftest           # show that the check can fail

An RO-Crate (https://www.researchobject.org/ro-crate/) is a folder with a file `ro-crate-metadata.json` at the top that
names the files in it. Repositories read that when somebody deposits a dataset. Croissant says how to load the tables
and DCAT lets people find them, and a crate also has the scripts, the results and all the rest, each file with its size
and its digest.

The library `rocrate` builds the file, and `roc-validator` checks it.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from claimcheck._io import atomic_write_text, command, read_context
from claimcheck.croissant import sha256
from claimcheck.emit import install_hint, needs, project_table
from claimcheck.exceptions import CrateError

__all__ = [
    "EXTRA_TERMS",
    "MEDIA_TYPES",
    "RO_CRATE_VERSION",
    "SKIP_DIRS",
    "Conformance",
    "CrateError",
    "build",
    "payload",
    "readable",
    "render",
    "root_dataset",
    "validate",
    "write",
]

#: The version of the standard that we write. The library has a default, but that one changes with the library, and
#: then our files would change without anybody having decided it.
RO_CRATE_VERSION = "1.1"

#: A crate is JSON-LD, where every key stands for a web address, and RO-Crate 1.1 has none for a digest. So the file
#: itself has to say what `sha256` means. Otherwise a program that reads JSON-LD drops the digests, and they still
#: look fine to anybody who opens the file.
EXTRA_TERMS = {"sha256": "http://spdx.org/rdf/terms#checksumValue"}

#: What kind of file it is, by its ending. All others are called `application/octet-stream`, which says that we do not
#: know, and that is better than a wrong guess.
MEDIA_TYPES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".jsonld": "application/ld+json",
    ".ttl": "text/turtle",
    ".tsv": "text/tab-separated-values",
    ".md": "text/markdown",
    ".toml": "application/toml",
    ".txt": "text/plain",
    ".yaml": "application/yaml",
    ".png": "image/png",
}

#: Folders that belong to tools and not to the data. Some of their files change on every run, and so would the crate.
SKIP_DIRS = {".snakemake", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".tests"}

#: The standard fixes this name, and a reader looks for it.
METADATA_NAME = "ro-crate-metadata.json"


def root_dataset(doc: dict[str, Any]) -> dict[str, Any]:
    """The entry in a crate that stands for the folder itself. It has the title, the date and the licence.

    It is found by its `@id`, because the order of the entries means nothing and differs between programs.

    Raises
    ------
    KeyError
        If the crate has no such entry.

    Examples
    --------
    >>> root_dataset({"@graph": [{"@id": "data.csv"}, {"@id": "./", "name": "Solubility of 40 compounds"}]})["name"]
    'Solubility of 40 compounds'
    """
    for e in doc.get("@graph", []):
        if e.get("@id") == "./":
            return e
    raise KeyError("no root data entity with @id './' in this crate")


def payload(crate_dir: Path) -> list[Path]:
    """The files that a crate names, sorted: all in the folder, except those in `SKIP_DIRS` and any metadata file."""
    out = []
    for p in sorted(crate_dir.rglob("*")):
        if not p.is_file() or p.name == METADATA_NAME:
            continue
        if set(p.relative_to(crate_dir).parts) & SKIP_DIRS:
            continue
        out.append(p)
    return out


def build(
    root: Path | str,
    name: str | None = None,
    description: str | None = None,
    license_url: str | None = None,
    exclude: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The crate of a folder, as a dictionary.

    Every file goes in with the size and the digest that it has now. So build the crate last, or name the files that
    will still change in `exclude`. `roc-validator` does not compare digests, so it would not tell you.

    Parameters
    ----------
    root
        The folder.
    name, description, license_url
        What to say about it. By default this comes from its `context.toml`. Without one, the name and the description
        are the name of the folder, and there is no licence.
    exclude
        Files to leave out, as paths inside the folder.
    """
    # Imported here, so that reading a crate back works without the library.
    with needs("rocrate", __name__):
        from rocrate.model.contextentity import ContextEntity
        from rocrate.rocrate import ROCrate

    # What the folder says about itself, if it is a project.
    root = Path(root)
    meta: dict[str, Any] = {}
    if (root / "context.toml").is_file():
        meta = project_table(read_context(root))

    crate = ROCrate(version=RO_CRATE_VERSION)
    crate.metadata.extra_terms.update(EXTRA_TERMS)
    crate.name = name or meta.get("title") or meta.get("name") or root.name
    crate.description = description or (meta.get("context") or "").strip() or crate.name
    # Only the day. The library would put in the time as well, and then every new crate would differ from the last one.
    crate.datePublished = meta.get("date_published") or date.today().isoformat()
    # A licence that is a web address gets an entry of its own. Any other stays a piece of text.
    lic = license_url or meta.get("license")
    if lic and str(lic).startswith("http"):
        crate.root_dataset["license"] = crate.add(ContextEntity(crate, str(lic), properties={"@type": "CreativeWork"}))
    elif lic:
        crate.root_dataset["license"] = str(lic)

    # One entry for each file.
    for p in payload(root):
        rel = p.relative_to(root).as_posix()
        if rel in exclude:
            continue
        props = {
            "name": p.name,
            "contentSize": p.stat().st_size,
            "encodingFormat": MEDIA_TYPES.get(p.suffix, "application/octet-stream"),
            "sha256": sha256(p),
        }
        crate.add_file(source=p, dest_path=rel, properties=props)

    return crate.metadata.generate()


def render(root: Path | str) -> str:
    """The crate as text. It has to be saved as `ro-crate-metadata.json` in the folder `root`, as `write` does."""
    return json.dumps(build(root), indent=2) + "\n"


def write(root: Path | str, out: Path | str | None = None) -> Path:
    """Write `ro-crate-metadata.json` into the folder that it describes.

    Parameters
    ----------
    root
        The folder.
    out
        The file to write. Only `ro-crate-metadata.json` in the folder `root` is right, and that is the default.

    Raises
    ------
    CrateError
        If `out` is anything else. The folder with this file is the crate, and every path in the file starts there,
        so from another folder the paths would lead nowhere.
    """
    root = Path(root)
    out = Path(out) if out is not None else root / METADATA_NAME
    if out.name != METADATA_NAME:
        raise CrateError(
            f"an RO-Crate descriptor must be named {METADATA_NAME!r}; the "
            f"specification identifies it by that name, not by its content"
        )
    if out.resolve().parent != root.resolve():
        raise CrateError(
            f"refusing to write a crate for {root} into {out.parent}. The "
            f"directory holding {METADATA_NAME} IS the crate root, and every "
            f"entity @id is relative to it — written there, this crate names "
            f"files that are not in that directory. Write it to "
            f"{root / METADATA_NAME} instead."
        )
    atomic_write_text(out, json.dumps(build(root), indent=2) + "\n")
    return out


@dataclass
class Conformance:
    """What `roc-validator` said about one crate."""

    #: The set of rules that the crate was checked against.
    profile: str
    passed: bool
    checks_run: int
    checks_failed: int
    #: What is wrong, in sentences.
    issues: list[str]
    #: The validator itself broke, so there is no answer about the crate.
    crashed: bool = False

    def as_dict(self) -> dict[str, Any]:
        """The result as `--check` prints it, with at most 20 issues."""
        return {
            "profile": self.profile,
            "passed": self.passed,
            "crashed": self.crashed,
            "checks_run": self.checks_run,
            "checks_failed": self.checks_failed,
            "issues": self.issues[:20],
        }


def validate(crate_dir: Path | str, profile: str = "ro-crate-1.1", severity: str = "REQUIRED") -> Conformance:
    """Check a crate with `roc-validator`.

    This needs the network, because the validator fetches RO-Crate's list of terms from w3id.org on every run. Without
    a network, or if `roc-validator` is not installed, `crashed` is True. If the connection breaks halfway, `passed` is
    False and the error is one of the `issues`, and that says nothing about the crate.

    A pass means that the crate is well formed. It does not mean that the digests in it are right (see `readable`).

    Parameters
    ----------
    crate_dir
        The folder with `ro-crate-metadata.json`.
    profile
        The rules to check against, by the name that `roc-validator` has for them.
    severity
        How much to check. `REQUIRED` is what a crate must have, `RECOMMENDED` adds what it should have, and
        `OPTIONAL` what it may have.
    """
    try:
        from rocrate_validator import services
        from rocrate_validator.models import Severity, ValidationSettings
    except ImportError:
        return Conformance(
            profile=profile,
            passed=False,
            crashed=True,
            checks_run=0,
            checks_failed=0,
            issues=[f"roc-validator is not installed. {install_hint('rocrate')}"],
        )
    try:
        r = services.validate(
            ValidationSettings(
                rocrate_uri=str(Path(crate_dir).resolve()),
                profile_identifier=profile,
                requirement_severity=getattr(Severity, severity),
                disable_remote_crate_download=True,
                abort_on_first=False,
            )
        )
        issues = [f"{i.severity.name}: {i.message}" for i in r.get_issues()]
        return Conformance(
            profile=profile,
            passed=bool(r.passed()),
            checks_run=len(r.executed_checks),
            checks_failed=len(r.failed_checks),
            issues=issues,
        )
    except Exception as e:
        # Nothing was checked, so this cannot be a pass.
        return Conformance(
            profile=profile,
            passed=False,
            crashed=True,
            checks_run=0,
            checks_failed=0,
            issues=[f"roc-validator did not reach a verdict — {type(e).__name__}: {e}"[:400]],
        )


def _file_entries(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The entries of a crate that stand for a file. `@type` can be one word or a list of them."""
    entries = []
    for entry in doc.get("@graph", []):
        types = entry.get("@type", [])
        if "File" in (types if isinstance(types, list) else [types]):
            entries.append(entry)
    return entries


def readable(metadata: Path | str) -> tuple[list[str], int]:
    """Whether somebody who has only this crate gets the files that it names.

    Every file has to be there, with the size and the digest that the crate gives. `roc-validator` does not compare
    the size and the digest. Web addresses are not fetched.

    Parameters
    ----------
    metadata
        The file `ro-crate-metadata.json`.

    Returns
    -------
    tuple
        What is wrong, in sentences, and how many files were looked for. If that number is zero, nothing was checked,
        and an empty list of complaints is not good news.
    """
    metadata = Path(metadata)
    crate_dir = metadata.parent
    try:
        doc = json.loads(metadata.read_text())
    except (OSError, ValueError, RecursionError, UnicodeDecodeError) as e:
        return ([f"the crate will not parse — {type(e).__name__}: {e}"[:200]], 0)

    bad: list[str] = []
    local = 0
    files = _file_entries(doc)
    for entity in files:
        # A path that starts from the folder of the crate, or a web address, which is not followed.
        eid = str(entity.get("@id", ""))
        if "://" in eid:
            continue
        local += 1
        # An `@id` is an address, so a space in it is written as `%20`.
        p = crate_dir / unquote(eid)
        if not p.is_file():
            bad.append(
                f"{eid!r} denotes nothing — no file at {p}. An entity "
                f"@id is relative to the directory holding "
                f"{METADATA_NAME}, not to the project root"
            )
            continue
        # Other programs also write sizes such as `3 KB`, which cannot be compared.
        size = str(entity.get("contentSize"))
        if size.isdecimal() and int(size) != p.stat().st_size:
            bad.append(f"{eid!r} records contentSize {size} and is {p.stat().st_size} bytes on disk")
        want = entity.get("sha256")
        if want and want != sha256(p):
            bad.append(f"{eid!r} records a sha256 that is not the digest of the bytes at {p}")
    if not files:
        bad.append("this crate names no File entity, so there is nothing in it for a consumer to read")
    return bad, local


def _selftest() -> int:
    """Show that the checks accept a good crate and refuse broken ones. It passes with and without a network."""
    ok = True
    gone = Path(tempfile.gettempdir()) / "claimcheck-no-such-crate-dir"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "proj"
        (root / "data").mkdir(parents=True)
        (root / "data" / "x.csv").write_text("a,b\n1,2\n")
        doc = build(root)

        # A good crate.
        good = root / METADATA_NAME
        good.write_text(json.dumps(doc, indent=2) + "\n")
        c, _n = readable(good)
        print(
            f"  {'PASS' if not c else 'FAIL'}  a crate at the root of what it "
            f"describes reads back{'' if not c else '  ' + str(c[:1])}"
        )
        ok &= not c

        # The same file in a subfolder, from where its paths lead nowhere. `write` must refuse to put it there.
        moved = root / "results"
        moved.mkdir()
        (moved / METADATA_NAME).write_text(json.dumps(doc, indent=2) + "\n")
        c, _n = readable(moved / METADATA_NAME)
        hit = any("denotes nothing" in x for x in c)
        print(f"  {'PASS' if hit else 'FAIL'}  the same crate one directory away is caught")
        ok &= hit

        try:
            write(root, moved / METADATA_NAME)
            print("  FAIL  writing a crate away from its root was permitted")
            ok = False
        except CrateError:
            print("  PASS  writing a crate away from its root is refused")

        # A crate with wrong digests.
        tampered = json.loads(good.read_text())
        for e in tampered["@graph"]:
            if e.get("sha256"):
                e["sha256"] = "0" * 64
        good.write_text(json.dumps(tampered, indent=2) + "\n")
        c, _n = readable(good)
        hit = any("sha256" in x for x in c)
        print(f"  {'PASS' if hit else 'FAIL'}  a digest that does not describe the bytes is caught")
        ok &= hit

    # A folder that does not exist. Whatever the validator makes of it, it must not be a pass.
    v = validate(gone)
    print(f"  {'PASS' if not v.passed else 'FAIL'}  a missing crate is not a pass (crashed={v.crashed})")
    ok &= not v.passed
    print(f"\nselftest: {'PASS' if ok else 'FAIL'}  (RO-Crate {RO_CRATE_VERSION})")
    return 0 if ok else 1


@command
def main(argv: list[str] | None = None) -> int:
    """The command: write the crate, check one with `--check`, or test the check with `--selftest`."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.rocrate",
        description="Describe the files of a project in an RO-Crate, or check one.",
    )
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="the folder of the project (default: here)")
    ap.add_argument("out", type=Path, nargs="?", help=f"the file to write, always {METADATA_NAME} in the project")
    ap.add_argument("--check", action="store_true", help="check the crate in `root` and write nothing")
    ap.add_argument(
        "--selftest", action="store_true", help="test the check itself, with records that it has to refuse"
    )
    a = ap.parse_intermixed_args(argv)
    if a.selftest:
        return _selftest()
    if a.check:
        r = validate(a.root)
        print(json.dumps(r.as_dict(), indent=2))
        complaints, _n = readable(a.root / METADATA_NAME)
        for c in complaints:
            print(f"  UNREADABLE  {c}", file=sys.stderr)
        if r.crashed:
            print(
                "\nroc-validator did not reach a verdict. That is a sentence "
                "about the validator, not about your crate.",
                file=sys.stderr,
            )
        return 0 if (r.passed and not complaints) else 1
    written = write(a.root, a.out)
    doc = json.loads(written.read_text())
    files = _file_entries(doc)
    print(f"  {written}  —  RO-Crate {RO_CRATE_VERSION}, {len(files)} file(s), {len(doc['@graph'])} entities")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
