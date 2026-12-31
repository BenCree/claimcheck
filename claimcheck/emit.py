"""Write a project in one of the formats that other programs read.

    python -m claimcheck.emit --list                         # the formats, and what each one still needs
    python -m claimcheck.emit <format> <project> [<file>]    # without a file, the text is printed

A format is a function `render(root)` that returns the whole file as text. The table `_BUILTIN` below says which module
has it. Another package can add a format without any change here: it names its function under the entry point group
`claimcheck.emitters`, and the format shows up in the list.

    [project.entry-points."claimcheck.emitters"]
    parquet = "your_package.your_module:render"

Some formats need a package that a plain install of claimcheck does not bring. If it is missing, the list marks the
format with a `!` and says how to install it, and asking for that format ends with the same sentence.

A reader follows the links in a file from the folder that the file is in. If you name a file, its links fit that
folder. In a text that is only printed, the links of DCAT start in `results`, and those of Croissant in the project.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from claimcheck._io import atomic_write_text, command
from claimcheck.exceptions import EmitError, ProjectError

__all__ = [
    "ENTRY_POINT_GROUP",
    "EmitError",
    "available",
    "emit",
    "get",
    "install_hint",
    "needs",
    "project_name",
    "project_table",
]

#: The formats of claimcheck: the module, the extra (a set of optional packages) that it needs, and a line about it.
#: The modules are named and not imported, so that listing the formats does not load a graph library for nothing.
_BUILTIN = {
    "croissant": ("claimcheck.croissant", None, "MLCommons Croissant 1.1 — how to READ the dataset"),
    "belief": ("claimcheck.belief", None, "what rests on what, and what a refutation puts in doubt"),
    "jobs": ("claimcheck.jobs", "graph", "why each job was run and what came of it (PROV-O)"),
    "graph": ("claimcheck.graph", "graph", "claims, columns and files as a graph (RDF)"),
    "evi": ("claimcheck.evi", "graph", "two rules that let reasoning software pass a refutation on"),
    "dcat": ("claimcheck.dcat", "graph", "W3C DCAT — how to FIND the dataset, for a catalogue"),
    "psdi": (
        "claimcheck.psdi",
        "psdi",
        "a catalogue record for PSDI, the UK's Physical Sciences Data Infrastructure",
    ),
    "rocrate": ("claimcheck.rocrate", "rocrate", "RO-Crate 1.1 — the whole directory, named and hashed"),
}

#: Modules that need an extra too, but write no format. `claimcheck.corpus` joins the graphs of many projects, so it
#: needs `rdflib` like `graph` does, and there is no single project for it to render. `tests/test_dependencies.py`
#: reads this table and the one above to know which module may import what.
_EXTRA_CONSUMERS = {
    "claimcheck.corpus": "graph",
}

#: The packages that have to be there for each extra. Looking for our own module would not tell, because that one is
#: always there.
_EXTRA_PROBE = {
    "graph": ("rdflib",),
    "psdi": ("rdflib", "pyshacl"),
    "rocrate": ("rocrate", "rocrate_validator"),
}

#: The same packages by the names that pip has for them, and those of the extra for `claimcheck.conform`.
_EXTRA_PACKAGES = {
    "graph": "rdflib",
    "psdi": "rdflib pyshacl",
    "rocrate": "rocrate roc-validator",
    "conform": "mlcroissant rdflib pyshacl rocrate roc-validator",
}

#: Where other packages register their formats.
ENTRY_POINT_GROUP = "claimcheck.emitters"


def install_hint(extra: str) -> str:
    """How to install the packages of one extra. Every message takes its words from here.

    It names the packages and not `pyclaimcheck[...]`: with that, pip would put its own copy of claimcheck over the
    one that conda has installed.
    """
    return f"pip install {_EXTRA_PACKAGES[extra]}"


@contextlib.contextmanager
def needs(extra: str, module: str) -> Iterator[None]:
    """Import the packages of an extra inside this block, and a command without them says how to install it.

    `module` is the `__name__` of the module that asks. It is `__main__` only in a command, which then ends with one
    line and exit status 2. Everybody else gets the ImportError.
    """
    try:
        yield
    except ImportError as e:
        if module != "__main__":
            raise
        print(f"error: {e}. This needs the '{extra}' extra: {install_hint(extra)}", file=sys.stderr)
        raise SystemExit(2) from None


def _third_party() -> dict[str, Callable[..., str] | EmitError]:
    """The formats that other installed packages have registered, by name. This also imports them.

    One that cannot be imported gets the reason in its place, so that it does not take the others down with it.
    """
    out: dict[str, Callable[..., str] | EmitError] = {}
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            out[ep.name] = ep.load()
        except Exception as e:
            out[ep.name] = EmitError(f"the {ep.name!r} format ({ep.value}) cannot be loaded: {type(e).__name__}: {e}")
    return out


def available() -> dict[str, str | None]:
    """Every format, with None if you can use it here, or with the reason why not.

    A package that is not installed is an answer and not an error, so the list also works on a plain install.

    Examples
    --------
    >>> print(available()["croissant"])
    None
    """
    out: dict[str, str | None] = {}
    for name, (mod, extra, _) in _BUILTIN.items():
        # `find_spec` looks whether a package is installed, without importing it.
        try:
            ok = importlib.util.find_spec(mod.rsplit(".", 1)[0]) is not None
            for probe in _EXTRA_PROBE.get(extra or "", ()):
                ok = ok and importlib.util.find_spec(probe) is not None
        except (ImportError, ValueError):
            ok = False
        out[name] = None if ok or not extra else f"needs the '{extra}' extra — {install_hint(extra)}"
    for name, render in _third_party().items():
        out[name] = str(render) if isinstance(render, EmitError) else None
    return out


def get(name: str) -> Callable[..., str]:
    """The function that writes one format. It takes the folder of a project and returns the text of the file.

    Raises
    ------
    EmitError
        If there is no such format, or if a package that it needs is missing. The message says what to do.
    """
    # Another package may replace one of our formats by taking its name.
    third = _third_party()
    if name in third:
        render = third[name]
        if isinstance(render, EmitError):
            raise render
        return render
    if name not in _BUILTIN:
        known = ", ".join(sorted(set(_BUILTIN) | set(third)))
        raise EmitError(f"no format named {name!r}. Known: {known}")
    why = available()[name]
    if why:
        raise EmitError(f"the {name!r} format {why}")
    mod = importlib.import_module(_BUILTIN[name][0])
    if not hasattr(mod, "render"):
        raise EmitError(f"{_BUILTIN[name][0]} defines no `render(root)`")
    return mod.render


def emit(name: str, root: Path | str) -> str:
    """The project in the folder `root` in one format, as text. It raises the same errors as `get`."""
    return get(name)(Path(root))


def project_name(ctx: dict[str, Any]) -> str:
    """The name of the project, which the published files carry and most of their addresses contain.

    `ctx` is what `context.toml` says. Without a name, the files of two projects could get the same address, so then
    this raises a `ProjectError`.
    """
    name = (ctx.get("project") or {}).get("name")
    if not name:
        raise ProjectError("context.toml has no `name` under [project], and the published files need one")
    return str(name)


def project_table(ctx: dict[str, Any]) -> dict[str, Any]:
    """The `[project]` part of `context.toml`, where the British `licence` counts as `license`.

    The formats all use the American word. Without this, a project that says `licence` would be published with no
    licence at all, and nobody would notice. If only `licence` is there, a warning asks to rename it.

    Parameters
    ----------
    ctx
        What `context.toml` says, as `claimcheck._io.read_context` returns it.

    Raises
    ------
    ProjectError
        If both words are there with different values. Only the author knows which licence was meant.

    Examples
    --------
    >>> project_table({"project": {"name": "solubility", "licence": "https://spdx.org/licenses/MIT.html"}})
    {'name': 'solubility', 'license': 'https://spdx.org/licenses/MIT.html'}
    """
    proj = dict(ctx.get("project") or {})
    uk = proj.pop("licence", None)
    if uk is None:
        return proj
    us = proj.get("license")
    if us is not None and str(us).strip() != str(uk).strip():
        raise ProjectError(
            f"context.toml declares license = {us!r} and licence = {uk!r}. "
            "They differ, and nothing here may choose between them. Keep one."
        )
    if us is None:
        print(
            f"warning: context.toml declares `licence`; the emitters read "
            f"`license`. Using {uk!r}, but rename the key: every other reader "
            "of this file, and every tool downstream, uses the US spelling.",
            file=sys.stderr,
        )
        proj["license"] = uk
    return proj


@command
def main(argv: list[str] | None = None) -> int:
    """The command: list the formats, or print a project in one of them, or write it to a file."""
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.emit",
        description="Write a project in another format, or list the formats. `python -m claimcheck.dcat` and "
        "`python -m claimcheck.jobs` do the same with the format filled in, so leave it out there.",
    )
    ap.add_argument("format", nargs="?", help="the name of a format (without it, the formats are listed)")
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="the folder of the project (default: here)")
    ap.add_argument("out", type=Path, nargs="?", help="the file to write (default: print it)")
    ap.add_argument("-l", "--list", action="store_true", help="list the formats")
    a = ap.parse_intermixed_args(argv)
    if a.list or not a.format:
        for name, why in sorted(available().items()):
            desc = _BUILTIN.get(name, (None, None, "third-party"))[2]
            mark = "  " if why is None else "! "
            print(f"{mark}{name:12} {desc}")
            if why:
                print(f"               {why}")
        return 0
    if not a.out:
        print(emit(a.format, a.root))
        return 0
    render = get(a.format)
    # A format with links to the data has to know the folder that the file goes to.
    has_links = "out_dir" in inspect.signature(render).parameters
    text = render(a.root, out_dir=a.out.parent) if has_links else render(a.root)
    atomic_write_text(a.out, text)
    print(f"  {a.out}  —  {len(text.splitlines())} lines of {a.format}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
