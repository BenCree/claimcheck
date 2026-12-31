"""The packages that claimcheck asks for are the ones that it uses, and the core needs none.

A package that nobody uses breaks no test, and one that is used but not declared is missing only on somebody else's
computer. The last part refuses code that keeps its own record of a run, because Snakemake keeps one already.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "claimcheck"

#: The name in an import and the name of the package, where the two differ.
_DIST = {"yaml": "pyyaml", "rocrate_validator": "roc-validator"}

#: Modules that come with Python.
_STDLIB = set(sys.stdlib_module_names)

#: Commands that the workflow, the tests or a person runs, so nothing has to import them. pyproject.toml says the same.
#: `conform.py` does import `mlcroissant`, but for the extra `dev` it is a command.
_COMMANDS = {"mlcroissant", "mypy", "pytest", "pytest-xdist", "ruff", "snakemake"}

#: Two modules that need an extra and are in neither registry of `emit`.
_UNREGISTERED = {"claimcheck.conform": "conform", "claimcheck.figures": "figures"}


def _imports(path: Path) -> set[str]:
    """The packages that one file imports, also inside its functions."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def _third_party(paths) -> dict[str, set[str]]:
    """The packages from elsewhere that these files import, each with the files that import it."""
    out: dict[str, set[str]] = {}
    for p in paths:
        for name in _imports(p):
            if name in _STDLIB or name == "claimcheck":
                continue
            out.setdefault(_DIST.get(name, name), set()).add(str(p.relative_to(REPO)))
    return out


def _declared() -> dict[str, set[str]]:
    """The packages that pyproject.toml asks for, by extra and without their versions."""
    d = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    out = {"": {r.split(">")[0].split("=")[0].split("[")[0].strip() for r in d.get("dependencies", [])}}
    for extra, reqs in d.get("optional-dependencies", {}).items():
        out[extra] = {r.split(">")[0].split("=")[0].split("[")[0].strip() for r in reqs}
    return out


# ---------------------------------------------------------------------------
# What is declared is used, and what is used is declared
# ---------------------------------------------------------------------------


def test_every_declared_dependency_is_actually_imported():
    """Only the package and its tests are read. The README tells people to make a `.venv` in this folder, and the
    packages in there would count as used by us."""
    ours = [*PKG.rglob("*.py"), *(REPO / "tests").rglob("*.py")]
    used = set(_third_party(sorted(ours)))
    unused = []
    for extra, reqs in _declared().items():
        for r in reqs:
            if r in _COMMANDS or r in used:
                continue
            unused.append(f"{r} (declared in {extra or 'dependencies'})")
    assert not unused, (
        "declared but imported by nothing — delete it, or say in pyproject why "
        f"it is a command rather than a library: {unused}"
    )


def test_every_third_party_import_is_declared():
    """The computer of a developer has every package, so an import that is not declared goes unnoticed there. For
    everybody else it is a `ModuleNotFoundError`. The package has to be in the extra that the module belongs to, and
    not in any other."""
    from claimcheck.emit import _BUILTIN, _EXTRA_CONSUMERS

    needs = {mod: extra for mod, extra, _ in _BUILTIN.values()} | _EXTRA_CONSUMERS | _UNREGISTERED
    declared = _declared()
    undeclared = []
    for p in sorted(PKG.rglob("*.py")):
        extra = needs.get(f"claimcheck.{p.stem}") or ""
        undeclared += [
            f"{pkg} in {extra or 'dependencies'}, for {p.relative_to(REPO)}"
            for pkg in sorted(set(_third_party([p])) - declared[extra])
        ]
    assert not undeclared, f"imported but not declared: {undeclared}"


@pytest.mark.parametrize(
    "extra, package", [("figures", "matplotlib"), ("psdi", "pyshacl"), ("rocrate", "roc-validator")]
)
def test_an_extra_that_loses_a_package_is_noticed(monkeypatch, extra, package):
    """The extra `dev` has all three packages as well, and that must not count."""
    less = _declared()
    less[extra].remove(package)
    monkeypatch.setattr(sys.modules[__name__], "_declared", lambda: less)
    with pytest.raises(AssertionError, match=package):
        test_every_third_party_import_is_declared()


def test_the_messages_name_the_packages_of_each_extra():
    """They tell people what to install, so it has to be what pyproject.toml asks for."""
    from claimcheck.emit import _EXTRA_PACKAGES

    declared = _declared()
    assert {extra: set(names.split()) for extra, names in _EXTRA_PACKAGES.items()} == {
        extra: declared[extra] for extra in _EXTRA_PACKAGES
    }


def test_every_install_command_names_the_package_as_pyproject_does():
    """pip refuses `NAME @ ADDRESS` if the package at that address has another name."""
    name = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["name"]
    for page in ("README.md", "docs/REFERENCE.md", "examples/toy/environment.yml"):
        assert set(re.findall(r"([\w-]+)(?:\[[^\]]*\])? @ git\+", (REPO / page).read_text())) == {name}, page


def test_the_command_line_tools_are_declared_as_such():
    """These are let off by the check above, so pyproject.toml has to say why. Only its comments count, because the
    name itself is in the file anyway."""
    text = (REPO / "pyproject.toml").read_text()
    assert "is a command, not an import" in text
    comments = [line for line in text.splitlines() if line.startswith("#")]
    silent = sorted(t for t in _COMMANDS if not any(f"`{t}`" in c for c in comments))
    assert not silent, f"exempted as commands, and no comment in pyproject says why: {silent}"


# ---------------------------------------------------------------------------
# The core runs without any other package
# ---------------------------------------------------------------------------


def test_the_core_needs_nothing_but_the_standard_library():
    """The core is run here with every other package forbidden, because only a run shows that it works without them.
    `belief` is part of the core: the question what is in doubt comes up when something has gone wrong, also
    on a computer where nothing else is installed."""
    probe = f"""
import sys, tomllib
ALLOWED = set(sys.stdlib_module_names) | {{"claimcheck"}}
class Ban:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] not in ALLOWED:
            raise ImportError("this must not be needed: " + name)
        return None
sys.meta_path.insert(0, Ban())
sys.path.insert(0, {str(REPO)!r})
from claimcheck import belief, croissant, relate
d = relate.check({str(REPO / "examples" / "energy_vs_affinity")!r})
assert d["relationships"], "the probe checked nothing"
c = croissant.build({str(REPO / "examples" / "energy_vs_affinity")!r})
assert c["recordSet"][0]["field"], "the probe described nothing"
ctx = tomllib.loads(open({str(REPO / "examples" / "energy_vs_affinity" / "context.toml")!r}).read())
b = belief.BeliefGraph.from_dict(
    ctx["belief"],
    recomputed={{f"{{r['x']}} ~ {{r['y']}}": r for r in d["relationships"]}})
assert b.caveats_on("energies"), "the probe doubted nothing"
print("OK", d["verdicts"])
"""
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=str(REPO))
    assert r.returncode == 0, r.stderr[-1500:]
    assert "OK" in r.stdout


def test_only_modules_that_declare_the_extra_reach_for_it():
    """A package of an extra may be imported only by the modules that are registered for that extra. Anywhere else it
    would break claimcheck for everybody who has not installed the extra. The list comes from `emit`, so a new module
    has to be registered there and not here."""
    from claimcheck.emit import _BUILTIN, _EXTRA_CONSUMERS, _EXTRA_PROBE

    # The files that may import each package.
    allowed: dict[str, set[str]] = {}
    declared = [(mod, extra) for mod, extra, _ in _BUILTIN.values()]
    # Modules that use a package of an extra and write no format of their own, such as `corpus`, are in a list by
    # themselves.
    declared += list(_EXTRA_CONSUMERS.items())
    for mod, extra in declared:
        for pkg in _EXTRA_PROBE.get(extra or "", ()):
            allowed.setdefault(pkg, set()).add(mod.rsplit(".", 1)[-1] + ".py")

    offenders = {}
    for p in PKG.rglob("*.py"):
        for pkg in _imports(p) & set(allowed):
            if p.name not in allowed[pkg]:
                offenders.setdefault(pkg, set()).add(str(p.relative_to(REPO)))
    assert not offenders, (
        f"an extra's package is imported by a module that does not declare it: "
        f"{ {k: sorted(v) for k, v in offenders.items()} }. Register the module "
        f"in `emit._BUILTIN` with the extra it needs, or do not import it."
    )


# ---------------------------------------------------------------------------
# No second record of a run
# ---------------------------------------------------------------------------


def _receipt_writers(paths) -> list[str]:
    """The functions that hash inputs and speak of a receipt."""
    found = []
    for p in paths:
        src = p.read_text()
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.FunctionDef):
                continue
            body = ast.get_source_segment(src, node) or ""
            hashes = "sha256" in body or "hashlib" in body
            if hashes and "input" in body.lower() and "receipt" in body.lower():
                found.append(f"{p.name}::{node.name}")
    return found


def test_nothing_here_writes_a_run_receipt():
    """Snakemake keeps a record of every run: the digests of the inputs, the code, the command and the times. A second
    record could say something else. The digest of an output is allowed."""
    bad = _receipt_writers(PKG.rglob("*.py"))
    assert not bad, (
        "this looks like a run receipt, which Snakemake already writes: "
        f"{bad}. If it is not, rename it so the next reader can tell."
    )


def test_the_no_receipt_rule_could_actually_fire(tmp_path):
    """The check above goes by words in the source, and such a check can easily match nothing at all."""
    offender = tmp_path / "sneaky.py"
    offender.write_text(
        "import hashlib\n\n\n"
        "def write_receipt(inputs, out):\n"
        "    h = hashlib.sha256()\n"
        "    for i in inputs:\n"
        "        h.update(i.read_bytes())\n"
        "    out.write_text(h.hexdigest())\n"
    )
    assert _receipt_writers([offender]) == ["sneaky.py::write_receipt"]
