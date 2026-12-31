"""The address that all of claimcheck's own terms begin with stands in one place.

In linked data a term is named by an IRI, which has the form of a web address. If the base of these names
stood in several modules, two of them could disagree one day. The addresses do not lead to a page yet,
because nobody has registered them at w3id.org. That is allowed, but it has to be said.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from claimcheck.namespace import BASE, NS, RESOLVES

REPO = Path(__file__).resolve().parents[1]


def test_nothing_writes_the_base_out_by_hand():
    """Only `namespace.py` may spell the address out. Everything else imports it."""
    offenders = []
    for p in (REPO / "claimcheck").rglob("*.py"):
        if p.name == "namespace.py":
            continue
        if "w3id.org/claimcheck" in p.read_text():
            offenders.append(p.name)
    assert not offenders, (
        f"{offenders} write the IRI base literally; import it from `claimcheck.namespace` so the two cannot drift"
    )


#: The base of the project that this code was copied from. It is put together from parts, or the search below
#: would find it in this very file.
_OLD_BASE = "w3id.org/" + "prov" + "chem/"


def _code_only(path: Path) -> str:
    """The source without its docstrings and comments. Text may mention the old base, but no code may use it."""
    import ast

    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:]
    return ast.unparse(tree)  # a syntax tree has no comments


def test_no_artefact_still_carries_the_old_projects_iri():
    """With the old base, our results would carry the name of another project."""
    stale = [
        str(p.relative_to(REPO))
        for p in list((REPO / "claimcheck").rglob("*.py")) + list((REPO / "tests").rglob("*.py"))
        if _OLD_BASE in _code_only(p)
    ]
    assert not stale, f"still minting IRIs under the old base: {stale}"


def test_that_guard_can_fire(tmp_path):
    """The search has to find the old base in code, and to leave docstrings and comments alone."""
    real = tmp_path / "real.py"
    real.write_text(f'NS = "https://{_OLD_BASE}two-layer#"\n')
    assert _OLD_BASE in _code_only(real)

    prose = tmp_path / "prose.py"
    prose.write_text(
        f'"""before https://{_OLD_BASE}two-layer# there was a hub"""\n'
        f"# and also https://{_OLD_BASE}old in a comment\n"
        f'NS = "https://w3id.org/claimcheck/ns#"\n'
    )
    assert _OLD_BASE not in _code_only(prose), "a mention is not a minted IRI"


def test_the_base_is_well_formed():
    assert BASE.startswith("https://") and BASE.endswith("/")
    assert NS.startswith(BASE) and NS.endswith("#")
    assert re.fullmatch(r"[a-z0-9/.:#-]+", NS), NS


def test_whether_it_resolves_is_recorded_not_assumed():
    """The module says that the addresses lead nowhere yet, and how to change that. Whoever has done so sets
    `RESOLVES` to True and takes this test out. Then the next one runs, and the address has to answer."""
    doc = (REPO / "claimcheck" / "namespace.py").read_text()
    assert "DOES NOT DEREFERENCE" in doc
    assert "perma-id/w3id.org" in doc, "say how to make it resolve"
    assert RESOLVES is False, "if this is now True, the test below applies"


@pytest.mark.skipif(not RESOLVES, reason="the redirect is not registered yet")
def test_the_iris_actually_resolve():
    """This only runs once `RESOLVES` is True. `conftest.py` keeps the tests off the network, so it then has
    to let this request through."""
    import urllib.request

    with urllib.request.urlopen(BASE, timeout=15) as r:
        assert r.status == 200
