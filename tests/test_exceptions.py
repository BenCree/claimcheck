"""All errors are defined in `claimcheck/exceptions.py`, and code that imports one from its old module still works."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from claimcheck import exceptions

PACKAGE = Path(exceptions.__file__).parent

OLD_PLACES = {
    "BeliefError": "belief",
    "CrateError": "rocrate",
    "DatasetError": "datasets",
    "EmitError": "emit",
    "JobError": "jobs",
    "ProjectError": "_io",
    "RegisterError": "rulings",
    "ReproduceError": "grading",
    "ScaffoldError": "scaffold",
    "Unanswerable": "launchcheck",
    "UndeclarableValue": "psdi",
    "UnknownUnit": "units",
    "Unreadable": "conform",
    "UnusableLabelRule": "labels",
}


def _error_classes(path: Path) -> list[str]:
    """The public classes in a file whose base class is called an error or an exception."""
    return [
        node.name
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.ClassDef)
        and not node.name.startswith("_")
        and any(ast.unparse(base).endswith(("Error", "Exception")) for base in node.bases)
    ]


def test_every_error_stands_in_one_file():
    places = {path.name: _error_classes(path) for path in PACKAGE.rglob("*.py")}
    assert sorted(places.pop("exceptions.py")) == sorted(exceptions.__all__)
    assert not any(places.values())


@pytest.mark.parametrize("name", exceptions.__all__)
def test_an_error_can_still_be_imported_from_its_old_module(name):
    module = importlib.import_module(f"claimcheck.{OLD_PLACES[name]}")
    assert getattr(module, name) is getattr(exceptions, name)
