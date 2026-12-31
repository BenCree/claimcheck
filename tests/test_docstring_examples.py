"""The examples in the docstrings are real: this runs them."""

import doctest
import pkgutil

import pytest

import claimcheck

MODULES = [
    m.name for m in pkgutil.walk_packages(claimcheck.__path__, "claimcheck.") if not m.name.endswith("__main__")
]


@pytest.mark.parametrize("name", MODULES)
def test_the_examples_in_the_docstrings_run(name):
    module = pytest.importorskip(name)
    failed, _ = doctest.testmod(module)
    assert failed == 0
