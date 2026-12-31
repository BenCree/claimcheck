"""What every command has in common: `--help` explains it, and a misspelt option is an error."""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import claimcheck
from claimcheck import relate
from claimcheck.emit import install_hint

PACKAGE = Path(claimcheck.__file__).parent
#: Every module that ends with `if __name__ == "__main__":`, by the name that follows `python -m`.
COMMANDS = [
    *sorted(p.stem for p in PACKAGE.glob("*.py") if '__name__ == "__main__"' in p.read_text(encoding="utf-8")),
    "bestpractices.__main__",
]
#: The command that the help names, where it is not `python -m claimcheck.<module>`. Two modules pass their arguments
#: on to `emit`.
NAMED = {
    "bestpractices.__main__": "python -m claimcheck.bestpractices",
    "dashboard": "claimcheck-dashboard",
    "dcat": "python -m claimcheck.emit",
    "jobs": "python -m claimcheck.emit",
}


def test_the_list_of_commands_is_not_empty():
    """The tests below are made from this list, so without it they would all vanish."""
    assert {"relate", "validate", "dashboard", "scaffold"} <= set(COMMANDS)


def test_the_command_claimcheck_checks_the_claims():
    """This is what somebody types first after the install."""
    settings = tomllib.loads((PACKAGE.parent / "pyproject.toml").read_text(encoding="utf-8"))
    module, name = settings["project"]["scripts"]["claimcheck"].split(":")
    assert getattr(importlib.import_module(module), name) is relate.main


@pytest.mark.parametrize("name", COMMANDS)
def test_help_explains_the_command(name, capsys):
    main = importlib.import_module(f"claimcheck.{name}").main
    with pytest.raises(SystemExit) as end:
        main(["--help"])
    text = capsys.readouterr().out
    assert end.value.code == 0
    assert text.startswith(f"usage: {NAMED.get(name, f'python -m claimcheck.{name}')} [-h]")


@pytest.mark.parametrize(
    "name, option",
    [
        ("belief", "--owner-root=."),
        ("dashboard", "--port=1"),
        ("emit", "--list"),
        ("grading", "--check"),
        ("graph", "--owner-root=."),
        ("psdi", "--check"),
        ("relate", "--require-figures"),
        ("rocrate", "--check"),
    ],
)
def test_an_option_may_stand_between_the_folder_and_the_file(name, option, tmp_path):
    pytest.importorskip({"graph": "rdflib", "psdi": "pyshacl"}.get(name, "json"))
    main = importlib.import_module(f"claimcheck.{name}").main
    # Nothing is in the folder, so each of them stops, but only after it has understood the command line.
    assert isinstance(main([str(tmp_path), option, str(tmp_path / "out")]), int)


@pytest.mark.parametrize("name", ["graph", "dcat", "evi", "corpus", "jobs", "psdi", "rocrate"])
def test_a_command_without_its_packages_says_what_to_install(name, tmp_path):
    """`None` in `sys.modules` makes an import fail as if the package were not installed."""
    extra = name if name in ("psdi", "rocrate") else "graph"
    (tmp_path / "context.toml").write_text('[project]\nname = "x"\n')
    code = (
        "import runpy, sys\n"
        "sys.modules.update(rdflib=None, pyshacl=None, rocrate=None, rocrate_validator=None)\n"
        f"runpy.run_module('claimcheck.{name}', run_name='__main__')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONPATH": str(PACKAGE.parent)},
    )
    assert r.returncode == 2, r.stderr
    assert r.stderr.startswith("error: ") and len(r.stderr.splitlines()) == 1
    assert r.stderr.endswith(f"{install_hint(extra)}\n")


@pytest.mark.parametrize("name", COMMANDS)
def test_an_unknown_option_is_an_error_and_writes_nothing(name, tmp_path, monkeypatch):
    """It must not be taken for the name of a folder or a file."""
    monkeypatch.chdir(tmp_path)
    main = importlib.import_module(f"claimcheck.{name}").main
    with pytest.raises(SystemExit) as end:
        main(["--no-such-option"])
    assert end.value.code == 2
    assert not list(tmp_path.iterdir())
