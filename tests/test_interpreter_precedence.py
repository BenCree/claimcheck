"""Which Python the rules of claimcheck run with, and who decides.

The variable CLAIMCHECK_PY comes first, then a `PY` that the project sets for its own rules, and last the Python that
claimcheck finds by itself. A project may need an older Python for its own rules, and claimcheck cannot run with that,
because it needs `tomllib`, which came with Python 3.11.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

from claimcheck import workflow

REPO = Path(__file__).resolve().parents[1]
SMK = REPO / "claimcheck" / "workflow" / "claims.smk"


@pytest.fixture(scope="module")
def source() -> str:
    return SMK.read_text()


@pytest.fixture(scope="module")
def assignment(source: str) -> str:
    """The one line that sets `_PY`. The tests read it as text, because only Snakemake can run this file."""
    matches = [line.strip() for line in source.splitlines() if re.match(r"^_PY\s*=", line.strip())]
    assert len(matches) == 1, f"expected exactly one _PY assignment, got {matches}"
    return matches[0]


def test_claimcheck_py_is_consulted_at_all(assignment: str) -> None:
    assert "CLAIMCHECK_PY" in assignment


def test_claimcheck_py_beats_the_inherited_py_global(assignment: str) -> None:
    """A project cannot give up its `PY`, because that would change the command of every rule that uses it, and
    Snakemake would run them all again. So the variable has to win."""
    position_env = assignment.index("CLAIMCHECK_PY")
    position_global = assignment.index('globals().get("PY")')
    assert position_env < position_global, assignment


def test_the_py_global_is_still_honoured(assignment: str) -> None:
    """Projects that set `PY` rely on it."""
    assert 'globals().get("PY")' in assignment


def test_the_probe_remains_the_last_resort(assignment: str) -> None:
    """Without the two others, claimcheck looks for a Python that has the packages for its output formats."""
    assert "interpreter()" in assignment
    assert assignment.index("interpreter()") > assignment.index('globals().get("PY")')


def test_os_is_imported_under_the_underscore_convention(source: str) -> None:
    """The rules become part of the Snakefile of the project, and so does every name in them. The underscore keeps ours
    apart from the names of the project."""
    assert "import os as _os" in source
    assert not re.search(r"^import os$", source, flags=re.MULTILINE)


def test_the_running_python_is_taken_if_it_can_run_every_rule(monkeypatch):
    """No rule needs more than rdflib. A neighbour with more packages is no reason to leave the Python that the user
    started. The neighbours are there for one that lacks rdflib, and one of them may be too old for claimcheck."""
    monkeypatch.delenv("CLAIMCHECK_PY", raising=False)
    has = {
        sys.executable: {"tomllib", "rdflib"},
        "/old/python3.10": {"rdflib"},
        "/next/door/python": {"tomllib", "rdflib", "mlcroissant"},
    }
    monkeypatch.setattr(workflow, "can_import", lambda py, *modules: set(modules) <= has[py])
    monkeypatch.setattr(workflow, "_siblings", lambda: ["/old/python3.10", "/next/door/python"])
    assert workflow.interpreter() == sys.executable
    has[sys.executable] = {"tomllib"}
    assert workflow.interpreter() == "/next/door/python"


def test_the_python_that_the_user_names_is_not_judged(monkeypatch):
    monkeypatch.setenv("CLAIMCHECK_PY", "/my/python")
    monkeypatch.setattr(workflow, "can_import", lambda py, *modules: False)
    assert workflow.interpreter() == "/my/python"


# ---------------------------------------------------------------------------
# a checkout, or an installed claimcheck
# ---------------------------------------------------------------------------


def test_an_installed_claimcheck_has_no_use_for_the_neighbours(monkeypatch):
    """They cannot import it, and sharing its folder with them would give them the numpy of another Python."""
    monkeypatch.delenv("CLAIMCHECK_PY", raising=False)
    monkeypatch.setattr(workflow, "can_import", lambda py, *modules: py != sys.executable)
    monkeypatch.setattr(workflow, "_siblings", lambda: ["/next/door/python"])
    assert workflow.checkout() == str(REPO) and workflow.interpreter() == "/next/door/python"
    for folder in ("/env/lib/python3.15/site-packages", "/usr/lib/python3/dist-packages"):
        monkeypatch.setattr(workflow, "__file__", f"{folder}/claimcheck/workflow/__init__.py")
        assert workflow.checkout() is None and workflow.interpreter() == sys.executable
        assert workflow.interpreter(["/named/python"]) == "/named/python"
    # One that is named has to have claimcheck.
    monkeypatch.setattr(
        workflow, "can_import", lambda py, *modules: py != sys.executable and "claimcheck" not in modules
    )
    assert workflow.interpreter(["/named/python"]) == sys.executable


def test_a_checkout_behind_a_link_keeps_the_name_that_it_was_given(tmp_path, monkeypatch):
    """Snakemake runs a finished rule again if the path in its command changes."""
    (tmp_path / "link").symlink_to(tmp_path)
    monkeypatch.setattr(workflow, "__file__", str(tmp_path / "link" / "claimcheck" / "workflow" / "__init__.py"))
    assert workflow.checkout() == str(tmp_path / "link")
    assert workflow._pipeline_env("python")["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "link")


@pytest.fixture
def installed(tmp_path) -> Path:
    """A copy of claimcheck in a folder with the name that installed packages have, beside a copy of the example.

    The path has a space in it, which is common on a Mac.
    """
    folder = tmp_path / "my env" / "site-packages"
    shutil.copytree(REPO / "claimcheck", folder / "claimcheck", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "examples" / "toy", tmp_path / "toy", ignore=shutil.ignore_patterns(".snakemake"))
    return folder


def test_the_rules_name_the_folder_of_a_checkout_and_not_of_an_installed_claimcheck(installed, tmp_path):
    """The command of a rule also decides whether Snakemake runs it again, so for a checkout it has to stay as it is."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    python = installed.parent / "python"
    python.symlink_to(sys.executable)
    for folder, start in ((REPO, f"PYTHONPATH={REPO} '{python}'"), (installed, f"'{python}'")):
        r = subprocess.run(
            [*sm, "-n", "-p", "--forceall", "all", "belief"],
            cwd=tmp_path / "toy",
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(folder), "CLAIMCHECK_PY": str(python)},
        )
        assert r.returncode == 0, r.stdout + r.stderr
        starts = re.findall(r"((?:PYTHONPATH=\S+ )?'[^']+') -m claimcheck\.", r.stdout)
        assert set(starts) == {start} and len(starts) == r.stdout.count("-m claimcheck."), r.stdout


def test_a_python_without_claimcheck_stops_the_run_before_the_old_verdicts_are_deleted(installed, tmp_path):
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    good, bad = installed.parent / "python", installed.parent / "other"
    good.symlink_to(sys.executable)
    # It has the other project of this name, which has no `relate`.
    bad.write_text('#!/bin/sh\ncase "$*" in *claimcheck.relate*) exit 1;; esac\n')
    bad.chmod(0o755)
    (tmp_path / "toy" / "Snakefile").write_text("from claimcheck.workflow import RULES\n\ninclude: RULES\n")
    verdicts = tmp_path / "toy" / "results" / "claims.json"
    # CLAIMCHECK_PY can also be several words. Those are for bash, and Snakemake lets it stop at a variable that is
    # not set. The scripts of AmberTools and GROMACS that set up an environment can have one.
    (tmp_path / "amber.sh").write_text("echo $NOT_SET\n")
    for words, works in (
        (str(bad), False),
        (f"source {tmp_path / 'amber.sh'} && {shlex.quote(str(good))}", False),
        (str(good), True),
        (f"source /dev/null && {shlex.quote(str(good))}", True),
    ):
        old = verdicts.stat().st_mtime_ns
        r = subprocess.run(
            [*sm, "-c1", "--forceall", "results/claims.json"],
            cwd=tmp_path / "toy",
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(installed), "CLAIMCHECK_PY": words},
        )
        said = r.stdout + r.stderr
        assert (r.returncode == 0) == (verdicts.stat().st_mtime_ns > old) == works, said
        assert (f"{words} cannot import claimcheck. Install it there too" in said) != works, said


def test_a_python_that_works_in_the_rules_of_a_project_works_in_these_too(installed, tmp_path, monkeypatch):
    """Such as a `Path`, or a command that only the `shell.prefix` of the project makes known."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    monkeypatch.delenv("CLAIMCHECK_PY", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(installed))
    (installed.parent / "my-python").symlink_to(sys.executable)
    prefix = f'export PATH="{installed.parent}:$PATH"; '
    for lines, start in (
        (f"PY = Path({sys.executable!r})", workflow.quoted(sys.executable)),
        (f"PY = 'my-python'\nshell.prefix({prefix!r})", "my-python"),
    ):
        (tmp_path / "toy" / "Snakefile").write_text(
            f"from pathlib import Path\n\nfrom claimcheck.workflow import RULES\n\n{lines}\n\ninclude: RULES\n"
        )
        r = subprocess.run([*sm, "-n", "-p", "belief"], cwd=tmp_path / "toy", capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert f"{start} -m claimcheck.belief" in r.stdout


def test_a_container_for_the_whole_snakefile_is_not_for_these_rules(tmp_path):
    """They look for their Python outside. In there a command can fail, after Snakemake has deleted the old results."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    project = tmp_path / "project"
    shutil.copytree(REPO / "examples" / "energy_vs_affinity", project, ignore=shutil.ignore_patterns(".*", "results"))
    (project / "Snakefile").write_text(
        'from claimcheck.workflow import RULES\n\ncontainer: "my.sif"\n\ninclude: RULES\n'
    )
    # These only say their version, and fail when Snakemake wants to run a command in the container.
    for name in ("apptainer", "singularity"):
        (tmp_path / name).write_text('#!/bin/sh\n[ "$1" = --version ] && echo "apptainer version 1.4.0"\n')
        (tmp_path / name).chmod(0o755)
    r = subprocess.run(
        [*sm, "--sdm", "apptainer", "-c2", "check_claims", "belief", "croissant", "graph", "dcat"],
        cwd=project,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO), "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_only_a_path_that_the_shell_could_split_or_change_gets_quotes():
    """Quotes that are not needed would change the commands of finished projects, and Snakemake would run them again."""
    for path in ("/home/me/code", "~/code", "/data/müller", unicodedata.normalize("NFD", "/data/müller"), "/data/งาน"):
        assert workflow.quoted(path) == path
    # The last one is long, because a pattern that fits a letter in two ways would take years for it.
    for path in ("/my code", "/it's", "/a;b", "/a&b", "/$HOME", "/a*", "/a\n", f"/{60 * 'ж'} 1"):
        assert workflow.quoted(path) == shlex.quote(path) != path


def test_a_snakemake_that_does_not_find_claimcheck_stops_the_run(tmp_path, monkeypatch):
    """It can come from another environment, such as one that pipx made. Without the Snakefile the rules that make the
    data would not run, and old data would be judged as if they were new."""
    smk = tmp_path / "snakemake"
    smk.write_text("#!/bin/sh\necho \"ModuleNotFoundError: No module named 'claimcheck'\" >&2\nexit 1\n")
    smk.chmod(0o755)
    monkeypatch.setattr(workflow, "_find_snakemake", lambda py: str(smk))
    (tmp_path / "Snakefile").touch()
    outcome = workflow.run_pipeline(tmp_path)
    assert not outcome["ok"]
    assert outcome["error_summary"] == f"{smk} does not find claimcheck. Install both in one environment."


def test_the_steps_of_a_run_get_the_folder_of_a_checkout_only(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/mine")
    assert workflow._pipeline_env("python")["PYTHONPATH"] == f"{REPO}{os.pathsep}/mine"
    monkeypatch.setattr(workflow, "checkout", lambda: None)
    assert workflow._pipeline_env("python")["PYTHONPATH"] == "/mine"
    monkeypatch.delenv("PYTHONPATH")
    assert "PYTHONPATH" not in workflow._pipeline_env("python")
