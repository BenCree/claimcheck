"""Tests of the checks that the suite does on itself: lint, types, the network, skipped tests and the CI workflow.

A check that has stopped working looks like a check that finds nothing. So each one runs in a small project with this
repository's settings, once on a mistake that it has to stop and once on code that is fine.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import test_style

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path):
    """An empty project with this repository's pytest, ruff and mypy settings."""
    (tmp_path / "tests").mkdir()
    shutil.copy(REPO / "pyproject.toml", tmp_path)
    return tmp_path


def run_pytest(project: Path, *args: str, **env: str) -> tuple[int, str]:
    """Run pytest in `project` and return its exit code and what it printed. The settings of our own run are not passed
    on."""
    inherited = {k: v for k, v in os.environ.items() if not k.startswith(("CLAIMCHECK_", "PYTEST_"))}
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
        cwd=project,
        capture_output=True,
        text=True,
        env={**inherited, **env},
        timeout=120,
    )
    return r.returncode, r.stdout + r.stderr


# ---------------------------------------------------------------------------
# pytest's own settings (pyproject.toml)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "test, setting, says",
    [
        ("@pytest.mark.xfial\ndef test_it():\n    pass\n", "", "'xfial' not found in `markers`"),
        ("def test_it():\n    pass\n", 'testpath = ["tests"]\n', "Unknown config option: testpath"),
        ("@pytest.mark.xfail\ndef test_it():\n    assert False\n", "", "1 failed"),
        ("@pytest.mark.parametrize('x', [])\ndef test_it(x):\n    pass\n", "", "Empty parameter set"),
    ],
    ids=["misspelt marker", "misspelt setting", "failure marked xfail", "empty parametrize"],
)
def test_a_mistake_that_pytest_forgives_by_default_is_an_error(project, test, setting, says):
    (project / "tests" / "test_it.py").write_text("import pytest\n\n\n" + test)
    with (project / "pyproject.toml").open("a") as settings:
        settings.write(setting)  # pytest's table is the last one in the file
    code, out = run_pytest(project)
    assert code not in (0, 5) and says in out, out


# ---------------------------------------------------------------------------
# lint and types (tests/test_style.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def linted(project):
    """A package of one file, with a copy of `test_style.py` to check it."""
    shutil.copy(REPO / "tests" / "test_style.py", project / "tests")
    (project / "claimcheck").mkdir()
    (project / "claimcheck" / "__init__.py").write_text(
        '"""A clean package."""\n\n\ndef one() -> int:\n    """One."""\n    return 1\n'
    )
    return project


def test_the_lint_and_type_checks_pass_clean_code_and_stop_a_fault_each(linted):
    # First clean code. Then one file with an unused import, a wrong layout and a wrong type.
    for tool in ("ruff", "mypy"):
        test_style._run(tool, "--version")  # stops here when the tool is not installed
    code, out = run_pytest(linted)
    assert code == 0 and "4 passed" in out, out
    (linted / "claimcheck" / "planted.py").write_text("import os\n\n\ndef two() -> int:\n    return 'two'\n")
    code, out = run_pytest(linted)
    assert code == 1 and "3 failed, 1 passed" in out, out
    assert "F401" in out and "1 file would be reformatted" in out and "[return-value]" in out, out


def test_a_missing_linter_fails_unless_somebody_asked_for_the_skip(linted):
    """`test_style.py` looks for the tools beside `sys.executable` and on PATH, so both lead nowhere here. The test
    above needs the tools as well, so the setting that allows the skip has to work for it too."""
    (linted / "tests" / "conftest.py").write_text("import sys\nsys.executable = '/nowhere/python'\n")
    shutil.copy(REPO / "tests" / "test_guards.py", linted / "tests")
    need_them = ("-k", "test_style or stop_a_fault_each")
    code, out = run_pytest(linted, *need_them, PATH="")
    assert code == 1 and "5 failed" in out, out
    assert "ruff is neither on PATH" in out and "mypy is neither on PATH" in out
    assert 'pip install -e ".[dev]"' in out, "say what to do about it"
    code, out = run_pytest(linted, *need_them, PATH="", CLAIMCHECK_ALLOW_MISSING_LINTERS="1")
    assert code == 0 and "5 skipped" in out, out


@pytest.fixture
def guarded(project):
    """A project with a copy of `conftest.py`. The tests below write their own test files into it."""
    shutil.copy(REPO / "tests" / "conftest.py", project / "tests")
    return project


# ---------------------------------------------------------------------------
# the network (tests/conftest.py)
# ---------------------------------------------------------------------------

#: Each test but the last one tries to reach the network and swallows the error, as code with a broad `except` does.
#: 192.0.2.1 is an address reserved for documentation, and no name ends in .invalid.
GOES_OUT = """
import socket
import urllib.request

import pytest

AWAY = ("192.0.2.1", 80)
socket.setdefaulttimeout(1)


def swallow(call, *args):
    try:
        call(*args)
    except Exception:
        pass


@pytest.fixture(scope="module")
def early():
    swallow(socket.create_connection, AWAY)


def test_a_module_scoped_fixture(early):
    pass


def test_connect():
    swallow(socket.socket().connect, AWAY)


def test_connect_ex():
    swallow(socket.socket().connect_ex, AWAY)


def test_a_datagram():
    swallow(socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto, b"x", AWAY)


def test_a_lookup():
    swallow(socket.getaddrinfo, "name.invalid", 443)


def test_a_reverse_lookup():
    swallow(socket.getnameinfo, AWAY, 0)


def test_urlopen():
    swallow(urllib.request.urlopen, "http://name.invalid/")


def test_loopback_is_allowed():
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(("localhost", server.getsockname()[1])).close()
"""


def test_a_test_that_goes_out_fails_even_when_the_code_swallowed_it(guarded):
    (guarded / "tests" / "test_out.py").write_text(GOES_OUT)
    code, out = run_pytest(guarded)
    assert code == 1 and "8 passed, 7 errors" in out, out
    assert re.findall(r"ERROR at teardown of (\w+)", out) == [
        "test_a_module_scoped_fixture",
        "test_connect",
        "test_connect_ex",
        "test_a_datagram",
        "test_a_lookup",
        "test_a_reverse_lookup",
        "test_urlopen",
    ], out
    for host in ("192.0.2.1", "name.invalid"):
        assert f"tried to reach the network: {host}" in out, out


def test_a_file_that_goes_out_while_it_is_imported_fails_too(guarded):
    (guarded / "tests" / "test_out.py").write_text(
        "import socket\n\ntry:\n    socket.getaddrinfo('name.invalid', 443)\nexcept Exception:\n    pass\n\n\n"
        "def test_nothing():\n    assert True\n"
    )
    code, out = run_pytest(guarded)
    assert code == 1 and "tried to reach the network: name.invalid" in out, out


# ---------------------------------------------------------------------------
# skips (tests/conftest.py)
# ---------------------------------------------------------------------------


def unlisted(out: str) -> str:
    """What `conftest.py` prints about skips, without pytest's own list of all skips after it."""
    return out.split("this run fails")[1].split("short test summary info")[0]


@pytest.mark.parametrize("how", [(), ("-n", "2")], ids=["one process", "xdist"])
def test_a_skip_nobody_listed_fails_the_run_in_ci(guarded, how):
    """`test_gate.py` is skipped as a whole, as the figure tests are without matplotlib. Pytest reports that in another
    way than the skip of a single test."""
    if how:
        pytest.importorskip("xdist.plugin")  # not `xdist`: pip can leave that folder behind, empty
    (guarded / "tests" / "test_gate.py").write_text(
        "import pytest\n\npytest.importorskip('no_such_package')\n\n\ndef test_gate():\n    assert True\n"
    )
    (guarded / "tests" / "test_rest.py").write_text(
        "import pytest\n\n\ndef test_passes():\n    assert True\n\n\ndef test_skips():\n    pytest.skip('not today')\n"
    )
    code, out = run_pytest(guarded, *how)
    assert code == 0 and "1 passed, 2 skipped" in out, out
    code, out = run_pytest(guarded, *how, CLAIMCHECK_NO_UNEXPECTED_SKIPS="1")
    assert code == 1, out
    assert "tests/test_gate.py: " in unlisted(out) and "no_such_package" in unlisted(out), out
    assert "tests/test_rest.py::test_skips: Skipped: not today" in unlisted(out), out


def test_a_listed_skip_is_allowed_for_the_reason_it_is_listed_with(guarded):
    listed = guarded / "tests" / "test_namespace.py"
    body = "import pytest\n\n\ndef test_passes():\n    assert True\n\n\ndef test_the_iris_actually_resolve():\n    pytest.skip({!r})\n"
    listed.write_text(body.format("the redirect is not registered yet"))
    code, out = run_pytest(guarded, CLAIMCHECK_NO_UNEXPECTED_SKIPS="1")
    assert code == 0 and "1 passed, 1 skipped" in out, out
    listed.write_text(body.format("could not import 'requests'"))
    code, out = run_pytest(guarded, CLAIMCHECK_NO_UNEXPECTED_SKIPS="1")
    assert code == 1 and "could not import 'requests'" in unlisted(out), out


# ---------------------------------------------------------------------------
# the workflow (.github/workflows/ci.yml)
# ---------------------------------------------------------------------------


@pytest.fixture
def jobs() -> dict[str, str]:
    """The jobs of the workflow in their order, name and text. A YAML parser would be a package that nothing else here
    needs."""
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text().split("\njobs:\n")[1]
    parts = re.split(r"^  ([\w-]+):", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_ci_installs_what_contributing_says_on_the_lowest_python_supported(jobs):
    """With another install command, GitHub would test a setup that nobody is told to make."""
    page, settings = (REPO / "CONTRIBUTING.md").read_text(), (REPO / "pyproject.toml").read_text()
    told = re.search(r"^## Set up\n+```bash\n(pip install .+)$", page, re.M)
    lowest = re.search(r'^requires-python = ">=([\d.]+)"$', settings, re.M)
    assert f"- run: {told[1]}\n" in jobs["tests"]
    assert all(f'python: ["{lowest[1]}"' in jobs[name] for name in ("tests", "wheel"))
    assert all("system: [ubuntu, macos]" in jobs[name] for name in ("tests", "wheel")), "README.md names both"


def test_ci_switches_on_the_guard_against_skips(jobs):
    """`conftest.py` looks for exactly this name. A misspelt one is no error, it only leaves the check switched off."""
    assert re.search(r'- run: pytest.*\n +env:\n +CLAIMCHECK_NO_UNEXPECTED_SKIPS: "1"\n', jobs["tests"])


def test_a_file_the_wheel_leaves_out_stops_its_job(jobs, tmp_path):
    """A line in .gitignore is enough to leave a data file out of the package, and building it gives no error. This
    runs the `diff` of the job on a complete copy and on one without a file."""
    check = re.search(r"^ +(diff .+)$", jobs["wheel"], re.M)[1]
    installed = tmp_path / "lib" / "python3" / "site-packages" / "claimcheck"
    shutil.copytree(REPO / "claimcheck", installed, ignore=shutil.ignore_patterns("__pycache__"))

    def run():
        return subprocess.run(
            ["bash", "-ec", check],
            cwd=REPO,
            capture_output=True,
            text=True,
            env={**os.environ, "VIRTUAL_ENV": str(tmp_path)},
        )

    whole = run()
    assert whole.returncode == 0, whole.stdout + whole.stderr
    (installed / "resources" / "psdi" / "psdi-dcat-shacl.ttl").unlink()
    short = run()
    assert short.returncode == 1 and "psdi-dcat-shacl.ttl" in short.stdout, short.stdout + short.stderr


def test_the_last_job_passes_only_when_every_other_one_did(jobs):
    """A branch rule on GitHub can require this one job and no other, so a job that it does not wait for can fail
    unseen."""
    *others, last = jobs
    assert f"needs: [{', '.join(others)}]" in jobs[last] and "if: always()" in jobs[last]
    check = re.search(r"- run: (.+)$", jobs[last], re.M)[1]
    passes = {
        results: subprocess.run(["bash", "-ec", check], env={"RESULTS": results}).returncode == 0
        for results in ("success success", "success failure", "cancelled success", "skipped success")
    }
    assert [results for results, ok in passes.items() if ok] == ["success success"]
