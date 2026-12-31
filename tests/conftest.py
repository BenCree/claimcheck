"""Two rules for every test in this folder: no test uses the network, and on GitHub no test is skipped unnoticed.

A test that needs a server fails when that server is down, and says nothing about claimcheck. A skipped test checks
nothing, and pytest still reports success.
"""

from __future__ import annotations

import io
import ipaddress
import os
import socket
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# the network
# ---------------------------------------------------------------------------

CONTEXT_URL = "https://w3id.org/ro/crate/1.1/context"
CONTEXT_FILE = Path(__file__).parent / "fixtures" / "contexts" / "ro-crate-1.1.context.jsonld"

_outside: list[str] = []


def _is_loopback(host) -> bool:
    """Whether `host` is this computer."""
    name = os.fsdecode(host or "localhost")
    try:
        return name == "localhost" or ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False  # some other name, and looking it up already asks the network


def _refuse_the_network(event: str, args: tuple) -> None:
    """Stop a test that opens a connection, sends a packet or looks up a name anywhere but on this computer.

    Python reports these events to a hook before it acts on them, whoever asks and however early. Replacing functions
    of `socket` in a fixture would come too late for an import, and it is easy to forget one, such as `connect_ex` or
    `sendto`. Three things stay unseen: a program that a test starts, a C library that opens its own connections, and
    `socket.connect` with a name that nobody can resolve. `strace -f` shows them.
    """
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        sock, address = args
        if not address or sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        host = address[0]
    elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        host = args[0]
    elif event == "socket.getnameinfo":
        host = args[0][0]
    else:
        return
    if not _is_loopback(host):
        _outside.append(str(host))
        raise RuntimeError(f"a test tried to reach {host}, and no test here may use the network")


sys.addaudithook(_refuse_the_network)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown():
    """Fail the test that tried, also when the code it called caught the error and went on."""
    try:
        return (yield)
    finally:
        if _outside:
            hosts = ", ".join(sorted(set(_outside)))
            _outside.clear()
            pytest.fail(
                f"this test, or an import or fixture before it, tried to reach the network: {hosts}", pytrace=False
            )


@pytest.fixture(scope="session", autouse=True)
def _ro_crate_context_from_a_file(tmp_path_factory):
    """Answer the one request that `roc-validator` makes on every run, for the list of RO-Crate terms, from a file.

    It has no setting for a local copy. Its cache moves to a temporary folder, or it would keep our answer in the
    user's own `~/.cache` and read later ones from there.
    """
    try:
        import requests
        import urllib3
    except ImportError:  # without these two packages nothing asks
        yield
        return
    fetch = requests.adapters.HTTPAdapter.send

    def send(adapter, request, **options):
        if request.url != CONTEXT_URL:
            return fetch(adapter, request, **options)
        return adapter.build_response(
            request,
            urllib3.HTTPResponse(
                io.BytesIO(CONTEXT_FILE.read_bytes()),
                headers={"Content-Type": "application/ld+json"},
                status=200,
                preload_content=False,
            ),
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(requests.adapters.HTTPAdapter, "send", send)
        mp.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("cache")))
        mp.setenv("ROCRATE_VALIDATOR_AUTO_WARM", "0")  # or it fetches the page of the profile first
        yield


# ---------------------------------------------------------------------------
# skips
# ---------------------------------------------------------------------------

#: The tests that may be skipped after `pip install -e ".[dev]"`, each with words that the reason has to contain.
ALLOWED_SKIPS = {
    "tests/test_bedroc.py::test_it_agrees_with_rdkit_calcbedroc": "rdkit",
    "tests/test_dashboard.py::test_an_opened_browser_does_not_hold_the_callers_pipes": "the Linux opener",
    "tests/test_dashboard.py::test_check_claims_opens_the_dashboard_only_when_asked": "the Linux opener",
    "tests/test_dashboard.py::test_dashboard_cli_open_launches_the_opener_when_display_present": "the Linux opener",
    "tests/test_figures_default_look.py::"
    "test_without_a_style_the_figures_are_the_ones_drawn_before_styles_existed": "PNG bytes are not comparable",
    "tests/test_launchcheck.py::test_remote_listing_skips_broken_symlinks": "has to be Linux",
    "tests/test_launchcheck.py::test_the_remote_listing_finds_files_with_spaces_and_sizes": "has to be Linux",
    "tests/test_launchcheck.py::test_two_stars_reach_all_folders_below_on_both_machines": "has to be Linux",
    "tests/test_namespace.py::test_the_iris_actually_resolve": "the redirect is not registered yet",
    "tests/test_open_ranges_emit.py::test_orjson_reads_the_croissant_file": "orjson",
    "tests/test_psdi.py::test_the_vendored_subset_is_the_whole_shapes_graph": "no upstream copy",
}

_skipped: set[tuple[str, str]] = set()


def _note_a_skip(report) -> None:
    """Remember which test was skipped, and why."""
    if report.skipped:
        why = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        _skipped.add((report.nodeid, why))


def pytest_runtest_logreport(report):
    _note_a_skip(report)


def pytest_collectreport(report):
    """`pytest.importorskip` at the top of a file skips the whole file before it has any tests, so the function above
    does not hear of it."""
    _note_a_skip(report)


def _unlisted_skips() -> list[str]:
    """The skips that make this run fail. `CLAIMCHECK_NO_UNEXPECTED_SKIPS=1` asks for that, and the workflow on GitHub
    sets it."""
    if os.environ.get("CLAIMCHECK_NO_UNEXPECTED_SKIPS") != "1":
        return []
    return sorted(
        f"{test}: {why}" for test, why in _skipped if not (test in ALLOWED_SKIPS and ALLOWED_SKIPS[test] in why)
    )


def pytest_sessionfinish(session):
    if _unlisted_skips() and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    if unlisted := _unlisted_skips():
        terminalreporter.section(
            "skipped, and not in ALLOWED_SKIPS (tests/conftest.py): this run fails", red=True, bold=True
        )
        for line in unlisted:
            terminalreporter.write_line(line)
