"""What `--serve` shows and where it listens. Who may use it is in test_dashboard_security.py."""

from __future__ import annotations

import contextlib
import html
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest
from _dash import claims_doc, command_line, no_llm_env, project, serving, snakemake_lock, stub_claude
from _snakemake import snakemake_cmd, why_not

from claimcheck import dashboard as D

REPO = Path(__file__).resolve().parents[1]


# ── where it listens ─────────────────────────────────────────────────────────


@pytest.fixture
def served(monkeypatch):
    """Runs `main(["<root>", "--serve", ...])` without listening anywhere but loopback.
    Returns the arguments `create_server` was given and lets the server stop at once."""
    calls: list[dict] = []
    real = D.create_server

    def fake(root, port=8765, host="127.0.0.1", **kw):
        calls.append({"host": host, **kw})
        server = real(root, port=0, host="127.0.0.1", **kw)

        def stop(*_a, **_k):
            raise KeyboardInterrupt

        monkeypatch.setattr(server, "serve_forever", stop)
        return server

    monkeypatch.setattr(D, "create_server", fake)
    return calls


def test_binding_beyond_loopback_warns_in_plain_words_and_loopback_does_not(tmp_path, served, capsys):
    """The dashboard has no login. Whoever can reach the address can use it."""
    root = project(tmp_path / "p")
    for host in ("127.0.0.1", "localhost", "LOCALHOST", "127.0.0.3"):
        assert D.main([str(root), "--serve", "--host", host]) == 0
        out = capsys.readouterr()
        assert "live dashboard ->" in out.out
        assert "warning" not in (out.out + out.err).lower(), host

    for host in ("0.0.0.0", "10.1.2.3", "box.lab.example"):
        assert D.main([str(root), "--serve", "--host", host]) == 0
        err = capsys.readouterr().err
        assert err.lower().startswith("warning") and host in err
        assert re.search(r"ssh -L \d+:127\.0\.0\.1:\d+ ", err), "it must say what to do instead"
        assert "no login" in err
    assert [c["host"] for c in served] == [
        "127.0.0.1",
        "localhost",
        "LOCALHOST",
        "127.0.0.3",
        "0.0.0.0",
        "10.1.2.3",
        "box.lab.example",
    ]


def test_allow_host_reaches_the_server_from_the_command_line(tmp_path, served, capsys):
    root = project(tmp_path / "p")
    D.main([str(root), "--serve", "--allow-host", "a.example", "--allow-host", "10.0.0.5"])
    assert list(served[0]["allow_hosts"]) == ["a.example", "10.0.0.5"]
    # A wildcard bind answers to no name of its own, and says so unless one was given.
    capsys.readouterr()
    D.main([str(root), "--serve", "--host", "0.0.0.0"])
    assert "--allow-host" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        D.main([str(root), "--serve", "--allow-host", "http://a.example/"])
    assert exc.value.code == 2 and "--allow-host" in capsys.readouterr().err


def _launchers() -> list[Path]:
    return sorted((REPO / "tutorials").glob("*/start_tutorial.py"))


def _loaded(launcher: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"launch_{launcher.parent.name}", launcher)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _help(argv: list[str]) -> str:
    r = subprocess.run(
        [sys.executable, *argv, "--help"],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO), "COLUMNS": "200"},
    )
    assert r.returncode == 0, r.stderr
    return re.sub(r"\s+", " ", r.stdout)


def test_no_help_text_recommends_listening_on_every_address():
    assert len(_launchers()) == 1
    for argv in (["-m", "claimcheck.dashboard"], *([str(p)] for p in _launchers())):
        text = _help(argv)
        assert "0.0.0.0" not in text, argv
        assert "ssh -L 8765:127.0.0.1:8765" in text, argv
        assert "--allow-host" in text, argv


@pytest.mark.parametrize("launcher", _launchers(), ids=lambda p: p.parent.name)
def test_a_tutorials_readme_names_only_options_that_its_launcher_has(launcher):
    lines = [x for x in (launcher.parent / "README.md").read_text().splitlines() if "start_tutorial.py" in x]
    told = {
        o
        for code in re.findall(r"`([^`]*)`", " ".join(lines))
        if code.startswith("--") or "start_tutorial.py" in code
        for o in re.findall(r"--[a-z-]+", code)
    }
    assert told and [o for o in told if o not in _help([str(launcher)])] == []


@pytest.mark.parametrize("launcher", _launchers(), ids=lambda p: p.parent.name)
def test_the_tutorial_launchers_pass_allow_host_on(launcher, monkeypatch):
    """A launcher that takes --host but not --allow-host starts a server no browser can use."""
    mod = _loaded(launcher)
    ran: list[list[str]] = []

    def fake_run(cmd, *a, **k):
        ran.append([str(x) for x in cmd])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(launcher),
            "--no-open",
            "--no-mcp",
            "--host",
            "10.0.0.5",
            "--allow-host",
            "a.example",
            "--allow-host",
            "b.example",
        ],
    )
    mod.main()
    serve = [c for c in ran if "--serve" in c]
    assert len(serve) == 1, ran
    got = [serve[0][i + 1] for i, x in enumerate(serve[0]) if x == "--allow-host"]
    assert got == ["a.example", "b.example"]
    assert serve[0][serve[0].index("--host") + 1] == "10.0.0.5"


@pytest.mark.parametrize("launcher", _launchers(), ids=lambda p: p.parent.name)
def test_a_tutorial_that_cannot_run_is_not_called_ready(launcher, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CLAIMCHECK_FORCE_FALLBACK", "1")
    mod = _loaded(launcher)
    monkeypatch.setattr(mod, "TUTORIAL_DIR", tmp_path)
    (tmp_path / "context.toml").write_text("[project\n")
    assert mod.main(["--no-serve", "--no-mcp", "--no-open"]) != 0
    said = capsys.readouterr()
    assert "ready" not in said.out and "context.toml" in said.err


@pytest.mark.parametrize("launcher", _launchers(), ids=lambda p: p.parent.name)
def test_a_reset_leaves_nothing_of_the_old_claims(launcher, tmp_path):
    """`verdicts.jsonl` remembers them, and would warn about a new claim with an old id."""
    (tmp_path / "data").mkdir()
    for name in ("data/rolls.csv", "verdicts.jsonl", "context.toml"):
        (tmp_path / name).write_text("old\n")
    _loaded(launcher)._reset_tutorial(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["context.toml"]
    assert "old" not in (tmp_path / "context.toml").read_text()


# ── before the first results, and with --stages ──────────────────────────────


def test_serve_starts_before_the_first_results_and_can_make_them(tmp_path, monkeypatch):
    """The dashboard is the thing a new user opens first."""
    no_llm_env(monkeypatch)
    monkeypatch.setenv("CLAIMCHECK_FORCE_FALLBACK", "1")
    stub_claude(tmp_path / "bin", monkeypatch)
    root = project(tmp_path / "p")
    (root / "results" / "claims.json").unlink()
    (root / "results").rmdir()

    with command_line([str(root)], cwd=tmp_path) as c:
        first = c.get("/")
        assert first.status == 200
        assert "btn-init-build" in first.text and "PIPELINE RUNNING" not in first.text
        r = c.post("/api/run-snakemake", {"target": "all"})
        assert r.status == 200, r.text
        built = c.get("/").text
        assert "id='claim-D1'" in built and "btn-init-build" not in built


# ── when there are no results to show: a run in progress, or not ─────────────

BUTTON = "id='btn-init-build'"
SNAPSHOT = "id='claim-D1'"
RUNNING = "PIPELINE RUNNING"
RELOADS = "http-equiv='refresh'"


@pytest.mark.parametrize(
    "left", [".snakemake/log/2026-12-29T100000.snakemake.log", "figures/.gitkeep", "results/notes.csv"]
)
def test_a_first_build_that_failed_leaves_the_button_and_says_why(tmp_path, monkeypatch, left):
    """What a failed run leaves behind is not a run in progress. A page that took it for one
    would reload for ever and have no button."""
    no_llm_env(monkeypatch)
    monkeypatch.setenv("CLAIMCHECK_FORCE_FALLBACK", "1")
    root = project(tmp_path / "p")
    (root / "results" / "claims.json").unlink()
    data = root / "data" / "rolls.csv"
    data.rename(root / "data" / "mislaid.csv")
    with serving(root) as c:
        assert BUTTON in c.get("/").text
        failed = c.post("/api/run-snakemake", {"target": "all"})
        assert failed.status == 400 and "rolls.csv" in failed.json["error"]
        (root / left).parent.mkdir(parents=True, exist_ok=True)
        (root / left).write_text("")
        (root / ".snakemake" / "locks").mkdir(parents=True, exist_ok=True)  # it stays, empty

        page = c.get("/").text
        assert RUNNING not in page and RELOADS not in page and BUTTON in page
        assert "results/claims.json" in page, "it must say what is missing"
        assert c.get("/api/status").json["pipeline_running"] is False

        (root / "data" / "mislaid.csv").rename(data)
        assert c.post("/api/run-snakemake", {"target": "all"}).status == 200
        assert SNAPSHOT in c.get("/").text


def test_the_page_follows_a_real_snakemake_run(tmp_path):
    """Snakemake deletes the old output before a job runs, and when the job fails there is no new one. So a missing
    file can mean a run that is going on or one that has failed. The lock files of Snakemake tell which. They are not
    a public part of it and may change, so the test runs the real program."""
    cmd = snakemake_cmd()
    if cmd is None:
        pytest.skip(why_not())
    root = project(tmp_path / "p")
    claims = root / "results" / "claims.json"
    (root / "saved.json").write_text(claims.read_text())
    (root / "Snakefile").write_text(
        "rule all:\n    input: 'results/claims.json'\n"
        "rule claims:\n    output: 'results/claims.json'\n"
        "    shell: 'touch started; while [ ! -e go ]; do sleep 0.05; done; test ! -e fail; cp saved.json {output}'\n"
    )

    @contextlib.contextmanager
    def a_run():
        """Start Snakemake and go on once its job has begun, when the old file is gone. The job ends after that."""
        proc = subprocess.Popen(
            [*cmd, "-c1", "-F"],
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(1200):
                if (root / "started").exists():
                    break
                assert proc.poll() is None, "snakemake ended before the job began"
                threading.Event().wait(0.05)
            assert not claims.exists()
            yield
            (root / "go").touch()
            proc.wait(60)
        finally:
            (root / "go").touch()
            proc.wait(60)
            for name in ("started", "go"):
                (root / name).unlink(missing_ok=True)

    def look(c) -> tuple[str, bool]:
        return c.get("/").text, c.get("/api/status").json.get("pipeline_running", False)

    with serving(root) as had_a_page:
        assert SNAPSHOT in had_a_page.get("/").text
        with a_run(), serving(root) as new:
            page, running = look(had_a_page)
            assert running and RUNNING in page and RELOADS in page and SNAPSHOT in page
            page, running = look(new)
            assert running and RUNNING in page and RELOADS in page and BUTTON not in page
        page, running = look(had_a_page)
        assert not running and RUNNING not in page and RELOADS not in page and SNAPSHOT in page

        (root / "fail").touch()
        with a_run():
            assert RUNNING in had_a_page.get("/").text
        assert not claims.exists(), "Snakemake removes the output of a job that failed"
        page, running = look(had_a_page)
        assert not running and RUNNING not in page and RELOADS not in page
        assert BUTTON in page and "results/claims.json" in page and SNAPSHOT not in page


def test_a_lock_left_by_a_killed_run_need_not_be_for_ever(tmp_path):
    """The page cannot tell it from a run in progress, so it says what removes it."""
    first = project(tmp_path / "tutorials" / "T001_one")
    second = project(tmp_path / "tutorials" / "T002_two")
    for t in (first, second):
        (t / "Snakefile").write_text("rule all:\n    input: []\n")
    with serving(first) as c:
        assert SNAPSHOT in c.get("/").text
        for t in (first, second):
            (t / "results" / "claims.json").unlink()
        with snakemake_lock(first), snakemake_lock(second):
            for path, snapshot in (("/", True), ("/?exp=T002_two", False)):
                page = c.get(path).text
                assert RUNNING in page and "snakemake --unlock" in page, path
                assert (SNAPSHOT in page) is snapshot
        for path in ("/", "/?exp=T002_two"):
            page = c.get(path).text
            assert RUNNING not in page and BUTTON in page, path


@pytest.mark.parametrize("name", ["results/claims.json", "results/proposals.json", "figures/claims/index.json"])
@pytest.mark.parametrize("content", [b'{"cut off', b'{"name": "caf\xe9"}'], ids=["cut-off", "not-UTF-8"])
def test_a_file_that_is_not_json_is_named_and_is_not_a_run(tmp_path, name, content):
    """claimcheck replaces these files whole, so a broken one will not repair itself while the page waits."""
    root = project(tmp_path / "<p>")
    with serving(root) as c:
        assert SNAPSHOT in c.get("/").text
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(content)
        page = c.get("/").text
        assert RUNNING not in page and RELOADS not in page and BUTTON in page
        assert f"{name} is not valid JSON" in page and SNAPSHOT not in page
        assert "<p>/" not in page, "the path in the message is text"


@pytest.mark.parametrize(
    "name, content, said",
    [
        ("stages.toml", "title =", "stages.toml is not valid TOML: "),
        ("stages.toml", '[[stages]]\ntotal_tasks = "many"\n', "stages.toml: `total_tasks` must be a whole number"),
        ("stages.toml", "[[stages]]\nconcurrency = [4]\n", "stages.toml: `concurrency` must be a whole number"),
        ("results/claims.json", '{"relationships": [', "claims.json is not valid JSON: "),
        ("results/claims.json", "[]", "claims.json does not hold a JSON object"),
    ],
)
def test_a_mistake_in_a_file_is_one_line_and_the_live_page_says_it_too(tmp_path, capsys, name, content, said):
    root = project(tmp_path / "p")
    (root / name).write_text(content)
    assert D.main([str(root)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1 and said in err
    with serving(root) as c:
        page = c.get("/")
        assert page.status == 200 and BUTTON in page.text and said in html.unescape(page.text)
        assert c.get("/api/status").json["ok"] is True


@pytest.mark.parametrize("state", ["cut off", "not readable", "not writable"])
def test_serve_starts_whatever_state_the_results_are_in(tmp_path, state):
    """The project may belong to somebody else, or lie on a disk that cannot be written. The page shows the claims if
    they can be read, and else the reason."""
    root = project(tmp_path / "p")
    results = root / "results"
    if state == "cut off":
        (results / "claims.json").write_text('{"cut off')
    (results if state == "not writable" else results / "claims.json").chmod(
        {"cut off": 0o644, "not readable": 0, "not writable": 0o555}[state]
    )
    if state == "not readable" and os.access(results / "claims.json", os.R_OK):
        pytest.skip("this user reads every file")
    try:
        with command_line([str(root)], cwd=tmp_path) as c:
            page = c.get("/").text
        assert SNAPSHOT in page if state == "not writable" else BUTTON in page and "results/claims.json" in page
    finally:
        results.chmod(0o755)


def test_the_commands_on_the_page_work_for_a_folder_with_a_space_in_its_name(tmp_path):
    root = project(tmp_path / "my project")
    page = html.unescape(D.render(root, inline_figures=False))
    lines = [x for x in page.splitlines() if "claimcheck.dashboard" in x and x.endswith("--serve --open")]
    lines += [
        x for x in re.sub(r"<[^>]+>", "\n", page).splitlines() if "mcp add" in x and "claimcheck.mcp_server" in x
    ]
    assert len(lines) == 3 and all(str(root) in shlex.split(x) for x in lines), lines


@pytest.mark.parametrize(
    "argv, said",
    [
        (["p", "--serve", "--host", "::1"], "cannot listen on ::1"),
        (["p", "--stages", "typo.toml"], "there is no file typo.toml"),
        (["p", "--serve", "--stages", "typo.toml"], "there is no file typo.toml"),
        (["--multi", "p", "--serve"], "--multi"),
        (["--multi", "p", "--stages", "stages.toml"], "--multi"),
    ],
)
def test_an_option_that_cannot_be_used_is_an_error(tmp_path, monkeypatch, capsys, argv, said):
    project(tmp_path / "p")
    (tmp_path / "stages.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(D._DashboardServer, "serve_forever", lambda self: None)
    with pytest.raises(SystemExit) as exc:
        D.main([*argv, "--port", "0"])
    assert exc.value.code == 2 and said in capsys.readouterr().err


def test_a_directory_that_does_not_exist_is_an_error_not_an_empty_dashboard(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        D.main([str(tmp_path / "typo"), "--serve", "--port", "0"])
    assert exc.value.code == 2 and "typo" in capsys.readouterr().err


#: The server sends a figure's bytes as they are, so a header and a label will do.
_PNG = b"\x89PNG\r\n\x1a\n"


def test_serve_uses_the_stages_file_it_was_given(tmp_path):
    """The live page needs it too: for the progress bar, and for the figures of the experiments
    that it links."""
    root = project(tmp_path / "p")
    sim = tmp_path / "sim"
    (sim / "figures").mkdir(parents=True)
    (sim / "figures" / "trace.png").write_bytes(_PNG)
    where = tmp_path / "elsewhere"
    where.mkdir()
    (where / "my_stages.toml").write_text(
        f'[[stages]]\nid = "s1"\nlabel = "Stage one: titration"\ntotal_tasks = 4\nexperiment = "{sim}"\n'
    )

    with command_line([str(root), "--stages", "my_stages.toml"], cwd=where) as c:
        page = c.get("/").text
        assert "Stage one: titration" in page
        src = re.findall(r"src='(/figures/sim/[^']+)'", page)
        assert len(src) == 1 and c.get(src[0]).body == _PNG
    with command_line([str(root)], cwd=where) as c:
        assert "Stage one: titration" not in c.get("/").text
        assert c.get(src[0]).status == 404


def test_the_stages_file_goes_with_its_project_under_both_addresses(tmp_path):
    """The bar of tutorials links the project the server was started with as `/?exp=<name>`."""
    first = project(tmp_path / "tutorials" / "T001_one")
    second = project(tmp_path / "tutorials" / "T002_two")
    for t in (first, second):
        (t / "Snakefile").write_text("rule all:\n    input: []\n")
        (t / "figures" / "claims").mkdir(parents=True)
        (t / "figures" / "claims" / "D1.png").write_bytes(_PNG + t.name.encode())
    (tmp_path / "sim" / "figures").mkdir(parents=True)
    (tmp_path / "sim" / "figures" / "trace.png").write_bytes(_PNG)
    stages = tmp_path / "my_stages.toml"
    stages.write_text(
        f'[[stages]]\nid = "s1"\nlabel = "Stage one: titration"\ntotal_tasks = 4\nexperiment = "{tmp_path / "sim"}"\n'
    )
    for built in (True, False):  # and before the first results, when the stages are all there is
        with serving(first, stages_path=stages) as c:
            for path in ("/", "/?exp=T001_one"):
                page = c.get(path).text
                assert "Stage one: titration" in page, (path, built)
                (src,) = re.findall(r"src='(/figures/sim/[^']+)'", page)
                assert c.get(html.unescape(src)).body == _PNG, (path, built)
            assert "Stage one: titration" not in c.get("/?exp=T002_two").text, "it is not that one's"
            assert c.get("/figures/claims/D1.png?exp=T002_two").body == _PNG + b"T002_two"
        (first / "results" / "claims.json").unlink(missing_ok=True)

    # Another tutorial is there to be built, so without results it gets the button, stages or not.
    (second / "results" / "claims.json").unlink()
    (second / "stages.toml").write_text(stages.read_text())
    with serving(first) as c:
        assert BUTTON in c.get("/?exp=T002_two").text


# ── simulation figures ───────────────────────────────────────────────────────


def _sim_png(tag: str) -> bytes:
    return _PNG + tag.encode()


def test_a_simulation_figure_keeps_its_address_when_a_newer_one_appears(tmp_path):
    """A run can add a figure after the page was sent and before the browser asks for its pictures. Each picture must
    still be the one that its caption names."""
    root = project(tmp_path / "p")
    figs = root / "figures"
    (figs / "deep").mkdir(parents=True)
    for i, name in enumerate(("runA.png", "runB.png", "deep/runA.png")):
        (figs / name).write_bytes(_sim_png(name))
        os.utime(figs / name, (1_700_000_000 + i, 1_700_000_000 + i))

    def shown(page: str) -> dict[str, str]:
        cards = re.findall(r"<img src='(/figures/sim/[^']+)' alt='[^/']+/([^']+)'", page)
        return {name: src for src, name in cards}

    with serving(root) as c:
        before = shown(c.get("/").text)
        assert set(before) == {"runA.png", "runB.png", "deep/runA.png"}
        (figs / "runC.png").write_bytes(_sim_png("runC.png"))
        for name, src in before.items():
            assert c.get(src).body == _sim_png(name), f"{name}'s address now shows something else"
        after = shown(c.get("/").text)
        assert len(set(after.values())) == 4
        assert {n: s for n, s in after.items() if n in before} == before

        # An address goes on meaning its own figure after that figure is gone.
        (figs / "runB.png").unlink()
        gone = c.get(before["runB.png"])
        assert gone.status == 404 and _PNG not in gone.body
        assert c.get(before["runA.png"]).body == _sim_png("runA.png")

        for bad in (
            "/figures/sim/0.png",
            "/figures/sim/99.png",
            "/figures/sim/..%2Fcontext.toml",
            "/figures/sim/" + "0" * 16 + ".png",
        ):
            assert c.get(bad).status == 404, bad


def test_two_experiments_of_the_same_name_do_not_share_a_figure_address(tmp_path):
    root = project(tmp_path / "p")
    text = ""
    for i, parent in enumerate(("x", "y")):
        exp = tmp_path / parent / "run"
        (exp / "figures").mkdir(parents=True)
        (exp / "figures" / "trace.png").write_bytes(_sim_png(parent))
        text += f'[[stages]]\nid = "s{i}"\nlabel = "S{i}"\nexperiment = "{exp}"\n\n'
    (root / "stages.toml").write_text(text)
    with serving(root) as c:
        page = c.get("/").text
        srcs = re.findall(r"src='(/figures/sim/[^']+)'", page)
        assert {c.get(s).body for s in srcs} == {_sim_png("x"), _sim_png("y")}
        # The "latest results" list links to the card of the same figure.
        links = re.findall(r"href='#(sim-fig-[^']+)'", page)
        assert len(links) == 2 and set(links) == set(re.findall(r"id='(sim-fig-[^']+)'", page))


# ── the campaign index ───────────────────────────────────────────────────────


def test_the_campaign_index_counts_open_questions_not_all_questions(tmp_path):
    from claimcheck import propose as P

    root = project(tmp_path / "p")
    doc = P.refresh_questions(root)
    total = doc["n_questions"]
    assert total >= 2, "the fixture needs questions for the count to mean something"

    def index_count() -> int:
        out = D.build_multi([root], tmp_path / "site").read_text()
        m = re.search(r"OPEN QUESTIONS: (\d+)", out)
        assert m is not None
        return int(m.group(1))

    def page_count() -> int:
        m = re.search(r"OPEN QUESTIONS: (\d+)", D.render(root))
        assert m is not None
        return int(m.group(1))

    assert index_count() == page_count() == total
    ids = [q["id"] for q in json.loads((root / "results" / "proposals.json").read_text())["questions"]]
    for i, qid in enumerate(ids, 1):
        P.record_answer(root, qid, "Do it again.", rebuild_dashboard=False)
        assert index_count() == page_count() == total - i

    # Without that file the questions come from the verdicts, on the page and in the index.
    (root / "results" / "proposals.json").unlink()
    assert index_count() == page_count() == total


def test_each_claim_has_its_own_card_and_the_index_links_to_it(tmp_path):
    """A claim can do without an id, and two ids can differ in nothing but characters that a link cannot have."""
    row = claims_doc()["relationships"][0]
    rows = [row | {"id": "rate/x"}, row | {"id": "rate x"}, {k: v for k, v in row.items() if k != "id"}]
    root = project(tmp_path / "p", claims=claims_doc(relationships=rows))
    index = D.build_multi([root], tmp_path / "site")
    page = (index.parent / "p.html").read_text()
    cards = re.findall(r"<section class='card' id='(claim-[^']+)'>", page)
    assert len(set(cards)) == 3
    assert re.findall(r"href='p.html#([^']+)'", index.read_text()) == cards
    assert set(re.findall(r"href='#(claim-[^']+)'", page)) == set(cards)


def test_a_project_folder_called_index_keeps_its_page(tmp_path):
    index = D.build_multi([project(tmp_path / "index")], tmp_path / "site")
    assert "href='index_2.html'" in index.read_text() and (index.parent / "index_2.html").is_file()
