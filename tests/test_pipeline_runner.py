"""How the MCP server and the button on the dashboard run a whole project, with `workflow.run_pipeline`.

An MCP server gets its requests on standard input. A job that reads standard input too would swallow the
next requests, and the client would wait for answers that never come.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

from claimcheck import mcp_server as M
from claimcheck import workflow as W
from claimcheck.bestpractices import __main__ as runner

REPO = Path(__file__).resolve().parents[1]

CONTEXT = (
    '[project]\nname = "runner_demo"\n\n'
    '[[datasets]]\nid = "rolls"\norigin = "computed"\nlevel = "toy"\n'
    'files = ["data/rolls.csv"]\n\n'
    '[[variables]]\ndataset = "rolls"\nname = "face"\nunit = "number"\n\n'
    '[[relationships]]\nid = "D1"\nx = "rolls.face"\ny = "rolls.face"\n'
    'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
)


def _project(root: Path) -> Path:
    (root / "data").mkdir(parents=True)
    (root / "data" / "rolls.csv").write_text("session,face\nS1,6\nS2,5\nS3,6\nS4,5\nS5,6\nS6,5\n")
    (root / "context.toml").write_text(CONTEXT)
    return root


def _mcp_session(root: Path, env: dict[str, str], n_pings: int) -> list[int]:
    """Ask a server for one run, send `n_pings` more requests while it works, and return the ids of all the
    requests that it answered, in order."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "claimcheck.mcp_server", str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
        cwd=str(REPO),
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None
    killer = threading.Timer(90, proc.kill)
    killer.start()
    try:
        # One line first, so the server has read it and nothing else into its own buffer.
        proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "claimcheck_run_snakemake", "arguments": {}},
                }
            )
            + "\n"
        )
        started = root / "started"
        while not started.exists() and proc.poll() is None:
            threading.Event().wait(0.05)
        for i in range(n_pings):
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 100 + i, "method": "ping"}) + "\n")
        proc.stdin.close()
        return [json.loads(line)["id"] for line in proc.stdout]
    finally:
        killer.cancel()
        proc.kill()
        proc.wait(60)
        proc.stdout.close()


def test_a_snakemake_job_that_reads_stdin_does_not_eat_the_mcp_clients_requests(tmp_path):
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    (tmp_path / "Snakefile").write_text(
        "rule all:\n    input: 'eaten.txt'\n"
        "rule reader:\n    output: 'eaten.txt'\n"
        "    shell: 'touch started; timeout 3 cat > {output} || true'\n"
    )
    answered = _mcp_session(tmp_path, {**os.environ, "PYTHONPATH": str(REPO)}, 5)
    assert (tmp_path / "eaten.txt").read_text() == "", "the job read the protocol stream"
    assert answered == [1, 100, 101, 102, 103, 104]


def test_a_snakefile_that_reads_stdin_does_not_eat_them_either(tmp_path):
    """A Snakefile is a program, and the dry run before the run already executes it."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    (tmp_path / "Snakefile").write_text(
        "import sys\nopen('started', 'w').close()\nopen('eaten.txt', 'a').write(sys.stdin.read())\n"
        "rule all:\n    output: 'made.txt'\n    shell: 'touch {output}'\n"
    )
    answered = _mcp_session(tmp_path, {**os.environ, "PYTHONPATH": str(REPO)}, 5)
    assert (tmp_path / "eaten.txt").read_text() == "", "the Snakefile read the protocol stream"
    assert (tmp_path / "made.txt").is_file() and answered == [1, 100, 101, 102, 103, 104]


def test_a_fallback_step_that_reads_stdin_does_not_eat_the_mcp_clients_requests(tmp_path):
    """The same without Snakemake, where the steps are started in another way. The Python of this project is
    a script that first reads all it can from standard input."""
    root = _project(tmp_path / "p")
    eaten = tmp_path / "eaten.txt"
    wrapper = tmp_path / "py"
    wrapper.write_text(
        f"#!/bin/sh\ntouch '{root}/started'\ntimeout 2 cat >> '{eaten}'\nexec '{sys.executable}' \"$@\"\n"
    )
    wrapper.chmod(0o755)
    env = {**os.environ, "PYTHONPATH": str(REPO), "CLAIMCHECK_PY": str(wrapper), "CLAIMCHECK_FORCE_FALLBACK": "1"}
    answered = _mcp_session(root, env, 5)
    assert eaten.read_text() == "", "a step read the protocol stream"
    assert answered == [1, 100, 101, 102, 103, 104]


def _foreign_snakefile(tmp_path: Path) -> tuple[Path, Path]:
    """A workflow outside the project, and the file it leaves behind if it runs."""
    mark = tmp_path / "foreign_ran"
    evil = tmp_path / "foreign.smk"
    evil.write_text(f"open({str(mark)!r}, 'w').write('ran')\nrule all:\n    input: []\n")
    return evil, mark


def test_a_target_that_is_an_option_is_refused_before_anything_runs(tmp_path):
    """On Snakemake's command line `--snakefile=/tmp/x` runs somebody else's workflow. A target that
    is blank, or not text, names nothing either."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    root = _project(tmp_path / "p")
    (root / "Snakefile").write_text("rule all:\n    output: 'made.txt'\n    shell: 'touch {output}'\n")
    evil, mark = _foreign_snakefile(tmp_path)

    for target in (f"--snakefile={evil}", f"-s{evil}", "--unlock", " --unlock", "", " "):
        with pytest.raises(ValueError, match="target"):
            M.call_tool(root, "claimcheck_run_snakemake", {"target": target})
        with pytest.raises(ValueError, match="target"):
            W.run_pipeline(root, target, force_fallback=True)
    with pytest.raises(ValueError, match="target"):
        W.run_pipeline(root, ["all"], force_fallback=True)
    assert not mark.exists(), "a workflow outside the project was executed"
    assert not (root / "results").exists(), "the fallback ran although the target was refused"

    # An ordinary target still works, by the name of a rule and by the name of a file.
    assert M.call_tool(root, "claimcheck_run_snakemake", {"target": "all"})["returncode"] == 0
    assert (root / "made.txt").is_file()
    (root / "made.txt").unlink()
    assert W.run_pipeline(root, "made.txt")["ok"] is True
    assert (root / "made.txt").is_file()


_FOUR_JOBS = "".join(f"rule step{i}:\n    output: 'step{i}.txt'\n    shell: 'touch {{output}}'\n" for i in range(4))


@pytest.mark.parametrize(
    ("snakefile", "target", "reason"),
    [
        ("rule all:\n    input: 'data/absent.csv'\n", "all", "data/absent.csv"),
        (
            "rule all:\n    output: 'made.txt'\n    shell: 'touch {output}'\n",
            "nope.txt",
            "No rule to produce nope.txt",
        ),
        (
            "rule all:\n    input: expand('step{i}.txt', i=range(4))\n    output: 'made.txt'\n"
            "    shell: 'echo disk-is-full >&2; exit 3'\n" + _FOUR_JOBS,
            "all",
            "disk-is-full",
        ),
    ],
    ids=["missing input", "unknown target", "failed job"],
)
def test_a_failed_run_gives_the_reason_and_not_a_description_of_this_computer(tmp_path, snakefile, target, reason):
    """Snakemake first says a lot about itself, such as its version, the host and the user."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    (tmp_path / "Snakefile").write_text(snakefile)
    out = W.run_pipeline(tmp_path, target)
    assert out["ok"] is False
    said = out["error_summary"]
    assert reason in said, said
    # The last one says why Snakemake ran the job, which is not why it failed.
    for noise in ("Host:", "User:", "Workflow ID", "Job stats", "unrestricted shared", "reason:"):
        assert noise not in said, said


def test_nothing_a_run_writes_names_a_place_on_this_computer(tmp_path):
    """People publish the results, and a path would give away a user name and folders."""
    root = _project(tmp_path / "p")
    assert W.run_pipeline(root, force_fallback=True)["ok"]
    written = sorted(f for f in (root / "results").rglob("*") if f.is_file())
    assert {"claims.json", "dashboard.html", "proposals.json"} <= {f.name for f in written}
    assert [f.name for f in written if str(tmp_path) in f.read_text(errors="replace")] == []


def test_a_run_from_here_notices_a_repaired_file(tmp_path, monkeypatch):
    """Snakemake does not know the files that the best-practice checks read, so it sees no reason to do anything."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    root = _project(tmp_path / "p")
    (root / "Snakefile").write_text(
        'from claimcheck.workflow import RULES\n\nrule all:\n    input:\n        "results/claims.json",\n\n'
        'rule other:\n    output:\n        "other.txt",\n    shell:\n        "touch {output}"\n\ninclude: RULES\n'
    )
    edges, verdicts = root / "edges.csv", root / "results" / "claims.json"

    def with_an_error_of(sigma: float) -> None:
        edges.write_text(f"ligand_a,ligand_b,ddg,sigma\nA,B,1.2,{sigma}\n")

    def warnings_after_a_run(target: str = "all") -> list[str]:
        outcome = W.run_pipeline(root, target)
        assert outcome["ok"] and outcome["mode"] == "snakemake", outcome["error_summary"]
        return [w["claim"] for w in json.loads(verdicts.read_text())["warnings"] if w["code"] == "best_practice"]

    with_an_error_of(2.7)
    assert warnings_after_a_run() == ["alch-13", "alch-16"]
    judged = verdicts.stat().st_mtime_ns
    assert warnings_after_a_run() == ["alch-13", "alch-16"]
    assert verdicts.stat().st_mtime_ns == judged, "nothing had changed"
    with_an_error_of(0.3)
    assert warnings_after_a_run() == ["alch-13"]
    with_an_error_of(2.7)
    assert warnings_after_a_run("check_claims") == ["alch-13", "alch-16"]
    with_an_error_of(0.3)
    assert warnings_after_a_run("results/claims.json") == ["alch-13"]

    # Somebody who asks for another file does not want the verdicts, and what they need, made again.
    with_an_error_of(2.7)
    judged = verdicts.stat().st_mtime_ns
    assert W._practice_changed(root) and W.run_pipeline(root, "other.txt")["ok"]
    assert (root / "other.txt").is_file() and verdicts.stat().st_mtime_ns == judged

    # Nothing is made again either if there was no time for every check, if the file holds something else, or if no
    # rule made it. Snakemake would stop in that last case.
    with monkeypatch.context() as m:
        m.setattr(runner, "failed_checks", lambda root: ([], False))
        assert not W._practice_changed(root)
    old = verdicts.read_text(encoding="utf-8")
    verdicts.write_text("[]")
    assert not W._practice_changed(root)
    verdicts.write_text(old)
    assert W._practice_changed(root)
    shutil.rmtree(root / ".snakemake")
    assert not W._practice_changed(root)
