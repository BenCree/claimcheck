"""The twelve checks, mar-01 to mar-12, for a project that several AI agents work on.

They stand in `claimcheck/bestpractices/multi_agent_research.py`. Each has to pass on a project that does
it right and to fail on one that does not. While there is nothing to look at yet, most of them answer
"untestable", which is no pass. The last test takes a new project through all steps, and there all twelve
have to pass.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from _snakemake import snakemake_cmd

from claimcheck import mcp_server as M
from claimcheck import scaffold
from claimcheck.bestpractices import FAIL, PASS, UNTESTABLE, Context
from claimcheck.bestpractices import multi_agent_research as mar

REPO = Path(__file__).resolve().parents[1]
CHECKS_BY_ID = {c.id: c for c in mar.CHECKS}


def _init(tmp_path: Path, name: str = "mar_proj") -> Path:
    """A new project, as `claimcheck.scaffold` makes it for several agents."""
    proj = tmp_path / name
    scaffold.init_project(proj)
    return proj


def _valid_brief(
    sid: str,
    *,
    wave: int = 1,
    effort_tier: str = "comparison",
    owned: list[str] | None = None,
    excluded: list[str] | None = None,
    max_tool_calls: int = 12,
    tool_calls: int = 4,
    artifact_paths: list[str] | None = None,
    read_only: bool = False,
    status: str = "completed",
) -> dict:
    """The log entry of an agent that did everything right, unless an argument says otherwise."""
    return {
        "id": sid,
        "wave": wave,
        "effort_tier": effort_tier,
        "objective": f"Collect and verify primary measurements for {sid}.",
        "output_format": "CSV table with declared column names and units.",
        "tools_and_sources": ["claimcheck_get_schema", "primary_source"],
        "task_boundaries": {
            "owned_paths": owned if owned is not None else [f"data/{sid}.csv"],
            "excluded_paths": excluded if excluded is not None else [],
            "max_tool_calls": max_tool_calls,
        },
        "search_strategy": "broad_to_narrow",
        "artifact_paths": artifact_paths if artifact_paths is not None else [f"data/{sid}.csv"],
        "tool_calls": tool_calls,
        "read_only": read_only,
        "status": status,
    }


def _write_log(proj: Path, records: list[dict]) -> None:
    p = proj / "research" / "subagents.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _run_bp(proj: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    """Run the twelve checks from the command line."""
    return subprocess.run(
        [
            sys.executable,
            str(REPO / "check_bestpractices.py"),
            "--paper",
            "multi_agent_research",
            "--root",
            str(proj),
            *extra,
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )


def _write_minimal_adjudicated_project(proj: Path) -> None:
    """Add the work of two agents: a table from each, and three claims that name their source."""
    a_csv = proj / "data" / "arm_a.csv"
    b_csv = proj / "data" / "arm_b.csv"
    a_csv.write_text(
        "session,score,score_copy,is_control\n"
        "S1,1.0,1.0,0\nS2,2.0,2.0,0\nS3,3.0,3.0,0\n"
        "S4,4.0,4.0,1\nS5,5.0,5.0,1\nS6,6.0,6.0,1\n",
        encoding="utf-8",
    )
    b_csv.write_text(
        "session,metric\nS1,0.1\nS2,0.2\nS3,0.3\nS4,0.1\nS5,0.2\nS6,0.3\n",
        encoding="utf-8",
    )
    M.call_tool(
        proj,
        "claimcheck_log_subagent",
        _valid_brief(
            "sub_arm_a",
            wave=1,
            effort_tier="comparison",
            owned=["data/arm_a.csv"],
            excluded=["data/arm_b.csv"],
            artifact_paths=["data/arm_a.csv"],
            tool_calls=4,
        ),
    )
    M.call_tool(
        proj,
        "claimcheck_log_subagent",
        _valid_brief(
            "sub_arm_b",
            wave=1,
            effort_tier="comparison",
            owned=["data/arm_b.csv"],
            excluded=["data/arm_a.csv"],
            artifact_paths=["data/arm_b.csv"],
            tool_calls=5,
        ),
    )
    toml_block = (
        '[[datasets]]\nid = "arm_a"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["data/arm_a.csv"]\n\n'
        '[[datasets]]\nid = "arm_b"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["data/arm_b.csv"]\n\n'
        '[[variables]]\ndataset = "arm_a"\nname = "score"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "arm_a"\nname = "score_copy"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "arm_a"\nname = "is_control"\nunit = "1"\n\n'
        '[[variables]]\ndataset = "arm_b"\nname = "metric"\nunit = "1"\n\n'
        '[[relationships]]\nid = "KA1_copy_KNOWN_ANSWER"\n'
        'x = "arm_a.score"\ny = "arm_a.score_copy"\nkind = "correlation"\n'
        'method = "pearson"\nclaimed = 1.0\nresampling_unit = "session"\n'
        "[relationships.evidence]\n"
        'source = "Known answer: exact copy equals r = 1.0."\n'
        'locator = "data/arm_a.csv#score_copy"\nextracted_by = "sub_arm_a"\n\n'
        '[[relationships]]\nid = "CTL1_null_CONTROL"\n'
        'x = "arm_a.is_control"\ny = "arm_b.metric"\njoin = "session"\n'
        'kind = "value"\nmethod = "mean_diff"\nclaimed = 0.0\n'
        'resampling_unit = "session"\n'
        "[relationships.evidence]\n"
        'source = "Control: identical values across is_control groups give 0 diff."\n'
        'locator = "data/arm_b.csv#metric"\nextracted_by = "sub_arm_b"\n\n'
        '[[relationships]]\nid = "H1_arm_a_mean"\n'
        'x = "arm_a.score"\ny = "arm_a.score"\nkind = "value"\n'
        'method = "mean"\nclaimed_range = [2.0, 5.0]\nresampling_unit = "session"\n'
        "[relationships.evidence]\n"
        'source = "Primary synthetic series mean check."\n'
        'locator = "data/arm_a.csv#score"\nextracted_by = "sub_arm_a"\n'
    )
    M.call_tool(proj, "claimcheck_register_claim", {"toml_block": toml_block})


# ---------------------------------------------------------------------------
# The command that runs the checks
# ---------------------------------------------------------------------------


def test_runner_lists_and_gates_multi_agent_research(tmp_path):
    r_list = subprocess.run(
        [sys.executable, str(REPO / "check_bestpractices.py"), "--list"],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert r_list.returncode == 0
    assert "multi_agent_research" in r_list.stdout
    assert "12 checks (7 must, 4 should, 1 consider)" in r_list.stdout

    r_self = subprocess.run(
        [sys.executable, str(REPO / "check_bestpractices.py"), "--selftest"],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert r_self.returncode == 0
    assert "SELFTEST PASS" in r_self.stdout

    proj = _init(tmp_path)
    r_ok = _run_bp(proj, "--severity", "must")
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    assert "No must-level failures." in r_ok.stdout

    # With mar-01 broken the exit code is 1.
    ctx_p = proj / "context.toml"
    ctx_p.write_text(ctx_p.read_text().replace('pattern = "orchestrator-worker"', 'pattern = "bad"'))
    r_bad = _run_bp(proj, "--severity", "must")
    assert r_bad.returncode == 1
    assert "multi_agent_research/mar-01" in r_bad.stdout


# ---------------------------------------------------------------------------
# The checks one by one
# ---------------------------------------------------------------------------


def test_mar01_orchestrator_roles_declared(tmp_path):
    """`context.toml` says who leads, who searches and who checks the sources, and that the agents hand
    over files and not chat messages."""
    assert CHECKS_BY_ID["mar-01"].fn(Context(tmp_path / "empty")).status == UNTESTABLE
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-01"].fn(Context(proj)).status == PASS
    ctx = proj / "context.toml"
    ctx.write_text(ctx.read_text().replace('handoff = "filesystem"', 'handoff = "chat"'))
    r = CHECKS_BY_ID["mar-01"].fn(Context(proj))
    assert r.status == FAIL and "handoff" in r.detail


def test_mar02_persisted_memory_plan(tmp_path):
    """The plan is a file with fixed headings, and not only in the memory of an agent."""
    assert CHECKS_BY_ID["mar-02"].fn(Context(tmp_path / "empty")).status == UNTESTABLE
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-02"].fn(Context(proj)).status == PASS
    plan = proj / "research" / "plan.md"
    plan.write_text(plan.read_text().replace("## Phase Summaries & Checkpoints", "## Other"))
    r = CHECKS_BY_ID["mar-02"].fn(Context(proj))
    assert r.status == FAIL and "Phase Summaries & Checkpoints" in r.detail
    plan.unlink()
    assert CHECKS_BY_ID["mar-02"].fn(Context(proj)).status == FAIL


def test_mar03_effort_scaling_declared(tmp_path):
    """`context.toml` says how many agents a simple, a comparing and a complex question may take."""
    assert CHECKS_BY_ID["mar-03"].fn(Context(tmp_path / "empty")).status == UNTESTABLE
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-03"].fn(Context(proj)).status == PASS
    ctx = proj / "context.toml"
    ctx.write_text(ctx.read_text().replace("max_agents = 1", "max_agents = 3"))
    r = CHECKS_BY_ID["mar-03"].fn(Context(proj))
    assert r.status == FAIL and "simple.max_agents" in r.detail


def test_mar04_subagent_briefs_complete(tmp_path):
    """Each agent is told what to find, in which form to answer, what to use and where to stop."""
    assert CHECKS_BY_ID["mar-04"].fn(Context(tmp_path / "empty")).status == UNTESTABLE
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-04"].fn(Context(proj)).status == UNTESTABLE

    _write_log(proj, [_valid_brief("s1")])
    assert CHECKS_BY_ID["mar-04"].fn(Context(proj)).status == PASS

    bad = _valid_brief("s1")
    bad["objective"] = "too short"
    _write_log(proj, [bad])
    r = CHECKS_BY_ID["mar-04"].fn(Context(proj))
    assert r.status == FAIL and "objective" in r.detail

    (proj / "research" / "subagents.jsonl").write_text("{not json\n", encoding="utf-8")
    assert CHECKS_BY_ID["mar-04"].fn(Context(proj)).status == FAIL


def test_mar05_parallel_wave_boundaries_disjoint(tmp_path):
    """The agents of one wave work at the same time, so no two of them may own the same file."""
    proj = _init(tmp_path)
    _write_log(proj, [_valid_brief("s1", wave=1, owned=["data/a.csv"])])
    assert CHECKS_BY_ID["mar-05"].fn(Context(proj)).status == UNTESTABLE

    _write_log(
        proj,
        [
            _valid_brief("s1", wave=1, owned=["data/a"]),
            _valid_brief("s2", wave=1, owned=["data/b"]),
        ],
    )
    assert CHECKS_BY_ID["mar-05"].fn(Context(proj)).status == PASS

    # One owns a folder, and the other one a file in it.
    _write_log(
        proj,
        [
            _valid_brief("s1", wave=1, owned=["data/arm"]),
            _valid_brief("s2", wave=1, owned=["data/arm/sub.csv"]),
        ],
    )
    r = CHECKS_BY_ID["mar-05"].fn(Context(proj))
    assert r.status == FAIL and "overlaps" in r.detail

    # One agent owns a file that it is told to leave alone.
    _write_log(
        proj,
        [
            _valid_brief("s1", wave=1, owned=["data/a.csv"], excluded=["data/a.csv"]),
        ],
    )
    r_self = CHECKS_BY_ID["mar-05"].fn(Context(proj))
    assert r_self.status == FAIL and "excluded" in r_self.detail


def test_mar06_filesystem_artifact_handoffs(tmp_path):
    """An agent that writes has to leave a file behind, and the file must not be empty."""
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-06"].fn(Context(proj)).status == UNTESTABLE

    # An agent that only reads leaves no file, so there is still nothing to check.
    _write_log(proj, [_valid_brief("reader", read_only=True, artifact_paths=[])])
    assert CHECKS_BY_ID["mar-06"].fn(Context(proj)).status == UNTESTABLE

    art = proj / "data" / "s1.csv"
    art.write_text("a,b\n1,2\n", encoding="utf-8")
    _write_log(proj, [_valid_brief("s1", artifact_paths=["data/s1.csv"])])
    assert CHECKS_BY_ID["mar-06"].fn(Context(proj)).status == PASS

    art.write_text("", encoding="utf-8")
    r_empty = CHECKS_BY_ID["mar-06"].fn(Context(proj))
    assert r_empty.status == FAIL and "empty" in r_empty.detail

    art.unlink()
    r_miss = CHECKS_BY_ID["mar-06"].fn(Context(proj))
    assert r_miss.status == FAIL and "does not exist" in r_miss.detail


def test_mar07_claims_and_manual_datasets_attributed(tmp_path):
    """Each claim names its source and the place in it. A table that a person supplied names its source, the
    day it was retrieved and its sha256."""
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-07"].fn(Context(proj)).status == UNTESTABLE

    (proj / "data" / "m.csv").write_text("u,x\nu1,1\nu2,2\n", encoding="utf-8")
    good_toml = (
        '[[datasets]]\nid = "m"\norigin = "manual"\nfiles = ["data/m.csv"]\n'
        'source = "Lab table"\nretrieved = "2026-12-26"\nsha256 = "' + "a" * 64 + '"\n\n'
        '[[variables]]\ndataset = "m"\nname = "x"\nunit = "1"\n\n'
        '[[relationships]]\nid = "R1"\nx = "m.x"\ny = "m.x"\nkind = "value"\n'
        'method = "mean"\nclaimed = 1.5\nresampling_unit = "u"\n'
        '[relationships.evidence]\nsource = "Primary paper"\nlocator = "Table 1"\n'
    )
    M.call_tool(proj, "claimcheck_register_claim", {"toml_block": good_toml})
    assert CHECKS_BY_ID["mar-07"].fn(Context(proj)).status == PASS

    ctx = proj / "context.toml"
    ctx.write_text(ctx.read_text().replace('locator = "Table 1"', ""))
    r = CHECKS_BY_ID["mar-07"].fn(Context(proj))
    assert r.status == FAIL and "evidence.locator" in r.detail


def test_mar08_effort_budgets_respected(tmp_path):
    """The log must not show more agents or more tool calls than a question of that size is allowed."""
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-08"].fn(Context(proj)).status == UNTESTABLE

    _write_log(proj, [_valid_brief("s1", effort_tier="simple", tool_calls=5, max_tool_calls=10)])
    assert CHECKS_BY_ID["mar-08"].fn(Context(proj)).status == PASS

    # A simple question is for one agent, and here there are two.
    _write_log(
        proj,
        [
            _valid_brief("s1", wave=1, effort_tier="simple", owned=["data/a.csv"], tool_calls=3),
            _valid_brief("s2", wave=1, effort_tier="simple", owned=["data/b.csv"], tool_calls=3),
        ],
    )
    r_wave = CHECKS_BY_ID["mar-08"].fn(Context(proj))
    assert r_wave.status == FAIL and "simple tier spawned 2" in r_wave.detail

    # A simple question may take 10 tool calls, and here there are 11.
    _write_log(proj, [_valid_brief("s1", effort_tier="simple", tool_calls=11, max_tool_calls=12)])
    r_calls = CHECKS_BY_ID["mar-08"].fn(Context(proj))
    assert r_calls.status == FAIL and "exceeds simple tier budget" in r_calls.detail


def test_mar09_agents_md_heuristics(tmp_path):
    """`AGENTS.md` tells the agents how to work, for example to search broadly before they narrow down."""
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-09"].fn(Context(proj)).status == PASS
    agents = proj / "AGENTS.md"
    agents.write_text("# Agents\nJust run things.\n", encoding="utf-8")
    r = CHECKS_BY_ID["mar-09"].fn(Context(proj))
    assert r.status == FAIL and "broad-to-narrow" in r.detail
    agents.unlink()
    assert CHECKS_BY_ID["mar-09"].fn(Context(proj)).status == FAIL


def test_mar10_end_state_evaluation_gate(tmp_path):
    """A finished project has a control and a known answer among its claims, and no serious warning."""
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-10"].fn(Context(proj)).status == UNTESTABLE

    _write_minimal_adjudicated_project(proj)
    (proj / "results").mkdir(exist_ok=True)
    claims_p = proj / "results" / "claims.json"
    claims_p.write_text(json.dumps({"n_spec_errors": 0, "warnings": []}), encoding="utf-8")
    assert CHECKS_BY_ID["mar-10"].fn(Context(proj)).status == PASS

    claims_p.write_text(
        json.dumps({"n_spec_errors": 0, "warnings": [{"code": "prose_conflict"}]}),
        encoding="utf-8",
    )
    r_warn = CHECKS_BY_ID["mar-10"].fn(Context(proj))
    assert r_warn.status == FAIL and "prose_conflict" in r_warn.detail

    claims_p.write_text(json.dumps({"n_spec_errors": 0, "warnings": []}), encoding="utf-8")
    M.call_tool(proj, "claimcheck_remove_claim", {"claim_id": "CTL1_null_CONTROL"})
    r_ctl = CHECKS_BY_ID["mar-10"].fn(Context(proj))
    assert r_ctl.status == FAIL and "CONTROL" in r_ctl.detail


def test_mar11_durable_checkpoints(tmp_path):
    """The project uses claimcheck's rules for Snakemake, and its verdicts come with the records of a run."""
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-11"].fn(Context(proj)).status == PASS

    (proj / "results").mkdir(exist_ok=True)
    (proj / "results" / "claims.json").write_text("{}", encoding="utf-8")
    r_no_meta = CHECKS_BY_ID["mar-11"].fn(Context(proj))
    assert r_no_meta.status == FAIL and ".snakemake/metadata" in r_no_meta.detail

    meta = proj / ".snakemake" / "metadata"
    meta.mkdir(parents=True)
    (meta / "ckpt").write_text("{}", encoding="utf-8")
    assert CHECKS_BY_ID["mar-11"].fn(Context(proj)).status == PASS

    (proj / "Snakefile").write_text("rule all:\n    input: []\n", encoding="utf-8")
    assert CHECKS_BY_ID["mar-11"].fn(Context(proj)).status == FAIL


def test_mar12_primary_sources_and_human_review(tmp_path):
    """The project relies on primary sources. If a claim was refuted or not decided, the open questions have to be
    there for a person to read."""
    proj = _init(tmp_path)
    assert CHECKS_BY_ID["mar-12"].fn(Context(proj)).status == PASS

    (proj / "results").mkdir(exist_ok=True)
    (proj / "results" / "claims.json").write_text(json.dumps({"verdicts": {"refuted": 1}}), encoding="utf-8")
    r_miss = CHECKS_BY_ID["mar-12"].fn(Context(proj))
    assert r_miss.status == FAIL and "proposals.json" in r_miss.detail

    (proj / "results" / "proposals.json").write_text("{}", encoding="utf-8")
    assert CHECKS_BY_ID["mar-12"].fn(Context(proj)).status == PASS

    ctx = proj / "context.toml"
    ctx.write_text(ctx.read_text().replace("primary_sources_only = true", "primary_sources_only = false"))
    assert CHECKS_BY_ID["mar-12"].fn(Context(proj)).status == FAIL


# ---------------------------------------------------------------------------
# From a new project to twelve passes
# ---------------------------------------------------------------------------


def test_end_to_end_multi_agent_lifecycle_reaches_all_12_pass(tmp_path):
    proj = _init(tmp_path, "e2e_mar")
    _write_minimal_adjudicated_project(proj)

    sm = snakemake_cmd()
    if sm is not None:
        r = subprocess.run(
            [*sm, "-c1", "results/claims.json"],
            cwd=str(proj),
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO), "CLAIMCHECK_PY": sys.executable},
        )
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    else:
        # Without Snakemake the steps still run, but no record of the run is left. We add one for mar-11.
        res = M.call_tool(proj, "claimcheck_run_snakemake", {"target": "results/claims.json"})
        assert res["returncode"] == 0
        meta = proj / ".snakemake" / "metadata"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "claims_ckpt").write_text("{}", encoding="utf-8")

    # The control cannot be decided with so few rows, so mar-12 asks for the open questions. This writes them.
    M.call_tool(proj, "claimcheck_list_questions", {})

    r_all = _run_bp(proj)
    assert r_all.returncode == 0, r_all.stdout + r_all.stderr
    for c in mar.CHECKS:
        res_c = c.fn(Context(proj))
        assert res_c.status == PASS, f"{c.id} expected PASS, got {res_c.status}: {res_c.detail}"
