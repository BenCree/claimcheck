"""Two-sided tests for claimcheck.propose, workflow.run_pipeline, and claimcheck.mcp_server."""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest

from claimcheck import mcp_server as M
from claimcheck import propose as P
from claimcheck import workflow as W


def _fixture(tmp_path: Path) -> Path:
    (tmp_path / "results").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "rolls.csv").write_text("session,face\nS1,6\nS2,5\nS3,6\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "dice_prop"\n\n'
        '[[datasets]]\nid = "rolls"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["data/rolls.csv"]\n\n'
        '[[variables]]\ndataset = "rolls"\nname = "face"\nunit = "pips"\n\n'
        '[[relationships]]\nid = "D1_die_C"\nx = "rolls.face"\ny = "rolls.face"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
    )
    claims = {
        "project": "dice_prop",
        "relate_sha256": "0123456789abcdef",
        "context_sha256": "fedcba9876543210",
        "n_spec_errors": 0,
        "verdicts": {"refuted": 1, "unverifiable": 1},
        "relationships": [
            {
                "id": "D1_die_C",
                "x": "rolls.face",
                "y": "rolls.face",
                "kind": "value",
                "method": "mean",
                "claimed": 3.5,
                "estimate": 4.05,
                "ci_lo": 3.92,
                "ci_hi": 4.18,
                "resampling_unit": "session",
                "n_units": 60,
                "verdict": "refuted",
                "why": "claimed 3.5 lies OUTSIDE [3.92, 4.18]",
            },
            {
                "id": "CI1_small_n",
                "x": "rolls.face",
                "y": "rolls.face",
                "kind": "value",
                "method": "mean",
                "claimed_range": [3.8, 5.0],
                "estimate": 3.93,
                "ci_lo": 3.37,
                "ci_hi": 4.47,
                "resampling_unit": "session",
                "n_units": 6,
                "verdict": "unverifiable",
                "why": "CI straddles 3.8",
            },
        ],
    }
    (tmp_path / "results" / "claims.json").write_text(json.dumps(claims))
    belief = {
        "open_questions": [
            {
                "subject": "die_C",
                "predicate": "approximates",
                "object": "fair_die",
                "status": "assumed",
            }
        ]
    }
    (tmp_path / "results" / "belief.json").write_text(json.dumps(belief))
    return tmp_path


def test_extract_questions_finds_refuted_unverifiable_missing_controls_and_belief(tmp_path):
    root = _fixture(tmp_path)
    doc = P.refresh_questions(root)
    kinds = {q["kind"] for q in doc["questions"]}
    assert kinds == {
        "refuted", "unverifiable", "missing_control", "missing_known_answer", "open_assumption",
    }
    assert (root / "results" / "proposals.json").is_file()
    assert (root / "results" / "proposals.md").is_file()


def test_record_answer_writes_beside_question_persists_and_shows_in_dashboard(tmp_path):
    root = _fixture(tmp_path)
    P.record_answer(
        root,
        "Q_UNVERIFIABLE_CI1_small_n",
        "Increase cohort from 6 to 60 sessions so the 95% CI narrows below 0.3 pips.",
        next_claim_toml='[[relationships]]\nid = "CI2"\n',
        expected_cost="2 s CPU",
        answered_by="test-operator",
    )
    doc = P.refresh_questions(root)
    by_id = {q["id"]: q for q in doc["questions"]}
    ans = by_id["Q_UNVERIFIABLE_CI1_small_n"]["answer"]
    assert ans["answered_by"] == "test-operator"
    assert "60 sessions" in ans["proposed_experiment"]
    html = (root / "results" / "dashboard.html").read_text()
    assert "Open Questions and Proposed Experiments" in html
    assert "Q_UNVERIFIABLE_CI1_small_n" in html
    assert "60 sessions" in html


def test_propose_cli_prints_open_answered_and_total_counts(tmp_path, capsys):
    root = _fixture(tmp_path)
    P.record_answer(
        root,
        "Q_REFUTED_D1_die_C",
        "Run paired comparison against a fair control die.",
        rebuild_dashboard=False,
    )
    assert P.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert "4 open question(s) (1 answered, 5 total)" in out


def test_surface_trap_guard_prompts_pool_check_and_mean_diff_until_registered(tmp_path):
    root = _fixture(tmp_path)
    (root / "data" / "felt.csv").write_text("session,surface,face\nS1,felt,3\nS2,felt,4\n")
    (root / "data" / "glass.csv").write_text("session,surface,face\nS1,glass,6\nS2,glass,6\n")
    (root / "context.toml").write_text(
        '[project]\nname = "surf_trap"\n\n'
        '[[datasets]]\nid = "d7_felt"\norigin = "computed"\nfiles = ["data/felt.csv"]\n\n'
        '[[datasets]]\nid = "d7_glass"\norigin = "computed"\nfiles = ["data/glass.csv"]\n\n'
        '[[variables]]\ndataset = "d7_felt"\nname = "face"\nunit = "number"\n\n'
        '[[variables]]\ndataset = "d7_glass"\nname = "face"\nunit = "number"\n\n'
        '[[relationships]]\nid = "C_felt"\nx = "d7_felt.face"\ny = "d7_felt.face"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
    )
    qs = P.extract_questions(root)
    q_ids = {q["id"]: q for q in qs}
    assert "Q_SURFACE_POOL_AND_DIFF" in q_ids
    assert q_ids["Q_SURFACE_POOL_AND_DIFF"]["kind"] == "missing_comparison"

    # Once both pool_check and mean_diff are declared, the missing_comparison prompt disappears.
    (root / "context.toml").write_text(
        (root / "context.toml").read_text()
        + '\n[[relationships]]\nid = "PC"\nx = "d7_felt.face"\ny = "d7_felt.face"\n'
        'kind = "value"\nmethod = "pool_check"\ngroup = "session"\nprotocol = "surface"\n'
        'claimed = 1\nresampling_unit = "session"\n'
        '\n[[relationships]]\nid = "MD"\nx = "d7_felt.face"\ny = "d7_felt.face"\n'
        'kind = "value"\nmethod = "mean_diff"\nclaimed = 0.0\nresampling_unit = "session"\n'
    )
    qs_after = P.extract_questions(root)
    assert "Q_SURFACE_POOL_AND_DIFF" not in {q["id"] for q in qs_after}


def test_propose_with_llm_supports_openai_gemini_and_anthropic_backends(tmp_path):
    root = _fixture(tmp_path)
    payload = json.dumps({
        "proposed_experiment": "Roll die_C 600 times and test P(6) = 1/6.",
        "expected_cost": "1 s CPU",
        "next_claim_toml": '[[relationships]]\nid = "D_next"\n',
    })

    def fake_openai(url, body, headers):
        assert "/chat/completions" in url
        return {"choices": [{"message": {"content": payload}}]}

    doc = P.propose_with_llm(
        root, provider="openai", model="llama3.2",
        url="http://localhost:11434/v1", poster=fake_openai,
    )
    assert doc["n_answered"] == doc["n_questions"]
    assert doc["questions"][0]["answer"]["answered_by"] == "openai:llama3.2"

    out_g, who_g = P.call_llm(
        "hi", provider="gemini", model="gemini-2.5-flash", api_key="k",
        poster=lambda u, b, h: {"candidates": [{"content": {"parts": [{"text": payload}]}}]},
    )
    assert who_g == "gemini:gemini-2.5-flash" and "600 times" in out_g["proposed_experiment"]

    out_a, who_a = P.call_llm(
        "hi", provider="anthropic", model="claude-sonnet-4-20250514", api_key="k",
        poster=lambda u, b, h: {"content": [{"text": payload}]},
    )
    assert who_a == "anthropic:claude-sonnet-4-20250514"
    assert "600 times" in out_a["proposed_experiment"]


def test_call_llm_without_credentials_raises_clear_error(monkeypatch):
    env_vars = (
        "CLAIMCHECK_LLM_URL", "CLAIMCHECK_LLM_PROVIDER",
        "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
    )
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="No LLM backend configured"):
        P.call_llm("test")


def test_mcp_server_stdio_lists_questions_proposes_experiment_and_updates_dashboard(tmp_path):
    root = _fixture(tmp_path)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "claimcheck_list_questions", "arguments": {}},
        },
        {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "claimcheck_propose_experiment",
                "arguments": {
                    "question_id": "Q_REFUTED_D1_die_C",
                    "proposed_experiment": "Measure per-face frequencies of die_C over 600 rolls.",
                    "expected_cost": "1 s CPU",
                    "answered_by": "mcp-test-llm",
                },
            },
        },
        {
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "claimcheck_validate", "arguments": {}},
        },
        {
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "no_such_tool", "arguments": {}},
        },
    ]
    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    stdout = io.StringIO()
    assert M.serve(root, stdin=stdin, stdout=stdout) == 0

    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6]
    assert responses[0]["result"]["serverInfo"]["name"] == "claimcheck"
    tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
    expected_tools = {
        "claimcheck_get_schema",
        "claimcheck_get_context",
        "claimcheck_list_questions",
        "claimcheck_propose_experiment",
        "claimcheck_get_verdicts",
        "claimcheck_validate",
        "claimcheck_grade",
        "claimcheck_build_dashboard",
        "claimcheck_register_claim",
        "claimcheck_remove_claim",
        "claimcheck_run_snakemake",
    }
    assert expected_tools <= tool_names
    q_doc = json.loads(responses[2]["result"]["content"][0]["text"])
    assert q_doc["n_questions"] == 5
    ans_row = json.loads(responses[3]["result"]["content"][0]["text"])
    assert ans_row["answer"]["answered_by"] == "mcp-test-llm"
    assert "Measure per-face frequencies" in (root / "results" / "dashboard.html").read_text()
    val_doc = json.loads(responses[4]["result"]["content"][0]["text"])
    assert val_doc["n_errors"] == 0
    assert responses[5]["result"]["isError"] is True


def test_mcp_dice_lab_tools_enforce_three_dice_limit_and_register_claims(tmp_path):
    lab_src = (
        Path(__file__).resolve().parents[1]
        / "tutorials" / "T001_loaded_dice_and_claims" / "dice_lab.py"
    )
    (tmp_path / "dice_lab.py").write_text(lab_src.read_text())
    (tmp_path / "context.toml").write_text(
        'datasets = []\nvariables = []\nrelationships = []\n\n[project]\nname = "t"\n'
    )

    r_ok = M.call_tool(
        tmp_path,
        "claimcheck_roll_dice",
        {
            "die_ids": ["die_01", "die_02", "die_03"],
            "n_sessions": 4,
            "rolls_per_session": 5,
            "out_csv": "data/b1.csv",
            "per_die_dir": "data/per_die",
        },
    )
    assert r_ok["n_rows"] == 60
    assert "face" in r_ok["columns"] and "session" in r_ok["columns"]
    stats = M.call_tool(tmp_path, "claimcheck_get_dice_statistics", {"csv_path": "data/b1.csv"})
    assert set(stats["statistics"].keys()) == {"die_01", "die_02", "die_03"}

    with pytest.raises(ValueError, match="at most 3 dice"):
        M.call_tool(
            tmp_path,
            "claimcheck_roll_dice",
            {"die_ids": ["die_01", "die_02", "die_03", "die_04"], "out_csv": "data/bad.csv"},
        )

    reg = M.call_tool(
        tmp_path,
        "claimcheck_register_claim",
        {
            "toml_block": (
                '[[datasets]]\nid = "b1"\norigin = "computed"\nlevel = "toy"\n'
                'files = ["data/b1.csv"]\n'
            ),
        },
    )
    assert reg["status"] == "registered"
    assert "datasets = []" not in (tmp_path / "context.toml").read_text()


def test_mcp_schema_context_upsert_rejection_and_remove_crud(tmp_path):
    root = _fixture(tmp_path)

    schema = M.call_tool(root, "claimcheck_get_schema", {})
    assert schema["methods"]["mean"] == "value"
    assert schema["methods"]["pearson"] == "correlation"
    assert {"mean", "binomial_count", "mean_diff", "pool_check"} <= set(schema["examples"])

    before = M.call_tool(root, "claimcheck_get_context", {})
    assert before["exists"] is True
    assert len(before["relationships"]) == 1

    # 1. Broken method is rejected BEFORE touching context.toml.
    original_toml = (root / "context.toml").read_text()
    with pytest.raises(ValueError, match="unknown method"):
        M.call_tool(
            root,
            "claimcheck_register_claim",
            {
                "toml_block": (
                    '[[relationships]]\nid = "BAD"\nx = "rolls.face"\ny = "rolls.face"\n'
                    'kind = "value"\nmethod = "invented_test"\nclaimed = 3.5\n'
                ),
            },
        )
    assert (root / "context.toml").read_text() == original_toml

    # 2. Missing [[variables]] unit on a new column is rejected with exact TOML snippet.
    (root / "data" / "rolls.csv").write_text("session,face,is_six\nS1,6,1\nS2,5,0\nS3,6,1\n")
    with pytest.raises(ValueError, match=r"\[\[variables\]\]") as exc_info:
        M.call_tool(
            root,
            "claimcheck_register_claim",
            {
                "toml_block": (
                    '[[relationships]]\nid = "SIX1"\nx = "rolls.is_six"\ny = "rolls.is_six"\n'
                    'kind = "value"\nmethod = "fraction"\nclaimed = 0.1667\n'
                    'resampling_unit = "session"\n'
                ),
            },
        )
    assert 'name = "is_six"' in str(exc_info.value)
    assert (root / "context.toml").read_text() == original_toml

    # 3. Adding the suggested [[variables]] block succeeds, and re-registering upserts by ID!
    M.call_tool(
        root,
        "claimcheck_register_claim",
        {
            "toml_block": (
                '[[variables]]\ndataset = "rolls"\nname = "is_six"\nunit = "1"\n\n'
                '[[relationships]]\nid = "SIX1"\nx = "rolls.is_six"\ny = "rolls.is_six"\n'
                'kind = "value"\nmethod = "fraction"\nclaimed = 0.2\n'
                'resampling_unit = "session"\n'
            ),
        },
    )
    upserted = M.call_tool(
        root,
        "claimcheck_register_claim",
        {
            "toml_block": (
                '[[relationships]]\nid = "SIX1"\nx = "rolls.is_six"\ny = "rolls.is_six"\n'
                'kind = "value"\nmethod = "fraction"\nclaimed = 0.5\n'
                'resampling_unit = "session"\n'
            ),
        },
    )
    assert upserted["updated"]["relationships"] == ["SIX1"]
    ctx_now = M.call_tool(root, "claimcheck_get_context", {})
    six_claims = [r for r in ctx_now["relationships"] if r["id"] == "SIX1"]
    assert len(six_claims) == 1 and six_claims[0]["claimed"] == 0.5

    # 4. claimcheck_remove_claim removes relationship, variable, and recorded question answer.
    P.record_answer(root, "Q_REFUTED_D1_die_C", "Test removal.", rebuild_dashboard=False)
    rem = M.call_tool(
        root,
        "claimcheck_remove_claim",
        {
            "claim_id": "SIX1",
            "variable": "rolls.is_six",
            "question_id": "Q_REFUTED_D1_die_C",
        },
    )
    assert rem["removed"]["relationships"] == ["SIX1"]
    assert rem["removed"]["variables"] == ["rolls.is_six"]
    assert rem["removed"]["questions"] == ["Q_REFUTED_D1_die_C"]
    ctx_after = M.call_tool(root, "claimcheck_get_context", {})
    assert [r["id"] for r in ctx_after["relationships"]] == ["D1_die_C"]
    prop_after = json.loads((root / "results" / "proposals.json").read_text())
    q_by_id = {q["id"]: q for q in prop_after["questions"]}
    assert q_by_id["Q_REFUTED_D1_die_C"]["answer"] is None

    with pytest.raises(KeyError):
        M.call_tool(root, "claimcheck_remove_claim", {"claim_id": "DOES_NOT_EXIST"})


def test_python_fallback_pipeline_and_clean_snakemake_error_extraction(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "rolls.csv").write_text(
        "session,face\nS1,6\nS2,6\nS3,6\nS4,6\nS5,6\nS6,6\n"
    )
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "fallback_demo"\n\n'
        '[[datasets]]\nid = "rolls"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["data/rolls.csv"]\n\n'
        '[[variables]]\ndataset = "rolls"\nname = "face"\nunit = "number"\n\n'
        '[[relationships]]\nid = "D1"\nx = "rolls.face"\ny = "rolls.face"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
    )

    # Pure-Python fallback (no Snakefile and _find_snakemake forced None).
    monkeypatch.setattr(W, "_find_snakemake", lambda *_: None)
    out = M.call_tool(tmp_path, "claimcheck_run_snakemake", {})
    assert out["mode"] == "python-fallback"
    assert out["returncode"] == 0
    assert out["verdicts"] == {"refuted": 1}
    assert (tmp_path / "results" / "claims.json").is_file()
    assert (tmp_path / "results" / "croissant.json").is_file()
    assert (tmp_path / "results" / "proposals.json").is_file()
    assert (tmp_path / "results" / "dashboard.html").is_file()

    # Failure case 1: header-only CSV fails cleanly with Dataset/validate diagnostic at top.
    (tmp_path / "data" / "rolls.csv").write_text("session,face\n")
    with pytest.raises(RuntimeError) as exc_fb:
        M.call_tool(tmp_path, "claimcheck_run_snakemake", {})
    msg_fb = str(exc_fb.value)
    assert "has a header and no rows" in msg_fb

    # Failure case 2: Snakemake 3,000-char boilerplate is stripped and real error is FIRST.
    noisy_snakemake = (
        "Building DAG of jobs...\n"
        "  ERROR   D1  [method] unknown method 'bogus'\n"
        "Error in rule check_claims:\n"
        "shell:\n"
        + "PYTHONPATH=/x python -m claimcheck.validate . && " * 60
        + "\nCommand 'set -euo pipefail; " + "x" * 2500 + "' returned non-zero exit status 1.\n"
        "Exiting because a job execution failed. Look above for error message\n"
    )
    summary = W._extract_error_summary(noisy_snakemake, "snakemake -c1")
    first_line = summary.splitlines()[0]
    assert "unknown method 'bogus'" in first_line
    assert "set -euo pipefail" not in summary


def test_connect_claude_mcp_uses_local_scope_and_removes_untrusted_mcp_json(tmp_path, monkeypatch):
    stale_mcp = tmp_path / ".mcp.json"
    stale_mcp.write_text('{"mcpServers": {}}\n')

    calls: list[list[str]] = []
    real_run = subprocess.run

    def fake_which(cmd: str) -> str | None:
        return "/usr/local/bin/claude" if cmd == "claude" else None

    def fake_run(argv, *args, **kwargs):
        if argv and argv[0] == "/usr/local/bin/claude":
            calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(M.shutil, "which", fake_which)
    monkeypatch.setattr(M.subprocess, "run", fake_run)

    info = M.connect_claude_mcp(tmp_path)
    assert info["ok"] is True
    assert info["scope"] == "local"
    assert info["mcp_json"] is None
    assert not stale_mcp.exists(), ".mcp.json must be deleted by default"

    add_calls = [c for c in calls if c[:3] == ["/usr/local/bin/claude", "mcp", "add"]]
    assert len(add_calls) == 1
    assert add_calls[0][:5] == ["/usr/local/bin/claude", "mcp", "add", "-s", "local"]

    # Opt-in write_mcp_json=True writes .mcp.json when explicitly requested.
    info_opt = M.connect_claude_mcp(tmp_path, write_mcp_json=True)
    assert info_opt["mcp_json"] == str(stale_mcp)
    assert stale_mcp.is_file()


def test_remove_claim_clears_malformed_variable_entries_and_unblocks_register_claim(tmp_path):
    """Two-sided regression: if context.toml contains a malformed legacy [[variables]] entry (missing dataset/name),
    claimcheck_remove_claim must be able to delete it via `variables[idx]` or `None.None` so subsequent upserts succeed."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "r.csv").write_text("session,face\nS1,4\nS2,3\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "bad_var"\n\n'
        '[[datasets]]\nid = "d1"\norigin = "computed"\nfiles = ["data/r.csv"]\n\n'
        '[[variables]]\ndataset = "d1"\nname = "face"\nunit = "number"\n\n'
        '[[variables]]\nid = "d1.face"\n'
    )
    # Without removing variables[1], register_claim refuses due to malformed variables[1].
    with pytest.raises(ValueError, match=r"variables\[1\]"):
        M.call_tool(tmp_path, "claimcheck_register_claim", {
            "toml_block": (
                '[[relationships]]\nid = "C1"\nx = "d1.face"\ny = "d1.face"\n'
                'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
            ),
        })
    rem = M.call_tool(tmp_path, "claimcheck_remove_claim", {"variable": "variables[1]"})
    assert rem["removed"]["variables"] == ["variables[1]"]
    ok = M.call_tool(tmp_path, "claimcheck_register_claim", {
        "toml_block": (
            '[[relationships]]\nid = "C1"\nx = "d1.face"\ny = "d1.face"\n'
            'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
        ),
    })
    assert ok["status"] == "registered" and ok["n_relationships"] == 1


def test_propose_emits_initial_screening_and_untested_surface_prompts_in_dice_lab(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "dice_lab.py").write_text("# marker\n")
    (tmp_path / "context.toml").write_text('[project]\nname = "t001"\ndatasets = []\nvariables = []\nrelationships = []\n')
    (tmp_path / "results" / "claims.json").write_text(json.dumps({"project": "t001", "relationships": []}))

    q0 = P.extract_questions(tmp_path)
    assert [q["id"] for q in q0] == ["Q_INITIAL_SCREENING"]

    # After screening only `felt`, Q_UNTESTED_SURFACE_glass fires until `glass` is also covered.
    (tmp_path / "data" / "felt.csv").write_text("session,surface,face\nS1,felt,3\nS2,felt,4\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t001"\n\n'
        '[[datasets]]\nid = "d1_felt"\norigin = "computed"\nfiles = ["data/felt.csv"]\n'
    )
    (tmp_path / "results" / "claims.json").write_text(json.dumps({
        "project": "t001",
        "relationships": [{
            "id": "D1", "x": "d1_felt.face", "y": "d1_felt.face", "kind": "value",
            "method": "mean", "claimed": 3.5, "estimate": 3.5, "ci_lo": 3.2, "ci_hi": 3.8,
            "verdict": "agrees", "why": "inside CI",
        }],
    }))
    q1_ids = {q["id"] for q in P.extract_questions(tmp_path)}
    assert "Q_UNTESTED_SURFACE_glass" in q1_ids

