"""Two-sided tests for claimcheck.propose (LLM backends + Q&A) and claimcheck.mcp_server."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from claimcheck import mcp_server as M
from claimcheck import propose as P


def _fixture(tmp_path: Path) -> Path:
    (tmp_path / "results").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "rolls.csv").write_text("session,face\nS1,6\nS2,5\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "dice_prop"\n\n'
        '[[datasets]]\nid = "rolls"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/rolls.csv"]\n\n'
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
            {"subject": "die_C", "predicate": "approximates", "object": "fair_die", "status": "assumed"}
        ]
    }
    (tmp_path / "results" / "belief.json").write_text(json.dumps(belief))
    return tmp_path


def test_extract_questions_finds_refuted_unverifiable_missing_controls_and_belief(tmp_path):
    root = _fixture(tmp_path)
    doc = P.refresh_questions(root)
    kinds = {q["kind"] for q in doc["questions"]}
    assert kinds == {"refuted", "unverifiable", "missing_control", "missing_known_answer", "open_assumption"}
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
    # Refreshing questions must preserve recorded answers.
    doc = P.refresh_questions(root)
    by_id = {q["id"]: q for q in doc["questions"]}
    ans = by_id["Q_UNVERIFIABLE_CI1_small_n"]["answer"]
    assert ans["answered_by"] == "test-operator"
    assert "60 sessions" in ans["proposed_experiment"]
    # Dashboard must render the question and its answer side by side.
    html = (root / "results" / "dashboard.html").read_text()
    assert "Open Questions and Proposed Experiments" in html
    assert "Q_UNVERIFIABLE_CI1_small_n" in html
    assert "60 sessions" in html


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

    doc = P.propose_with_llm(root, provider="openai", model="llama3.2",
                             url="http://localhost:11434/v1", poster=fake_openai)
    assert doc["n_answered"] == doc["n_questions"]
    assert doc["questions"][0]["answer"]["answered_by"] == "openai:llama3.2"

    # Also verify Gemini and Anthropic adapters directly via call_llm.
    out_g, who_g = P.call_llm(
        "hi", provider="gemini", model="gemini-2.5-flash", api_key="k",
        poster=lambda u, b, h: {"candidates": [{"content": {"parts": [{"text": payload}]}}]},
    )
    assert who_g == "gemini:gemini-2.5-flash" and "600 times" in out_g["proposed_experiment"]

    out_a, who_a = P.call_llm(
        "hi", provider="anthropic", model="claude-sonnet-4-20250514", api_key="k",
        poster=lambda u, b, h: {"content": [{"text": payload}]},
    )
    assert who_a == "anthropic:claude-sonnet-4-20250514" and "600 times" in out_a["proposed_experiment"]


def test_call_llm_without_credentials_raises_clear_error(monkeypatch):
    for var in ("CLAIMCHECK_LLM_URL", "CLAIMCHECK_LLM_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="No LLM backend configured"):
        P.call_llm("test")


def test_mcp_server_stdio_lists_questions_proposes_experiment_and_updates_dashboard(tmp_path):
    root = _fixture(tmp_path)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "claimcheck_list_questions", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "claimcheck_propose_experiment", "arguments": {
             "question_id": "Q_REFUTED_D1_die_C",
             "proposed_experiment": "Measure per-face frequencies of die_C over 600 rolls.",
             "expected_cost": "1 s CPU",
             "answered_by": "mcp-test-llm",
         }}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "claimcheck_validate", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
         "params": {"name": "no_such_tool", "arguments": {}}},
    ]
    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    stdout = io.StringIO()
    assert M.serve(root, stdin=stdin, stdout=stdout) == 0

    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6]
    assert responses[0]["result"]["serverInfo"]["name"] == "claimcheck"
    tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
    assert {"claimcheck_list_questions", "claimcheck_propose_experiment", "claimcheck_get_verdicts",
            "claimcheck_validate", "claimcheck_grade", "claimcheck_build_dashboard"} <= tool_names
    q_doc = json.loads(responses[2]["result"]["content"][0]["text"])
    assert q_doc["n_questions"] == 5
    ans_row = json.loads(responses[3]["result"]["content"][0]["text"])
    assert ans_row["answer"]["answered_by"] == "mcp-test-llm"
    assert "Measure per-face frequencies" in (root / "results" / "dashboard.html").read_text()
    val_doc = json.loads(responses[4]["result"]["content"][0]["text"])
    assert val_doc["n_errors"] == 0
    assert responses[5]["result"]["isError"] is True


def test_mcp_dice_lab_tools_enforce_three_dice_limit_and_register_claims(tmp_path):
    # Copy the black-box dice_lab.py into an isolated temp directory.
    lab_src = Path(__file__).resolve().parents[1] / "tutorials" / "T001_loaded_dice_and_claims" / "dice_lab.py"
    (tmp_path / "dice_lab.py").write_text(lab_src.read_text())
    (tmp_path / "context.toml").write_text('datasets = []\nvariables = []\nrelationships = []\n\n[project]\nname = "t"\n')

    # Rolling 3 dice succeeds and get_dice_statistics reads it back.
    r_ok = M.call_tool(tmp_path, "claimcheck_roll_dice", {
        "die_ids": ["die_01", "die_02", "die_03"], "n_sessions": 4, "rolls_per_session": 5, "out_csv": "data/b1.csv",
    })
    assert r_ok["n_rows"] == 60
    stats = M.call_tool(tmp_path, "claimcheck_get_dice_statistics", {"csv_path": "data/b1.csv"})
    assert set(stats["statistics"].keys()) == {"die_01", "die_02", "die_03"}

    # Rolling 4 dice at once is refused by the instrument limit.
    with pytest.raises(ValueError, match="at most 3 dice"):
        M.call_tool(tmp_path, "claimcheck_roll_dice", {
            "die_ids": ["die_01", "die_02", "die_03", "die_04"], "out_csv": "data/bad.csv",
        })

    # Registering a claim strips empty placeholders and produces valid TOML.
    reg = M.call_tool(tmp_path, "claimcheck_register_claim", {
        "toml_block": '[[datasets]]\nid = "b1"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/b1.csv"]\n',
    })
    assert reg["status"] == "registered"
    assert "datasets = []" not in (tmp_path / "context.toml").read_text()
