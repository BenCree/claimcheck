"""What is still open in a project, and how an AI assistant can work on it.

`propose` turns every claim that was refuted or not decided into a question, and keeps the experiment that
somebody suggests for it. `mcp_server` gives an assistant the tools to read a project, to register claims and
to run it. What the assistant does must not damage what a person wrote in `context.toml`.
"""

from __future__ import annotations

import difflib
import io
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from _dash import no_llm_env

from claimcheck import __version__, scaffold
from claimcheck import mcp_server as M
from claimcheck import propose as P
from claimcheck import workflow as W

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _quiet_env(monkeypatch):
    """Keep the tests away from real language models, whatever keys this computer has."""
    no_llm_env(monkeypatch)


def _fixture(tmp_path: Path) -> Path:
    """A project with a refuted claim, one that the data cannot decide, and an assumption that nobody tested."""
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
        "refuted",
        "unverifiable",
        "missing_control",
        "missing_known_answer",
        "open_assumption",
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


def test_an_answer_stays_with_its_question_when_an_earlier_one_is_settled(tmp_path):
    """The id of a question about a belief has its place in the list in it, so the id changes, and the answer may not
    be lost with it."""
    root = _fixture(tmp_path)
    beliefs = [{"subject": s, "predicate": "causes", "object": o, "status": "assumed"} for s, o in ("AB", "CD")]
    (root / "results" / "belief.json").write_text(json.dumps({"open_questions": beliefs}))
    P.record_answer(root, "Q_BELIEF_2_C_causes_D", "Take C away.", rebuild_dashboard=False)
    (root / "results" / "belief.json").write_text(json.dumps({"open_questions": beliefs[1:]}))
    answers = {q["id"]: q["answer"] for q in P.refresh_questions(root)["questions"] if q["kind"] == "open_assumption"}
    assert answers["Q_BELIEF_1_C_causes_D"]["proposed_experiment"] == "Take C away."


def test_two_beliefs_that_say_the_same_keep_their_own_answers(tmp_path):
    """They have different evidence. Writing a new answer to one, or taking it back, leaves the other alone."""
    root = _fixture(tmp_path)
    same = {"subject": "A", "predicate": "causes", "object": "B", "status": "assumed"}
    both = [same | {"evidence": "a paper"}, same | {"evidence": "our runs"}]

    def believe(*beliefs: dict) -> None:
        (root / "results" / "belief.json").write_text(json.dumps({"open_questions": beliefs}))

    def answers() -> list[str | None]:
        qs = [q for q in P.refresh_questions(root)["questions"] if q["kind"] == "open_assumption"]
        return [q["answer"] and q["answer"]["proposed_experiment"] for q in qs]

    believe(*both)
    P.record_answer(root, "Q_BELIEF_1_A_causes_B", "Take A away.", rebuild_dashboard=False)
    assert answers() == ["Take A away.", None]
    P.record_answer(root, "Q_BELIEF_2_A_causes_B", "Add A.", rebuild_dashboard=False)
    P.record_answer(root, "Q_BELIEF_1_A_causes_B", "Take half of A away.", rebuild_dashboard=False)
    assert answers() == ["Take half of A away.", "Add A."]
    P.clear_answer(root, "Q_BELIEF_1_A_causes_B", rebuild_dashboard=False)
    assert answers() == [None, "Add A."]
    P.record_answer(root, "Q_BELIEF_1_A_causes_B", "Take A away.", rebuild_dashboard=False)
    believe(both[1])
    assert answers() == ["Add A."], "the first belief is settled, and its answer went to the second"
    believe(same | {"evidence": "20 runs"})
    assert answers() == ["Add A."], "the text of the evidence was edited, and the answer is lost"
    believe(same | {"evidence": "a guess"}, same | {"evidence": "20 runs"})
    assert answers() == [None, "Add A."], "a new belief in front took the answer"
    # The page shows the beliefs of now, so its ids have to work here, although `propose` has not run since.
    believe(same | {"evidence": "20 runs"})
    P.clear_answer(root, "Q_BELIEF_1_A_causes_B", rebuild_dashboard=False)
    assert answers() == [None]


def test_two_claims_whose_ids_have_no_latin_letters_are_two_questions(tmp_path):
    """The id of a question holds the id of its claim. If both came out the same, an answer would go to the first."""
    root = _fixture(tmp_path)
    path = root / "results" / "claims.json"
    doc = json.loads(path.read_text())
    doc["relationships"] = [doc["relationships"][0] | {"id": name, "verdict": "refuted"} for name in ("結合", "溶解")]
    path.write_text(json.dumps(doc), encoding="utf-8")
    P.record_answer(root, "Q_REFUTED_溶解", "Measure it in water.", rebuild_dashboard=False)
    answered = {q["source_claim"]: bool(q["answer"]) for q in P.extract_questions(root) if q["kind"] == "refuted"}
    assert answered == {"結合": False, "溶解": True}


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
    """In the dice tutorial, rolls on two surfaces should be compared before they are put together. The question stays
    until there are claims that do so."""
    root = _fixture(tmp_path)
    (root / "dice_lab.py").write_text("# marker\n")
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

    # With a `pool_check` and a `mean_diff` claim the question is gone.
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


def test_only_the_dice_tutorial_meets_dice_and_surfaces(tmp_path):
    """The column `surface` of this project is about metals. The tools, the rules and the questions leave dice out."""
    root = _fixture(tmp_path)
    rows = "".join(f"r{i},{'Pt(111)' if i % 2 else 'Pd(111)'},0.{i}\n" for i in range(6))
    (root / "data" / "d.csv").write_text("run,surface,energy_ev\n" + rows)
    (root / "context.toml").write_text(
        '[project]\nname = "p"\n\n[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["data/d.csv"]\n\n'
        '[[relationships]]\nid = "C1"\nx = "d.energy_ev"\ny = "d.energy_ev"\nkind = "value"\n'
        'method = "mean"\nclaimed = 0.0\nresampling_unit = "run"\n'
    )

    def dice_words() -> set[str]:
        """The words about dice in all that an assistant reads. The fixture has a claim about a die of its own."""
        tools = M.handle_message(root, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        questions = [q for q in P.extract_questions(root) if "die_C" not in q["source_claim"]]
        text = json.dumps([tools, M.call_tool(root, "claimcheck_get_schema", {}), questions])
        return set(re.findall(r"(?<![a-z])(?:dice|die|felt|glass|surfaces?)(?![a-z])", text.lower()))

    assert dice_words() == set()
    (root / "dice_lab.py").write_text("# marker\n")
    assert dice_words() >= {"dice", "die", "felt", "glass", "surfaces"}


def test_propose_with_llm_supports_openai_gemini_and_anthropic_backends(tmp_path):
    """`poster` stands in for the network and answers in the format of each provider."""
    root = _fixture(tmp_path)
    payload = json.dumps(
        {
            "proposed_experiment": "Roll die_C 600 times and test P(6) = 1/6.",
            "expected_cost": "1 s CPU",
            "next_claim_toml": '[[relationships]]\nid = "D_next"\n',
        }
    )

    def fake_openai(url, body, headers):
        assert "/chat/completions" in url
        return {"choices": [{"message": {"content": payload}}]}

    doc = P.propose_with_llm(
        root,
        provider="openai",
        model="llama3.2",
        url="http://localhost:11434/v1",
        poster=fake_openai,
    )
    assert doc["n_answered"] == doc["n_questions"]
    assert doc["questions"][0]["answer"]["answered_by"] == "openai:llama3.2"

    out_g, who_g = P.call_llm(
        "hi",
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="k",
        poster=lambda u, b, h: {"candidates": [{"content": {"parts": [{"text": payload}]}}]},
    )
    assert who_g == "gemini:gemini-2.5-flash" and "600 times" in out_g["proposed_experiment"]

    out_a, who_a = P.call_llm(
        "hi",
        provider="anthropic",
        model="some-model",
        api_key="k",
        poster=lambda u, b, h: {"content": [{"type": "text", "text": payload}]},
    )
    assert who_a == "anthropic:some-model"
    assert "600 times" in out_a["proposed_experiment"]


def test_call_llm_without_credentials_raises_clear_error():
    with pytest.raises(RuntimeError, match="No LLM backend configured"):
        P.call_llm("test")


def test_mcp_server_stdio_lists_questions_proposes_experiment_and_updates_dashboard(tmp_path):
    """A whole conversation with the server, one request per line. The notification has no id and gets no answer."""
    root = _fixture(tmp_path)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "claimcheck_list_questions", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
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
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "claimcheck_validate", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "no_such_tool", "arguments": {}},
        },
    ]
    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    stdout = io.StringIO()
    assert M.serve(root, stdin=stdin, stdout=stdout) == 0

    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6]
    assert responses[0]["result"]["serverInfo"] == {"name": "claimcheck", "version": __version__}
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


def test_a_line_that_is_not_a_request_is_answered_and_does_not_end_the_server(tmp_path):
    out = io.StringIO()
    ping = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"})
    assert M.serve(tmp_path, stdin=io.StringIO(f"[]\nnull\n{{cut off\n{ping}\n"), stdout=out) == 0
    # In JSON-RPC, -32600 stands for a request that is not valid, and -32700 for text that is not JSON.
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r.get("error", {}).get("code") for r in replies] == [-32600, -32600, -32700, None] and replies[-1][
        "id"
    ] == 7


def test_the_advice_for_a_claim_without_an_interval_does_not_speak_of_one(tmp_path):
    rows = [
        {
            "id": "C1",
            "x": "d.v",
            "y": "d.v",
            "method": "mean",
            "claimed": 1.0,
            "verdict": "unverifiable",
            "n_units": 40,
            "resampling_unit": "s",
            "why": "1 of 41 usable row(s) have no 's' label",
        }
    ]
    root = _fixture(tmp_path)
    (root / "results" / "claims.json").write_text(json.dumps({"project": "p", "relationships": rows}))
    (q,) = [q for q in P.extract_questions(root) if q["kind"] == "unverifiable"]
    assert q["suggested_experiment"].startswith("Mend what the reason names.")


def test_the_server_uses_the_streams_of_the_moment(tmp_path, monkeypatch):
    """Whoever puts another stream in the place of the standard output is asked when the server runs, not before."""
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"))
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert M.serve(tmp_path) == 0
    assert json.loads(sys.stdout.getvalue())["id"] == 1


def test_the_server_answers_when_the_context_has_a_date(tmp_path):
    """TOML knows dates and JSON does not, so a date is sent as text."""
    root = _fixture(tmp_path)
    toml = (root / "context.toml").read_text()
    (root / "context.toml").write_text(toml.replace('level = "toy"', 'level = "toy"\nretrieved = 2026-01-02'))
    call = {"id": 1, "method": "tools/call", "params": {"name": "claimcheck_get_context", "arguments": {}}}
    assert '"retrieved": "2026-01-02"' in M.handle_message(root, call)["result"]["content"][0]["text"]


def test_the_examples_in_the_schema_can_be_registered_as_they_are(tmp_path):
    (tmp_path / "data").mkdir()
    rows = "".join(f"b{i},water,{i % 2},0.{i},0.{i},0.{9 - i}\n" for i in range(8))
    (tmp_path / "data" / "errors.csv").write_text("batch,solvent,is_charged,error,error_copy,random\n" + rows)
    (tmp_path / "data" / "runs.csv").write_text("run,converged\nr1,1\nr2,0\n")
    examples = M.call_tool(tmp_path, "claimcheck_get_schema", {})["examples"]
    for block in examples.values():
        assert M.call_tool(tmp_path, "claimcheck_register_claim", {"toml_block": block})["n_warnings"] == 0
    assert M.call_tool(tmp_path, "claimcheck_validate", {})["n_claims"] == len(examples)


def test_mcp_dice_lab_tools_enforce_three_dice_limit_and_register_claims(tmp_path):
    """Two tools of the server roll dice and count the results. They use the `dice_lab.py` of the dice tutorial."""
    lab_src = Path(__file__).resolve().parents[1] / "tutorials" / "T001_loaded_dice_and_claims" / "dice_lab.py"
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
    # How many sessions there are without `n_sessions` is up to `dice_lab.py`: 10, as the tutorial says.
    M.call_tool(tmp_path, "claimcheck_roll_dice", {"die_ids": ["die_01"], "out_csv": "data/pilot.csv"})
    pilot = M.call_tool(tmp_path, "claimcheck_get_dice_statistics", {"csv_path": "data/pilot.csv"})
    assert pilot["statistics"]["die_01"]["n_sessions"] == 10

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
            "toml_block": ('[[datasets]]\nid = "b1"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/b1.csv"]\n'),
        },
    )
    assert reg["status"] == "registered"
    assert "datasets = []" not in (tmp_path / "context.toml").read_text()


def test_mcp_schema_context_upsert_rejection_and_remove_crud(tmp_path):
    root = _fixture(tmp_path)

    schema = M.call_tool(root, "claimcheck_get_schema", {})
    assert schema["methods"]["mean"] == "value"
    assert schema["methods"]["pearson"] == "correlation"
    assert schema["sections"]["project"]["optional"] == ["title", "context", "license"]
    assert {"mean", "binomial_count", "mean_diff", "pool_check"} <= set(schema["examples"])

    before = M.call_tool(root, "claimcheck_get_context", {})
    assert before["exists"] is True
    assert len(before["relationships"]) == 1

    # 1. A claim with an unknown method is refused, and the file stays as it was.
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

    # 2. A new column needs a unit. The message gives the block that is missing, and does not guess the unit.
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
    assert 'name = "is_six"\nunit = ""' in str(exc_info.value)
    assert (root / "context.toml").read_text() == original_toml

    # 3. With that block the claim is accepted, and a later claim with the same id replaces it.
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

    # 4. A claim, a variable and the answer to a question can be removed again.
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
    (tmp_path / "data" / "rolls.csv").write_text("session,face\nS1,6\nS2,6\nS3,6\nS4,6\nS5,6\nS6,6\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "fallback_demo"\n\n'
        '[[datasets]]\nid = "rolls"\norigin = "computed"\nlevel = "toy"\n'
        'files = ["data/rolls.csv"]\n\n'
        '[[variables]]\ndataset = "rolls"\nname = "face"\nunit = "number"\n\n'
        '[[relationships]]\nid = "D1"\nx = "rolls.face"\ny = "rolls.face"\n'
        'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
    )

    # Without Snakemake, Python runs the steps one after another.
    monkeypatch.setattr(W, "_find_snakemake", lambda *_: None)
    out = M.call_tool(tmp_path, "claimcheck_run_snakemake", {})
    assert out["mode"] == "python-fallback"
    assert out["returncode"] == 0
    assert out["verdicts"] == {"refuted": 1}
    assert (tmp_path / "results" / "claims.json").is_file()
    assert (tmp_path / "results" / "croissant.json").is_file()
    assert (tmp_path / "results" / "proposals.json").is_file()
    assert (tmp_path / "results" / "dashboard.html").is_file()

    # A table with a header and no rows: the message has the reason.
    (tmp_path / "data" / "rolls.csv").write_text("session,face\n")
    with pytest.raises(RuntimeError) as exc_fb:
        M.call_tool(tmp_path, "claimcheck_run_snakemake", {})
    msg_fb = str(exc_fb.value)
    assert "has a header and no rows" in msg_fb

    # Snakemake prints long commands around an error. The summary has to begin with the error. The command of an
    # installed claimcheck begins with the Python.
    for start in ("PYTHONPATH=/x python", "/env/bin/python", "'/my env/bin/python'", "python3"):
        noisy_snakemake = (
            "Building DAG of jobs...\n"
            "  ERROR   D1  [method] unknown method 'bogus'\n"
            "Error in rule check_claims:\n"
            "shell:\n"
            + f"{start} -m claimcheck.validate . && " * 60
            + "\nCommand 'set -euo pipefail; "
            + "x" * 2500
            + "' returned non-zero exit status 1.\n"
            "Exiting because a job execution failed. Look above for error message\n"
        )
        summary = W._extract_error_summary(noisy_snakemake, "snakemake -c1")
        assert "unknown method 'bogus'" in summary.splitlines()[0]
        assert "set -euo pipefail" not in summary and "claimcheck.validate" not in summary


def test_the_run_reply_carries_each_reason_and_each_warning(tmp_path, monkeypatch):
    """An agent that reads only this reply must see why, and see a warning together with the verdict it is about."""
    (tmp_path / "rolls.csv").write_text(
        "session,face\n" + "".join(f"S{i},{face}\n" for i, face in enumerate((1, 6, 3, 4, 2, 5, 6, 1)))
    )
    claim = '\n[[relationships]]\nid = "{}"\nx = "rolls.face"\ny = "rolls.face"\nkind = "value"\nmethod = "mean"\nresampling_unit = "session"\n{}\n'
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "reply"\n\n[[datasets]]\nid = "rolls"\norigin = "computed"\nfiles = ["rolls.csv"]\n\n'
        '[[variables]]\ndataset = "rolls"\nname = "face"\nunit = "number"\n'
        + claim.format("NO_LIMIT", "claimed = 3.4")
        + claim.format("LIMIT", "claimed = 3.4\nmax_ci_width = 5.0")
    )
    (tmp_path / "README.md").write_text("The mean is 3.50 [3.40, 3.60].\n")
    monkeypatch.setattr(W, "_find_snakemake", lambda *_: None)
    reply = M.call_tool(tmp_path, "claimcheck_run_snakemake", {"target": "results/claims.json"})
    stored = json.loads((tmp_path / "results" / "claims.json").read_text())
    assert [(c["id"], c["verdict"], c["why"], c["spec_error"]) for c in reply["claims"]] == [
        (r["id"], "agrees", r["why"], None) for r in stored["relationships"]
    ]
    mine = [w for w in reply["warnings"] if w.split()[0] in ("NO_WIDTH_LIMIT", "PROSE_CONFLICT")]
    assert mine[0] == f"NO_WIDTH_LIMIT NO_LIMIT (advice) {stored['warnings'][0]['why']}"
    assert mine[1].startswith(f"PROSE_CONFLICT NO_LIMIT {tmp_path}/README.md:1 ") and len(mine) == 2, mine


def test_connect_claude_mcp_uses_local_scope_and_removes_untrusted_mcp_json(tmp_path, monkeypatch):
    """Claude Code asks whether to trust a `.mcp.json` file. A server that is registered with `claude mcp add` needs
    none, so by default there is no such file."""
    stale_mcp = tmp_path / ".mcp.json"
    stale_mcp.write_text('{"mcpServers": {}}\n')

    calls: list[list[str]] = []
    self_tests: list[str | None] = []
    real_run = subprocess.run

    def fake_which(cmd: str) -> str | None:
        return "/usr/local/bin/claude" if cmd == "claude" else None

    def fake_run(argv, *args, **kwargs):
        if argv and argv[0] == "/usr/local/bin/claude":
            calls.append(list(argv))
            # The real one takes the entry out of the file, and leaves an empty list behind.
            if argv[1:5] == ["mcp", "remove", "-s", "project"] and stale_mcp.is_file():
                servers = json.loads(stale_mcp.read_text())["mcpServers"]
                servers.pop(argv[5], None)
                stale_mcp.write_text(json.dumps({"mcpServers": servers}))
            return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")
        self_tests.append(kwargs["env"].get("PYTHONPATH"))
        return real_run(argv, *args, **kwargs)

    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(M.shutil, "which", fake_which)
    monkeypatch.setattr(M.subprocess, "run", fake_run)

    info = M.connect_claude_mcp(tmp_path)
    assert info["ok"] is True
    assert info["scope"] == "local"
    assert self_tests == [str(REPO)], "the server is tried as it is registered"
    assert info["mcp_json"] is None
    assert not stale_mcp.exists(), ".mcp.json must be deleted by default"

    add_calls = [c for c in calls if c[:3] == ["/usr/local/bin/claude", "mcp", "add"]]
    assert len(add_calls) == 1
    assert add_calls[0][:5] == ["/usr/local/bin/claude", "mcp", "add", "-s", "local"]
    env = add_calls[0].index("--env")
    assert add_calls[0][env : env + 3] == ["--env", f"PYTHONPATH={REPO}", "--"]

    # The file is written if somebody asks for it.
    info_opt = M.connect_claude_mcp(tmp_path, write_mcp_json=True)
    assert info_opt["mcp_json"] == str(stale_mcp)
    assert list(json.loads(stale_mcp.read_text())["mcpServers"]) == ["claimcheck"]
    assert json.loads(stale_mcp.read_text())["mcpServers"]["claimcheck"]["env"] == {"PYTHONPATH": str(REPO)}

    # An installed claimcheck is found without its folder, unless it is one that PYTHONPATH leads to.
    for variable in ("", "/apps/claimcheck/site-packages"):
        with monkeypatch.context() as m:
            m.setattr(W, "checkout", lambda: None)
            m.setattr(M, "_self_test_mcp", lambda *args: None)
            m.setenv("PYTHONPATH", variable)
            M.connect_claude_mcp(tmp_path, write_mcp_json=True)
        last = [c for c in calls if c[:3] == ["/usr/local/bin/claude", "mcp", "add"]][-1]
        assert (f"PYTHONPATH={variable}" in last) == ("--env" in last) == bool(variable)
        env_in_file = json.loads(stale_mcp.read_text())["mcpServers"]["claimcheck"]["env"]
        assert env_in_file == ({"PYTHONPATH": variable} if variable else {})
    M.connect_claude_mcp(tmp_path, write_mcp_json=True)

    # The servers of other programs in that file are not ours to delete.
    listed = json.loads(stale_mcp.read_text())["mcpServers"]
    other = {"my-database": {"command": "my-db"}}
    stale_mcp.write_text(json.dumps({"mcpServers": {**listed, **other}}))
    M.connect_claude_mcp(tmp_path)
    assert json.loads(stale_mcp.read_text())["mcpServers"] == other
    M.connect_claude_mcp(tmp_path, write_mcp_json=True)
    assert json.loads(stale_mcp.read_text())["mcpServers"] == {**other, **listed}


CLAIM = """[[relationships]]
id = "{0}"
x = "m.a"
y = "m.b"
kind = "correlation"
method = "pearson"
claimed = 0.5
"""


def _new_project(tmp_path: Path) -> Path:
    csv = tmp_path / "m.csv"
    csv.write_text("a,b\n1,2\n2,3\n3,5\n")
    return Path(scaffold.scaffold(tmp_path / "new", csv)["directory"])


def test_registering_a_claim_keeps_every_line_that_it_does_not_change(tmp_path):
    """Comments in `context.toml`, from `scaffold` or from a person, have to survive when an agent registers a
    claim. Only the lines about the two new columns change."""
    root = _new_project(tmp_path)
    before = (root / "context.toml").read_text().splitlines()
    units = "".join(f'[[variables]]\ndataset = "m"\nname = "{c}"\nunit = "1"\n' for c in "ab")
    M.call_tool(root, "claimcheck_register_claim", {"toml_block": units + CLAIM.format("C1")})
    after = (root / "context.toml").read_text().splitlines()
    lost = [line for line in difflib.ndiff(before, after) if line.startswith("- ")]
    assert lost and all(
        "description = " in line or "NO UNIT DECLARED" in line or line.startswith("- # ") for line in lost
    )
    assert len(lost) == 4, "a description and its line of advice, for each of two columns"

    # A claim that is registered and removed again leaves nothing behind.
    M.call_tool(root, "claimcheck_register_claim", {"toml_block": CLAIM.format("C2")})
    M.call_tool(root, "claimcheck_remove_claim", {"claim_id": "C2"})
    assert (root / "context.toml").read_text().split() == "\n".join(after).split()


def test_agents_that_register_at_the_same_time_lose_no_claim(tmp_path):
    """Each agent reads the file, checks it and writes it back. If they did not wait for each other, the last one
    would remove the claims of the others."""
    root = _new_project(tmp_path)
    code = (
        "import sys; from pathlib import Path; from claimcheck.mcp_server import call_tool\n"
        "call_tool(Path(sys.argv[1]), 'claimcheck_register_claim', {'toml_block': sys.argv[2], 'allow_missing_units': True})"
    )
    agents = [
        subprocess.Popen([sys.executable, "-c", code, str(root), CLAIM.format(f"C{i}")], cwd=REPO) for i in range(6)
    ]
    assert [a.wait(timeout=60) for a in agents] == [0] * 6
    said = tomllib.loads((root / "context.toml").read_text())
    assert sorted(r["id"] for r in said["relationships"]) == [f"C{i}" for i in range(6)]


def test_a_research_block_is_written_and_not_only_accepted(tmp_path):
    root = _new_project(tmp_path)
    M.call_tool(root, "claimcheck_register_claim", {"toml_block": "[research]\nmax_parallel_subagents = 2\n"})
    assert tomllib.loads((root / "context.toml").read_text())["research"]["max_parallel_subagents"] == 2


def test_a_key_with_a_line_break_is_put_in_quotes():
    assert M._toml_key("a\n") == '"a\\n"'


def test_new_tables_come_in_the_same_order_every_time(tmp_path):
    """The names of the tables are kept in a set, and Python goes through a set in another order in every run."""
    code = (
        "import sys; from pathlib import Path; from claimcheck.mcp_server import call_tool\n"
        "call_tool(Path(sys.argv[1]), 'claimcheck_register_claim', {'toml_block': '[units]\\na=\"1\"\\n[research]\\nb=1\\n[jobs]\\n'})"
    )
    for seed in "1234":
        (tmp_path / "context.toml").write_text('[project]\nname = "p"\n')
        subprocess.run(
            [sys.executable, "-c", code, str(tmp_path)], cwd=REPO, env={**os.environ, "PYTHONHASHSEED": seed}
        )
        assert list(tomllib.loads((tmp_path / "context.toml").read_text())) == ["project", "jobs", "research", "units"]


def test_remove_claim_clears_malformed_variable_entries_and_unblocks_register_claim(tmp_path):
    """A `[[variables]]` block without `dataset` and `name` stops every new claim. It has no name to remove it by, so
    its place in the file is used: `variables[1]` is the second one."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "r.csv").write_text("session,face\nS1,4\nS2,3\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "bad_var"\n\n'
        '[[datasets]]\nid = "d1"\norigin = "computed"\nfiles = ["data/r.csv"]\n\n'
        '[[variables]]\ndataset = "d1"\nname = "face"\nunit = "number"\n\n'
        '[[variables]]\nid = "d1.face"\n'
    )
    # While the broken block is there, no claim is accepted.
    with pytest.raises(ValueError, match=r"variables\[1\]"):
        M.call_tool(
            tmp_path,
            "claimcheck_register_claim",
            {
                "toml_block": (
                    '[[relationships]]\nid = "C1"\nx = "d1.face"\ny = "d1.face"\n'
                    'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
                ),
            },
        )
    rem = M.call_tool(tmp_path, "claimcheck_remove_claim", {"variable": "variables[1]"})
    assert rem["removed"]["variables"] == ["variables[1]"]
    ok = M.call_tool(
        tmp_path,
        "claimcheck_register_claim",
        {
            "toml_block": (
                '[[relationships]]\nid = "C1"\nx = "d1.face"\ny = "d1.face"\n'
                'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
            ),
        },
    )
    assert ok["status"] == "registered" and ok["n_relationships"] == 1


def test_propose_emits_initial_screening_and_untested_surface_prompts_in_dice_lab(tmp_path):
    """In the dice tutorial the first question is how to start, and later ones ask for what has not been tried."""
    (tmp_path / "results").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "dice_lab.py").write_text("# marker\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t001"\ndatasets = []\nvariables = []\nrelationships = []\n'
    )
    (tmp_path / "results" / "claims.json").write_text(json.dumps({"project": "t001", "relationships": []}))

    q0 = P.extract_questions(tmp_path)
    assert [q["id"] for q in q0] == ["Q_INITIAL_SCREENING"]

    # The dice were rolled on felt only, so the next question is about glass.
    (tmp_path / "data" / "felt.csv").write_text("session,surface,face\nS1,felt,3\nS2,felt,4\n")
    (tmp_path / "context.toml").write_text(
        '[project]\nname = "t001"\n\n[[datasets]]\nid = "d1_felt"\norigin = "computed"\nfiles = ["data/felt.csv"]\n'
    )
    (tmp_path / "results" / "claims.json").write_text(
        json.dumps(
            {
                "project": "t001",
                "relationships": [
                    {
                        "id": "D1",
                        "x": "d1_felt.face",
                        "y": "d1_felt.face",
                        "kind": "value",
                        "method": "mean",
                        "claimed": 3.5,
                        "estimate": 3.5,
                        "ci_lo": 3.2,
                        "ci_hi": 3.8,
                        "verdict": "agrees",
                        "why": "inside CI",
                    }
                ],
            }
        )
    )
    q1_ids = {q["id"] for q in P.extract_questions(tmp_path)}
    assert "Q_UNTESTED_SURFACE_glass" in q1_ids


def test_mcp_init_project_and_log_subagent_enforce_brief_and_disjoint_waves(tmp_path):
    proj = tmp_path / "mcp_mar"
    init_res = M.call_tool(tmp_path, "claimcheck_init_project", {"directory": str(proj)})
    assert init_res["multi_agent"] is True
    assert (proj / "research" / "plan.md").is_file()
    assert (proj / "AGENTS.md").is_file()

    schema = M.call_tool(proj, "claimcheck_get_schema", {})
    assert schema["research_workflow"]["pattern"] == "orchestrator-worker"

    # An objective of one word tells an agent nothing. It needs 15 characters or more.
    with pytest.raises(ValueError, match="15 characters"):
        M.call_tool(
            proj,
            "claimcheck_log_subagent",
            {
                "id": "bad_short",
                "objective": "short",
                "output_format": "CSV",
                "tools_and_sources": ["primary_source"],
                "task_boundaries": {"owned_paths": ["data/x.csv"], "max_tool_calls": 5},
            },
        )

    # The first agent of wave 1 gets a folder of its own.
    r1 = M.call_tool(
        proj,
        "claimcheck_log_subagent",
        {
            "id": "sub_a",
            "wave": 1,
            "effort_tier": "comparison",
            "objective": "Collect primary measurements for condition A.",
            "output_format": "CSV with unit annotations",
            "tools_and_sources": ["claimcheck_get_schema", "primary_source"],
            "task_boundaries": {
                "owned_paths": ["data/arm_a"],
                "excluded_paths": ["data/arm_b"],
                "max_tool_calls": 12,
            },
        },
    )
    assert r1["status"] == "added" and r1["n_records"] == 1

    # The agents of one wave work at the same time, so nobody else may write into that folder.
    with pytest.raises(ValueError, match="wave 1 collision"):
        M.call_tool(
            proj,
            "claimcheck_log_subagent",
            {
                "id": "sub_overlap",
                "wave": 1,
                "effort_tier": "comparison",
                "objective": "Attempt overlapping write inside condition A directory.",
                "output_format": "CSV",
                "tools_and_sources": ["primary_source"],
                "task_boundaries": {
                    "owned_paths": ["data/arm_a/table.csv"],
                    "max_tool_calls": 12,
                },
            },
        )

    # Another folder is fine.
    r2 = M.call_tool(
        proj,
        "claimcheck_log_subagent",
        {
            "id": "sub_b",
            "wave": 1,
            "effort_tier": "comparison",
            "objective": "Collect primary measurements for condition B.",
            "output_format": "CSV with unit annotations",
            "tools_and_sources": ["claimcheck_get_schema", "primary_source"],
            "task_boundaries": {
                "owned_paths": ["data/arm_b"],
                "excluded_paths": ["data/arm_a"],
                "max_tool_calls": 12,
            },
        },
    )
    assert r2["status"] == "added" and r2["n_records"] == 2

    # An entry with a known id replaces the old one, and does not collide with itself.
    r1_upd = M.call_tool(
        proj,
        "claimcheck_log_subagent",
        {
            "id": "sub_a",
            "wave": 1,
            "effort_tier": "comparison",
            "objective": "Collect primary measurements for condition A (updated).",
            "output_format": "CSV with unit annotations",
            "tools_and_sources": ["claimcheck_get_schema", "primary_source"],
            "task_boundaries": {
                "owned_paths": ["data/arm_a"],
                "excluded_paths": ["data/arm_b"],
                "max_tool_calls": 12,
            },
            "status": "completed",
        },
    )
    assert r1_upd["status"] == "updated" and r1_upd["n_records"] == 2


@pytest.mark.parametrize(
    "tool",
    [
        "claimcheck_get_verdicts",
        "claimcheck_list_questions",
        "claimcheck_propose_experiment",
        "claimcheck_build_dashboard",
    ],
)
def test_before_a_first_run_the_error_names_the_step_that_makes_the_verdicts(tmp_path, tool):
    """The error names a command and a tool. An agent without a terminal cannot run the command, and a person
    without an agent cannot call the tool."""
    (tmp_path / "context.toml").write_text('[project]\nname = "p"\n')
    with pytest.raises(
        FileNotFoundError,
        match=r"python -m claimcheck\.relate .* \(an AI assistant: the tool `claimcheck_run_snakemake`\)",
    ):
        M.call_tool(tmp_path, tool, {"question_id": "Q", "proposed_experiment": "x"})
    assert "claimcheck_run_snakemake" in {t["name"] for t in M.TOOLS}


def test_the_document_lists_every_tool():
    listed = re.findall(r"^- `(claimcheck_\w+)`:", (REPO / "docs" / "propose_and_mcp.md").read_text(), re.M)
    assert sorted(listed) == sorted(tool["name"] for tool in M.TOOLS)
