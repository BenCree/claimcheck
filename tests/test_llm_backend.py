"""What is sent to a language model, where the keys go, and what is kept when it fails.

No real model is asked. A small server on this computer answers in its place, by the two ways a user
reaches a model: [ASK LLM] on the served page and `python -m claimcheck.propose <dir> --llm`.
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from _dash import LLM_ENV, StubLLM, no_llm_env, project, serving, stub_claude

from claimcheck import dashboard as D
from claimcheck import propose as P

ANSWER = {
    "proposed_experiment": "Roll it 600 more times.",
    "expected_cost": "1 s",
    "next_claim_toml": '[[relationships]]\nid = "NEXT"',
}


@pytest.fixture(autouse=True)
def _quiet_env(monkeypatch, tmp_path):
    """Take away the keys of whoever runs the tests, and put a stand-in for `claude` on PATH."""
    no_llm_env(monkeypatch)
    stub_claude(tmp_path / "bin", monkeypatch)


def _answers(root: Path) -> list:
    """The stored answers, with None for a question that is still open."""
    doc = json.loads((root / "results" / "proposals.json").read_text())
    return [q["answer"] for q in doc["questions"]]


def _anthropic(*blocks: dict, stop: str = "end_turn") -> dict:
    """A reply in the form that Anthropic's API has."""
    return {"type": "message", "role": "assistant", "content": list(blocks), "stop_reason": stop}


# A reply can begin with a block of the model's thinking. The text comes after it.
THINKING = {"type": "thinking", "thinking": "", "signature": "c2ln"}


# ── one place for the model names, and replies that begin with thinking ──────


def test_the_page_and_the_command_line_ask_for_the_same_default_model(tmp_path, monkeypatch, capsys):
    root = project(tmp_path / "p")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-dummy")
    with StubLLM(_anthropic({"type": "text", "text": json.dumps(ANSWER)})) as llm:
        with serving(root) as c:
            page = c.get("/").text
            r = c.post(
                "/api/ask",
                {
                    "provider": "anthropic",
                    "url": f"{llm.url}/v1/messages",
                    "api_key": "typed-dummy",
                    "prompt": "next?",
                },
            )
            assert r.status == 200, r.text
        assert P.main([str(root), "--llm", "--provider", "anthropic", "--url", f"{llm.url}/v1/messages"]) == 0
    capsys.readouterr()
    assert len(llm.seen) >= 2
    asked = {s["body"]["model"] for s in llm.seen}
    # Thinking counts towards max_tokens: with too few a reply ends before its text.
    assert min(s["body"]["max_tokens"] for s in llm.seen) >= 8000
    assert asked == {P.DEFAULT_MODELS["anthropic"]}

    for provider, name in P.DEFAULT_MODELS.items():
        assert f"{provider} {name}" in page, "it must say what an empty box stands for"
    for path in (Path(P.__file__), Path(D.__file__)):
        for name in P.DEFAULT_MODELS.values():
            want = 1 if path == Path(P.__file__) else 0
            code = re.sub(r"CLAIMCHECK_LLM_MODEL=\S+", "", path.read_text())  # the example command names one too
            assert code.count(name) == want, (path.name, name)


def test_text_is_found_after_a_thinking_block(tmp_path):
    root = project(tmp_path / "p")
    reply = _anthropic(THINKING, {"type": "text", "text": json.dumps(ANSWER)})
    with StubLLM(reply) as llm:
        url = f"{llm.url}/v1/messages"
        doc = P.propose_with_llm(root, provider="anthropic", url=url, api_key="typed-dummy")
        assert doc["n_answered"] == doc["n_questions"] > 0
        assert all(a["proposed_experiment"] == ANSWER["proposed_experiment"] for a in _answers(root))
        with serving(root) as c:
            r = c.post("/api/ask", {"provider": "anthropic", "url": url, "api_key": "k", "prompt": "?"})
        assert r.json["reply"] == json.dumps(ANSWER), "only the text, not the other blocks"


def test_a_gemini_thought_is_not_taken_for_the_answer(tmp_path):
    root = project(tmp_path / "p")
    reply = {
        "candidates": [
            {"content": {"parts": [{"text": "Let me think.", "thought": True}, {"text": "Roll "}, {"text": "again."}]}}
        ]
    }
    with StubLLM(reply) as llm, serving(root) as c:
        r = c.post("/api/ask", {"provider": "gemini", "url": f"{llm.url}/g", "api_key": "k", "prompt": "?"})
    assert r.json["reply"] == "Roll again."


@pytest.mark.parametrize(
    ("provider", "reply", "reason"),
    [
        ("anthropic", _anthropic(THINKING, stop="max_tokens"), "max_tokens"),
        ("anthropic", _anthropic({"type": "text", "text": "I can"}, stop="refusal"), "refusal"),
        ("anthropic", {"unexpected": 1}, "shape"),
        ("openai", {"choices": [{"message": {"content": None}, "finish_reason": "content_filter"}]}, "content_filter"),
        ("gemini", {"candidates": [{"finishReason": "SAFETY"}]}, "shape"),
    ],
)
def test_a_reply_without_an_answer_is_an_error_and_is_not_recorded(tmp_path, provider, reply, reason):
    root = project(tmp_path / "p")
    with StubLLM(reply) as llm:
        with serving(root) as c:
            r = c.post("/api/ask", {"provider": provider, "url": llm.url, "api_key": "k", "prompt": "?"})
        assert r.status == 502 and reason in r.json["error"], r.text
        with pytest.raises(RuntimeError, match=reason):
            P.propose_with_llm(root, provider=provider, url=llm.url, api_key="k")
    assert len(_answers(root)) == 3 and not any(_answers(root))


# ── answers are kept ─────────────────────────────────────────────────────────


def test_answers_already_paid_for_survive_a_failure(tmp_path, capsys):
    """The third request fails, and the first two answers are kept."""
    root = project(tmp_path / "p")
    fail_at = [3]

    def reply(_req):
        fail_at[0] -= 1
        if fail_at[0] == 0:
            return 529, {"error": {"message": "overloaded"}}
        return 200, {"choices": [{"message": {"content": json.dumps(ANSWER)}}]}

    with StubLLM(reply) as llm:
        argv = [str(root), "--llm", "--provider", "openai", "--url", llm.url]
        assert P.main(argv) == 1
        err = capsys.readouterr().err
        assert "529" in err and "overloaded" in err and "2 answer(s)" in err and "Traceback" not in err
        kept = _answers(root)
        assert len(kept) == 3 and [a is not None for a in kept] == [True, True, False]
        assert "ANSWERED: 2" in (root / "results" / "dashboard.html").read_text()

        # The next run asks only what is still open.
        n = len(llm.seen)
        assert P.main(argv) == 0
        assert len(llm.seen) == n + 1 and all(_answers(root))


# ── where keys go ────────────────────────────────────────────────────────────


def _key_in(request: dict) -> str:
    h = request["headers"]
    return h.get("authorization", "").removeprefix("Bearer ") or h.get("x-api-key", "") or h.get("x-goog-api-key", "")


@pytest.mark.parametrize("provider", ["openai", "ollama", "gemini", "anthropic"])
def test_a_key_from_the_environment_never_goes_to_an_address_from_the_page(tmp_path, monkeypatch, provider):
    for name in ("CLAIMCHECK_LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "env-secret-dummy")
    root = project(tmp_path / "p")
    with StubLLM() as llm, serving(root) as c:
        ask = {"provider": provider, "url": f"{llm.url}/x", "model": "m", "prompt": "?"}
        r = c.post("/api/ask", ask)
        assert "env-secret-dummy" not in json.dumps(llm.seen) + r.text
        if provider in ("gemini", "anthropic"):
            assert r.status == 502 and not llm.seen
            assert "API Key box" in r.json["error"]
        else:  # a local server without a key is an ordinary case
            assert r.status == 200 and _key_in(llm.seen[-1]) == ""

        # A key typed beside the address is meant for it.
        r = c.post("/api/ask", {**ask, "api_key": "typed-dummy"})
        assert r.status == 200 and _key_in(llm.seen[-1]) == "typed-dummy"
        assert "typed-dummy" not in llm.seen[-1]["path"]


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_a_key_from_the_environment_goes_to_the_providers_own_address(tmp_path, monkeypatch, provider):
    """In a header: an address is written to proxy logs and into error messages. Nothing leaves
    the machine here, because the function that opens the connection is replaced."""
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "env-secret-dummy")
    root = project(tmp_path / "p")
    sent: list[tuple[str, dict]] = []

    def capture(url, body, headers):
        assert "temperature" not in json.dumps(body), "some models refuse one"
        sent.append((url, {k.lower(): v for k, v in headers.items()}))
        return {
            "choices": [{"message": {"content": "ok"}}],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}],
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
        }

    monkeypatch.setattr(P, "_post_json", capture)
    with serving(root) as c:
        r = c.post("/api/ask", {"provider": provider, "url": "", "prompt": "?"})
        assert r.status == 200, r.text
    ((url, headers),) = sent
    assert url == P.DEFAULT_ENDPOINTS[provider].format(model=P.DEFAULT_MODELS[provider])
    assert url.startswith("https://") and "key" not in url
    assert _key_in({"headers": headers}) == "env-secret-dummy"


def _untouched(page: str, provider: str) -> dict:
    """What [ASK LLM] posts when a person picks `provider` and touches no other box."""

    def box(name: str) -> str:
        tag = re.search(rf"<input id='{name}'[^>]*>", page).group(0)
        value = re.search(r" value='([^']*)'", tag)
        return html.unescape(value.group(1)) if value else ""

    assert not re.search(r"getElementById\('cc-(url|model)'\)\.value=", page), "a script fills a box"
    return {"provider": provider, "model": box("cc-model"), "url": box("cc-url"), "api_key": "", "prompt": "?"}


@pytest.mark.parametrize("provider", ["openai", "ollama", "gemini", "anthropic"])
def test_empty_boxes_stand_for_the_servers_own_settings(tmp_path, monkeypatch, provider):
    """An address that the page filled in would win over the one of a lab's server, and send the
    provider the lab's key, the question and the state of the project."""
    root = project(tmp_path / "p")
    ok = StubLLM().reply
    lab_reply = lambda req: (200, ok) if _key_in(req) == "lab-dummy" else (401, {"error": "no key"})  # noqa: E731
    with StubLLM(lab_reply) as lab, StubLLM() as official, serving(root) as c:
        monkeypatch.setitem(P.DEFAULT_ENDPOINTS, provider, f"{official.url}/v1/chat/completions")
        monkeypatch.setenv("CLAIMCHECK_LLM_PROVIDER", provider)
        monkeypatch.setenv("CLAIMCHECK_LLM_URL", f"{lab.url}/v1")
        monkeypatch.setenv("CLAIMCHECK_LLM_API_KEY", "lab-dummy")
        monkeypatch.setenv("CLAIMCHECK_LLM_MODEL", "lab-model")
        r = c.post("/api/ask", _untouched(c.get("/").text, provider))
        assert official.seen == [], "the key, the question and the project went to the provider"
        assert r.status == 200 and r.json["by"] == f"{provider}:lab-model", r.text


@pytest.mark.parametrize(
    "settings",
    [
        {"CLAIMCHECK_LLM_URL": "LAB"},
        {"CLAIMCHECK_LLM_PROVIDER": "ollama"},
        {"CLAIMCHECK_LLM_URL": "LAB", "CLAIMCHECK_LLM_PROVIDER": "gemini"},
        {"CLAIMCHECK_LLM_PROVIDER": "a-name-with-a-typo"},
    ],
)
def test_a_page_nobody_touched_asks_the_server_that_was_set_up(tmp_path, monkeypatch, settings):
    """`claude` is on PATH here, and it would send the project to Anthropic."""
    with StubLLM() as lab, serving(project(tmp_path / "p")) as c:
        monkeypatch.setitem(P.DEFAULT_ENDPOINTS, "ollama", f"{lab.url}/v1")
        monkeypatch.setenv("CLAIMCHECK_LLM_API_KEY", "lab-dummy")
        for name, value in settings.items():
            monkeypatch.setenv(name, value.replace("LAB", f"{lab.url}/v1"))
        page = c.get("/").text
        (chosen,) = re.findall(r"<option value='([^']+)' selected>", page)
        r = c.post("/api/ask", _untouched(page, chosen))
        assert r.status == 200 and len(lab.seen) == 1, r.text
    assert not (tmp_path / "bin" / "claude.log").exists()


@pytest.mark.parametrize("installed, chosen", [(True, "claude-cli"), (False, "ollama")])
def test_without_settings_the_page_picks_claude_code_or_this_computer(tmp_path, monkeypatch, installed, chosen):
    """A key in the environment is no request to spend it."""
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "dummy")
    if not installed:
        monkeypatch.setattr(D.shutil, "which", lambda _: None)
    with serving(project(tmp_path / "p")) as c:
        assert re.findall(r"<option value='([^']+)' selected>", c.get("/").text) == [chosen]


@pytest.mark.parametrize("has_address", [True, False])
def test_the_environments_backend_is_one_provider_and_the_others_keep_their_own(tmp_path, monkeypatch, has_address):
    """Else a lab server's key goes to whichever provider is picked. Without an address the
    settings belong to the provider that `propose --llm` would ask: the first with a key."""
    root = project(tmp_path / "p")
    monkeypatch.setenv("CLAIMCHECK_LLM_API_KEY", "lab-dummy")
    monkeypatch.setenv("CLAIMCHECK_LLM_MODEL", "lab-model")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-dummy")
    with StubLLM() as lab, StubLLM() as official:
        for provider in ("openai", "gemini", "anthropic"):
            monkeypatch.setitem(P.DEFAULT_ENDPOINTS, provider, f"{official.url}/{provider}/chat/completions")
        if has_address:
            monkeypatch.setenv("CLAIMCHECK_LLM_URL", f"{lab.url}/v1")
        with serving(root) as c:
            page = c.get("/").text
            r = c.post("/api/ask", _untouched(page, "anthropic"))
            assert r.json["by"] == f"anthropic:{P.DEFAULT_MODELS['anthropic']}"
            assert _key_in(official.seen[-1]) == "anthropic-dummy"
            # Google has no key of its own here, and is not offered another one.
            r = c.post("/api/ask", _untouched(page, "gemini"))
            assert r.status == 502 and "GEMINI_API_KEY" in r.json["error"] and len(official.seen) == 1
            # An address typed by hand gets none, not even the provider's own.
            r = c.post("/api/ask", {**_untouched(page, "openai"), "url": f"{official.url}/openai"})
            assert r.status == 200 and _key_in(official.seen[-1]) == ""
            assert lab.seen == []
            r = c.post("/api/ask", _untouched(page, "openai"))
            assert r.json["by"] == "openai:lab-model", r.text
            assert _key_in((lab if has_address else official).seen[-1]) == "lab-dummy"


@pytest.mark.parametrize("provider", ["openai", "ollama", "gemini", "anthropic"])
def test_the_command_line_sends_everything_to_the_one_backend_it_is_given(tmp_path, monkeypatch, provider):
    """There the settings are for whichever provider is asked for."""
    root = project(tmp_path / "p")
    monkeypatch.setenv("CLAIMCHECK_LLM_API_KEY", "lab-dummy")
    monkeypatch.setenv("CLAIMCHECK_LLM_MODEL", "lab-model")
    with StubLLM() as lab:
        monkeypatch.setenv("CLAIMCHECK_LLM_URL", f"{lab.url}/v1")
        assert P.main([str(root), "--llm", "--provider", provider]) == 0
        assert lab.seen and {_key_in(s) for s in lab.seen} == {"lab-dummy"}
    assert {a["answered_by"] for a in _answers(root)} == {f"{provider}:lab-model"}


def test_no_page_shows_the_servers_settings(tmp_path, monkeypatch):
    """A built page is a file that people publish, and whoever can connect can read a served one."""
    root = project(tmp_path / "p")
    monkeypatch.setenv("CLAIMCHECK_LLM_URL", "http://lab-host.example/v1?key=query-dummy")
    monkeypatch.setenv("CLAIMCHECK_LLM_MODEL", "lab-model-name")
    for name in ("CLAIMCHECK_LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "key-dummy")
    with serving(root) as c:
        for page in (c.get("/").text, D.build(root).read_text()):
            assert "id='cc-url'" in page
            for setting in ("lab-host.example", "query-dummy", "lab-model-name", "key-dummy"):
                assert setting not in page


def test_an_error_names_the_address_without_what_may_be_secret_in_it(tmp_path, capfd):
    root = project(tmp_path / "p")
    echo = lambda req: (400, {"error": f"bad request to https://x.example{req['path']} today"})  # noqa: E731
    refused = "without a user name, a password or a space"
    with StubLLM(echo) as llm, serving(root) as c:
        for url, said in (
            (f"{llm.url}/g?key=secret-dummy", "https://x.example/g today"),
            ("http://127.0.0.1:9/g?key=secret-dummy&x=1", "http://127.0.0.1:9/g ("),
            # An @ after the host is part of the path, and not the end of a password.
            ("http://127.0.0.1:9/run/@cf/some-model", "http://127.0.0.1:9/run/@cf/some-model ("),
            # An address with a password or a space in it is not quoted at all. If it is not valid either, nobody
            # can tell where the password ends.
            ("http://user:secret-dummy@127.0.0.1:9/g", refused),
            ("http://127.0.0.1:9/a b?key=secret-dummy", refused),
            ("http://127.0.0.1:notaport/g?key=secret-dummy", refused),
            ("user:secret-dummy@127.0.0.1:9/g", refused),
            ("http:/user:secret-dummy@127.0.0.1:9/g", refused),
            ("http://user:secret-dummy/2@127.0.0.1:9/g", refused),
        ):
            r = c.post("/api/ask", {"provider": "gemini", "url": url, "api_key": "k", "prompt": "?"})
            assert r.status == 502 and "secret-dummy" not in r.text, r.text
            assert said in r.json["error"], (url, r.text)
    assert "secret-dummy" not in capfd.readouterr().err


KEY = "sk-secret-dummy-0123456789"


@pytest.mark.parametrize("provider", ["openai", "ollama", "gemini", "anthropic"])
def test_a_key_with_a_line_break_is_mended_or_refused_and_never_shown(tmp_path, monkeypatch, capfd, provider):
    """A key read from a file or copied from a page often ends in a line break, and the error of
    `http.client` about it quotes the whole header."""
    root = project(tmp_path / "p")
    broken = f"{KEY[:12]}\n{KEY[12:]}"
    with StubLLM() as llm:
        with serving(root) as c:
            ask = {"provider": provider, "url": llm.url, "prompt": "?"}
            for key in (f"{KEY}\n", f" \t{KEY}\r\n"):
                r = c.post("/api/ask", {**ask, "api_key": key})
                assert r.status == 200 and _key_in(llm.seen[-1]) == KEY, r.text
            # In the middle it cannot be mended.
            n = len(llm.seen)
            for key in (broken, f"{KEY}\u2019", f"{KEY[:12]}\0{KEY[12:]}"):
                r = c.post("/api/ask", {**ask, "api_key": key})
                assert r.status == 502 and "line break" in r.json["error"], r.text
                assert "secret" not in r.text and "0123" not in r.text
            assert len(llm.seen) == n

        monkeypatch.setenv("CLAIMCHECK_LLM_URL", llm.url)
        again = [str(root), "--llm", "--overwrite", "--provider", provider]
        monkeypatch.setenv("CLAIMCHECK_LLM_API_KEY", f"{KEY}\n")
        assert P.main(again) == 0 and _key_in(llm.seen[-1]) == KEY
        for name in filter(None, ("CLAIMCHECK_LLM_API_KEY", P._KEY_VARIABLES.get(provider))):
            monkeypatch.delenv("CLAIMCHECK_LLM_API_KEY")
            monkeypatch.setenv(name, broken)
            assert P.main(again) == 1
            said = capfd.readouterr()
            assert "line break" in said.err
            assert "secret" not in said.out + said.err and "0123" not in said.out + said.err


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
@pytest.mark.parametrize("status", [401, 200])
def test_a_server_that_repeats_the_key_is_quoted_without_it(tmp_path, monkeypatch, capfd, provider, status):
    """Some services name the key they refuse. A long reply is cut, and the first half of a key
    that lies across the cut is not to be shown either."""
    root = project(tmp_path / "p")
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", KEY)
    padding = {"n": 0}
    echo = lambda req: (status, {"error": f"{'x' * padding['n']} unknown key {_key_in(req)}, sorry"})  # noqa: E731
    with StubLLM(echo) as llm, serving(root) as c:
        monkeypatch.setitem(P.DEFAULT_ENDPOINTS, provider, llm.url)
        for _ in range(2):
            r = c.post("/api/ask", {"provider": provider, "url": f"{llm.url}/typed", "api_key": KEY, "prompt": "?"})
            assert r.status == 502 and "unknown key" in r.json["error"], r.text
            assert "sk-secret" not in r.text
            assert P.main([str(root), "--llm", "--provider", provider]) == 1
            # The second time the key begins 10 characters before the cut at 600.
            padding["n"] = 590 - r.json["error"].index("[key]")
        assert {_key_in(s) for s in llm.seen} == {KEY} and len(llm.seen) == 4
    said = capfd.readouterr()
    assert "unknown key" in said.out + said.err and "sk-secret" not in said.out + said.err


def test_what_the_command_line_tool_says_is_quoted_without_the_key(tmp_path, capfd):
    root = project(tmp_path / "p")
    (tmp_path / "bin" / "claude").write_text(
        '#!/bin/sh\ncat > /dev/null\necho "rejected: $ANTHROPIC_API_KEY"\nexit 3\n'
    )
    with serving(root) as c:
        r = c.post("/api/ask", {"provider": "claude-cli", "api_key": f"{KEY}\n", "prompt": "?"})
    assert r.status == 502 and "status 3: rejected: " in r.json["error"], r.text
    assert "sk-secret" not in r.text + capfd.readouterr().err


# ── what an address may be ───────────────────────────────────────────────────


def test_only_http_addresses_are_opened(tmp_path):
    """`urllib` opens file: and ftp: too, and would return a local file that parses as a reply."""
    root = project(tmp_path / "p")
    secret = tmp_path / "private.json"
    secret.write_text(json.dumps({"candidates": [{"content": {"parts": [{"text": "file contents"}]}}]}))
    with StubLLM() as llm, serving(root) as c:
        for url in (secret.as_uri(), "ftp://127.0.0.1:9/x", "data:application/json,{}", "private.json", "http:///x"):
            r = c.post("/api/ask", {"provider": "gemini", "url": url, "api_key": "k", "prompt": "?"})
            assert r.status == 502 and "http" in r.json["error"], (url, r.text)
            assert "file contents" not in r.text
        with pytest.raises(RuntimeError, match="http"):
            P.call_llm("hi", provider="gemini", url=secret.as_uri(), api_key="k")
        assert (
            c.post(
                "/api/ask",
                {"provider": "gemini", "url": llm.url.replace("http", "HTTP"), "api_key": "k", "prompt": "?"},
            ).status
            == 200
        )


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_not_followed_with_the_key(tmp_path, status):
    root = project(tmp_path / "p")
    with StubLLM() as elsewhere:
        with StubLLM({}, status=status, headers={"Location": f"{elsewhere.url}/take"}) as llm:
            with serving(root) as c:
                r = c.post(
                    "/api/ask", {"provider": "anthropic", "url": llm.url, "api_key": "typed-dummy", "prompt": "?"}
                )
        assert len(llm.seen) == 1
        assert r.status == 502 and str(status) in r.json["error"]
        assert elsewhere.seen == []


def test_a_model_name_is_not_an_option_of_the_command_line_tool(tmp_path):
    root = project(tmp_path / "p")
    log = tmp_path / "bin" / "claude.log"
    with serving(root) as c:
        r = c.post("/api/ask", {"provider": "claude-cli", "model": "--dangerous-flag", "prompt": "?"})
        assert r.status == 502 and "model" in r.json["error"] and not log.exists()
        r = c.post("/api/ask", {"provider": "claude-cli", "model": "some-model", "prompt": "?"})
        assert r.status == 200 and r.json["reply"] == "stub claude reply"
    assert log.read_text().split() == ["-p", "--model", "some-model"]


def test_an_address_typed_beside_claude_code_is_refused(tmp_path):
    """`claude` talks to Anthropic only, so a key that belongs to another address would go there."""
    with StubLLM() as typed, serving(project(tmp_path / "p")) as c:
        r = c.post(
            "/api/ask", {"provider": "claude-cli", "url": f"{typed.url}/v1", "api_key": "typed-dummy", "prompt": "?"}
        )
        assert r.status == 502 and "takes no endpoint URL" in r.json["error"]
    assert not (tmp_path / "bin" / "claude.log").exists()


def test_an_error_answer_that_is_cut_short_is_still_a_message(tmp_path):
    with (
        StubLLM("busy", status=500, headers={"Content-Length": "500"}) as llm,
        pytest.raises(RuntimeError, match="returned HTTP 500"),
    ):
        P.ask_model("?", provider="openai", url=llm.url, api_key="k")


def test_a_request_that_goes_the_wrong_way_does_not_leave_this_machine(tmp_path):
    """The tests above check where requests go. If that breaks, they must not be the ones that
    send a key somewhere. (`.invalid` is reserved: nobody has that name.)"""
    root = project(tmp_path / "p")
    with serving(root) as c:
        for scheme in ("http", "https"):
            ask = {"provider": "openai", "url": f"{scheme}://provider.invalid/v1", "api_key": "k"}
            r = c.post("/api/ask", {**ask, "prompt": "?"})
            assert r.status == 502 and "refused" in r.json["error"], r.text
    # A command that a test starts keeps to it as well.
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "claimcheck.propose",
            str(root),
            "--llm",
            "--provider",
            "openai",
            "--url",
            "https://provider.invalid/v1",
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": str(Path(P.__file__).parents[1])},
    )
    assert done.returncode == 1 and "refused" in done.stdout + done.stderr, done


def test_every_environment_variable_these_tests_clear_is_the_whole_list():
    """If the package starts reading another key, these tests must start clearing it."""
    text = Path(P.__file__).read_text() + Path(D.__file__).read_text()
    read = set(re.findall(r'"(CLAIMCHECK_LLM_[A-Z_]+|[A-Z]+_API_KEY)"', text))
    assert read == set(LLM_ENV)
