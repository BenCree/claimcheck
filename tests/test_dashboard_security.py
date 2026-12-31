"""Who may talk to `--serve`: the page the server sent, and nobody else.

Listening on 127.0.0.1 does not keep other sites out: the browser that opens them is on this
machine. Each refusal is checked by its status and by the side effect that must not happen.
"""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path

import pytest
from _dash import (
    TOKEN_HEADER,
    Client,
    StubLLM,
    claims_doc,
    no_llm_env,
    project,
    serving,
    snakemake_lock,
    stub_claude,
    token_in,
)

from claimcheck import dashboard as D

ROUTES = ("/api/ask", "/api/run-snakemake", "/api/connect-mcp")


class Lab:
    """A project, a stand-in model and a stand-in `claude`, and what each request did to them."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, llm: StubLLM) -> None:
        no_llm_env(monkeypatch)
        monkeypatch.setenv("CLAIMCHECK_FORCE_FALLBACK", "1")
        self.claude_log = stub_claude(tmp_path / "bin", monkeypatch)
        self.root = project(tmp_path / "p")
        self.mcp_json = self.root / ".mcp.json"
        self.mcp_json.write_text("{}\n")
        self.llm = llm
        self.bodies = {
            "/api/ask": {
                "provider": "openai",
                "url": f"{llm.url}/v1",
                "model": "m",
                "api_key": "typed-dummy",
                "prompt": "What next?",
            },
            "/api/run-snakemake": {"target": "all"},
            "/api/connect-mcp": {},
        }

    def effects(self) -> list[str]:
        """The routes whose side effect has happened so far."""
        out = []
        if self.llm.seen:
            out.append("/api/ask")
        if (self.root / "results" / "croissant.json").exists():
            out.append("/api/run-snakemake")
        if self.claude_log.exists() or not self.mcp_json.exists():
            out.append("/api/connect-mcp")
        return out


@pytest.fixture
def lab(tmp_path, monkeypatch):
    with StubLLM() as llm:
        yield Lab(tmp_path, monkeypatch, llm)


def test_the_page_itself_can_do_all_three(lab):
    with serving(lab.root) as c:
        assert lab.effects() == []
        for route in ROUTES:
            r = c.post(route, lab.bodies[route])
            assert r.status == 200 and r.json["ok"] is True, (route, r.text)
    assert lab.effects() == list(ROUTES)


def _attacks(c: Client) -> dict[str, tuple[int, dict[str, str | None]]]:
    """name -> (expected status, what is different from the page's own request)."""
    evil = "http://evil.example"
    return {
        # What another site's page can send. It cannot read the token, and a browser asks this
        # server before it sends the header for another site, and gets no permission.
        "cross-site form or fetch": (403, {"Origin": evil, TOKEN_HEADER: None, "Content-Type": "text/plain"}),
        "cross-site json, no token": (403, {"Origin": evil, TOKEN_HEADER: None}),
        "foreign host": (403, {"Host": "evil.example"}),
        "rebound host, same origin": (403, {"Host": f"evil.example:{c.port}", "Origin": f"{evil}:{c.port}"}),
        "host that starts like loopback": (403, {"Host": "127.0.0.1.evil.example"}),
        "no host": (403, {"Host": None}),
        "no token": (403, {TOKEN_HEADER: None}),
        "wrong token": (403, {TOKEN_HEADER: "A" * 43}),
        "token that is not ascii": (403, {TOKEN_HEADER: "\u00e9" * 43}),
        "empty token": (403, {TOKEN_HEADER: ""}),
        "text/plain, as a plain form or fetch sends": (415, {"Content-Type": "text/plain"}),
        "json hidden in a text/plain parameter": (415, {"Content-Type": "text/plain; x=application/json"}),
        "no content type": (415, {"Content-Type": None}),
        "no length": (400, {"Content-Length": None}),
        "length that is not a number": (400, {"Content-Length": "ten"}),
        "negative length": (400, {"Content-Length": "-1"}),
        "body over the cap": (413, {"Content-Length": str(64 * 1024 * 1024)}),
    }


@pytest.mark.parametrize("route", ROUTES)
def test_every_other_post_is_refused_and_does_nothing(lab, route):
    with serving(lab.root) as c:
        token = c.token()
        wrong: list[str] = []
        for name, (want, diff) in _attacks(c).items():
            # Where the length is what is wrong, only the head of the request is sent.
            body = lab.bodies[route] if "Content-Length" not in diff else None
            if body is None:
                headers = {"Content-Type": "application/json", TOKEN_HEADER: token, **diff}
                r = c.request("POST", route, None, headers)
            else:
                r = c.post(route, body, token=token, headers=diff)
            if r.status != want:
                wrong.append(f"{name}: {r.status}, not {want}")
            if lab.effects():
                wrong.append(f"{name}: it happened anyway ({lab.effects()})")
                break
            if token and token in r.text:
                wrong.append(f"{name}: the refusal contains the token")
        assert not wrong, "\n".join(wrong)
        # The server is still well, and still does the thing for its own page.
        assert c.post(route, lab.bodies[route], token=token).status == 200
    assert lab.effects() == [route]


def test_no_other_site_gets_permission_to_read_or_to_send_the_header(lab):
    """The token keeps other sites out for as long as no reply grants them anything (CORS)."""
    asks = {
        "Origin": "http://evil.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": TOKEN_HEADER,
    }
    with serving(lab.root) as c:
        for method, path in (("OPTIONS", "/api/ask"), ("GET", "/"), ("GET", "/api/status")):
            names = [name.lower() for name in c.request(method, path, headers=asks).headers]
            assert names and not [n for n in names if n.startswith("access-control-")], path


def test_a_body_that_is_not_a_json_object_is_a_400(lab):
    with serving(lab.root) as c:
        headers = {"Content-Type": "application/json; charset=utf-8", TOKEN_HEADER: c.token()}
        for body in (b"{", b"[1]", b'"all"', b"\xff\xfe"):
            for route in ROUTES:
                r = c.request("POST", route, body, headers)
                assert r.status == 400 and r.json["ok"] is False, (route, body, r.text)
    assert lab.effects() == []


def test_a_foreign_host_can_read_nothing_not_even_the_page(lab):
    """Another site can make its name lead to this computer, which is called DNS rebinding. The browser then takes our
    page for a page of that site. The page holds the token, so reading it has to be refused as well."""
    paths = ("/", "/index.html", "/api/status", "/favicon.ico", "/figures/claims/D1.png", "/nope")
    with serving(lab.root) as c:
        for path in paths:
            for host in (
                "evil.example",
                f"evil.example:{c.port}",
                "localhost.evil.example",
                "127.0.0.1@evil.example",
                "10.0.0.5",
                "",
                None,
            ):
                r = c.get(path, {"Host": host})
                assert r.status == 403, (path, host, r.status)
                assert "dash_demo" not in r.text and not token_in(r.text)
        # Every way of writing this machine still works. The port is not compared, because
        # `ssh -L 9000:127.0.0.1:8765` makes the browser send a different one.
        for host in (
            f"127.0.0.1:{c.port}",
            "127.0.0.1",
            "localhost:9000",
            "LocalHost",
            "localhost.",
            "[::1]:8765",
            "127.0.0.2",
        ):
            r = c.get("/", {"Host": host})
            assert r.status == 200 and "dash_demo" in r.text, host


def test_two_host_headers_are_refused(lab):
    """Which one counts is a matter of opinion, so neither does."""
    with serving(lab.root) as c:
        for hosts, want in ((("localhost", "evil.example"), b"403"), (("localhost",), b"200")):
            with socket.create_connection(("127.0.0.1", c.port), timeout=60) as s:
                s.sendall(
                    b"GET /api/status HTTP/1.0\r\n" + b"".join(b"Host: %s\r\n" % h.encode() for h in hosts) + b"\r\n"
                )
                assert s.makefile("rb").readline().split()[1] == want


def test_allow_host_adds_that_name_and_no_other(lab):
    with serving(lab.root, allow_hosts=["Box.Lab.example"]) as c:
        assert c.get("/", {"Host": "box.lab.example:8765"}).status == 200
        assert c.get("/", {"Host": "other.lab.example:8765"}).status == 403
        ok = c.post("/api/ask", lab.bodies["/api/ask"], headers={"Host": "box.lab.example"})
        assert ok.status == 200, ok.text
    for junk in ("http://box", "box/x", "", "*"):
        with pytest.raises(ValueError, match="is not a host name"):
            D.create_server(lab.root, port=0, allow_hosts=[junk]).server_close()


def test_the_name_the_server_is_bound_to_is_one_of_its_names(lab, monkeypatch):
    """`--host box.lab.example` already says which name will be typed. 0.0.0.0 says none."""
    real = socket.socket.bind
    # That name leads nowhere from here, and a test listens on loopback only.
    monkeypatch.setattr(socket.socket, "bind", lambda s, addr: real(s, ("127.0.0.1", *addr[1:])))
    for host, status in (("box.lab.example", 200), ("0.0.0.0", 403)):
        with serving(lab.root, host=host) as c:
            assert c.get("/", {"Host": f"{host}:8765"}).status == status
            assert c.get("/", {"Host": "box.lab.example:8765"}).status == status
            assert c.get("/", {"Host": "other.lab.example:8765"}).status == 403
            assert c.get("/").status == 200


def _unsent(c: Client, token: str, length: int) -> socket.socket:
    """The head of a POST from the page, on an open connection that waits for the body."""
    s = socket.create_connection(("127.0.0.1", c.port), timeout=60)
    s.sendall(
        (
            f"POST /api/ask HTTP/1.0\r\nHost: 127.0.0.1:{c.port}\r\n"
            f"Content-Type: application/json\r\n{TOKEN_HEADER}: {token}\r\n"
            f"Content-Length: {length}\r\n\r\n"
        ).encode()
    )
    return s


def test_a_body_that_does_not_arrive_is_given_up(lab, monkeypatch):
    """Otherwise every such request keeps one thread of the server for good."""
    monkeypatch.setattr(D, "MAX_BODY_SECONDS", 0.3)
    with serving(lab.root) as c, _unsent(c, c.token(), 500) as s:
        s.sendall(b'{"prompt": "and then')
        assert s.makefile("rb").readline().split()[1] == b"408"


def test_a_refusal_comes_after_the_body_so_that_the_browser_can_read_it(lab):
    """Closing a connection with data unread resets it, and the browser then reports that
    instead of the reason, such as a token from before a restart."""
    with serving(lab.root) as c, _unsent(c, "from-an-older-server", 2) as s:
        s.settimeout(0.3)
        with pytest.raises(TimeoutError):
            s.recv(1)
        s.settimeout(60)
        s.sendall(b"{}")
        answer = s.makefile("rb").read()
        assert answer.split()[1] == b"403" and b"Reload the page" in answer


def test_doing_what_the_refusal_says_allows_the_name(lab):
    for name in ("box.lab.example", "[fd00::5]"):
        with serving(lab.root) as c:
            text = c.get("/", {"Host": f"{name}:8765"}).text
        with serving(lab.root, allow_hosts=[text.split("--allow-host ")[1]]) as c:
            assert c.get("/", {"Host": f"{name}:8765"}).status == 200, text
    with serving(lab.root) as c:
        # The name comes from the request, so only something shaped like a name is repeated.
        text = c.get("/", {"Host": "<script>alert(1)</script>"}).text
        assert "<script>" not in text


def test_the_token_is_new_for_each_server_and_never_in_a_file(lab):
    with serving(lab.root) as c:
        first = c.token()
        assert len(first) >= 32 and first == c.token()
        assert c.get("/").headers["Cache-Control"] == "no-store"
    with serving(lab.root) as c:
        assert c.token() and c.token() != first
        assert c.post("/api/ask", lab.bodies["/api/ask"], token=first).status == 403
    assert lab.effects() == []
    built = D.build(lab.root).read_text()
    assert not token_in(built), "a page written to disk must not carry a token"
    assert built.count("if(!CC_TOKEN){") == 2, "on a web site such a page would send a visitor's key to that site"


def test_the_page_cannot_be_framed(lab):
    """A frame would let another site place the page's own buttons under a reader's click."""
    with serving(lab.root) as c:
        for path in ("/", "/api/status", "/nope"):
            headers = c.get(path).headers
            assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
            assert headers["X-Content-Type-Options"] == "nosniff", "nor read as something it is not"


def test_every_page_the_server_sends_carries_the_token(tmp_path, monkeypatch):
    """The built page, the page behind the mid-run banner, and a tutorial that has not been run."""
    no_llm_env(monkeypatch)
    monkeypatch.setenv("CLAIMCHECK_FORCE_FALLBACK", "1")
    stub_claude(tmp_path / "bin", monkeypatch)
    first = project(tmp_path / "tutorials" / "T001_one")
    second = project(tmp_path / "tutorials" / "T002_two")
    (second / "results" / "claims.json").unlink()
    for t in (first, second):
        (t / "Snakefile").write_text("rule all:\n    input: []\n")
    with serving(first) as c:
        token = c.token("/")
        assert token
        slugs = [s for s, *_ in D.discover_tutorials(first)]
        assert len(slugs) == 2
        for slug in slugs:
            assert c.token(f"/?exp={slug}") == token, slug
        unbuilt = c.get(f"/?exp={slugs[1]}").text
        assert "btn-init-build" in unbuilt

        (first / "results" / "claims.json").unlink()
        with snakemake_lock(first):
            mid_run = c.get("/").text
        assert "PIPELINE RUNNING" in mid_run and "id='cc-ask'" in mid_run
        assert token_in(mid_run) == token

        # The token on the page without results starts the run of that tutorial.
        r = c.post(f"/api/run-snakemake?exp={slugs[1]}", {"target": "all"}, token=token_in(unbuilt))
        assert r.status == 200, r.text
    assert (second / "results" / "claims.json").is_file()
    assert not (first / "results" / "claims.json").exists()


def test_a_tutorials_page_asks_about_the_tutorial_it_shows(tmp_path, monkeypatch):
    """Without `?exp=` the model is sent the state of the tutorial the server was started with."""
    no_llm_env(monkeypatch)
    first = project(tmp_path / "tutorials" / "T001_one")
    second = project(tmp_path / "tutorials" / "T002_two")
    (second / "results" / "claims.json").write_text(json.dumps(claims_doc(project="second_demo")))
    for t in (first, second):
        (t / "Snakefile").write_text("rule all:\n    input: []\n")
    with StubLLM() as llm, serving(first) as c:
        for page, want in (("/", "dash_demo"), ("/?exp=T002_two", "second_demo")):
            text = c.get(page).text
            # Nothing here runs the page's script, so the address is put together as this line does.
            assert "fetch(path+(CC_EXP?'?exp='+encodeURIComponent(CC_EXP):'')," in text
            shown = re.search(r',CC_EXP="([^"]*)";', text)
            assert shown is not None
            query = f"?exp={shown.group(1)}" if shown.group(1) else ""
            r = c.post(
                f"/api/ask{query}",
                {"provider": "openai", "url": f"{llm.url}/v1", "api_key": "typed-dummy", "prompt": "next?"},
            )
            assert r.status == 200, r.text
            assert f'"project": "{want}"' in llm.seen[-1]["body"]["messages"][0]["content"]


def test_no_button_posts_without_the_helper(lab, tmp_path):
    """Every POST the pages make goes through the one function that adds the token, so the
    next button cannot be written without it and then fail only in a browser."""
    unbuilt = project(tmp_path / "unbuilt")
    with serving(lab.root) as built, serving(unbuilt) as c:
        (unbuilt / "results" / "claims.json").unlink()
        pages = [built.get("/").text, c.get("/").text]
    assert ["btn-init-build" in page for page in pages] == [False, True]
    for page in pages:
        script = "".join(re.findall(r"<script>(.*?)</script>", page, re.S))
        assert script.count("fetch(") == 1, "a fetch() outside ccPost"
        assert re.search(r"function ccPost\(.*?fetch\(", script, re.S)
        assert f"'{TOKEN_HEADER}'" in script
    assert set(re.findall(r"ccPost\('(/api/[a-z-]+)'", "".join(pages))) == set(ROUTES)


def test_run_snakemake_takes_a_target_and_nothing_else(lab, tmp_path):
    """The tool also takes a `root`, so a body handed on whole would choose whose workflow runs."""
    other = project(tmp_path / "other")
    with serving(lab.root) as c:
        r = c.post("/api/run-snakemake", {"target": "all", "root": str(other)})
        assert r.status == 200, r.text
        assert (lab.root / "results" / "croissant.json").is_file()
        assert not (other / "results" / "croissant.json").exists(), "it ran in the other project"

        for bad in ("--snakefile=/tmp/x", "", 3, None, ["all"]):
            r = c.post("/api/run-snakemake", {"target": bad})
            assert r.status == 400 and "target" in r.json["error"], (bad, r.text)
        # Absent is not the same as null: the button may leave it out.
        assert c.post("/api/run-snakemake", {}).status == 200


def test_a_refusal_is_logged_on_one_line(lab, capfd):
    with serving(lab.root) as c:
        c.get("/", {"Host": "evil.example"})
        c.post("/api/ask", {}, headers={"Host": "evil.example"})
    err = [ln for ln in capfd.readouterr().err.splitlines() if "refused" in ln]
    assert len(err) == 2
    assert "evil.example" in err[0] and "evil.example" in err[1]
