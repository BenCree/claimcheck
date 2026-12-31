"""A running dashboard, a stand-in language model and a stand-in `claude`, for the tests of the dashboard.

Requests go through `http.client`, because `urllib` adds a Host or a Content-Length that is missing, and the tests also
have to send requests without them.
"""

from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from claimcheck import dashboard as D

TOKEN_HEADER = "X-Claimcheck-Token"

CONTEXT = (
    '[project]\nname = "dash_demo"\n\n'
    '[[datasets]]\nid = "rolls"\norigin = "computed"\nlevel = "toy"\n'
    'files = ["data/rolls.csv"]\n\n'
    '[[variables]]\ndataset = "rolls"\nname = "face"\nunit = "number"\n\n'
    '[[relationships]]\nid = "D1"\nx = "rolls.face"\ny = "rolls.face"\n'
    'kind = "value"\nmethod = "mean"\nclaimed = 3.5\nresampling_unit = "session"\n'
)


def claims_doc(**over: Any) -> dict[str, Any]:
    """A `claims.json` with one refuted claim. `over` adds or replaces keys at the top."""
    row = {
        "id": "D1",
        "x": "rolls.face",
        "y": "rolls.face",
        "kind": "value",
        "method": "mean",
        "claimed": 3.5,
        "estimate": 5.5,
        "ci_lo": 5.2,
        "ci_hi": 5.8,
        "resampling_unit": "session",
        "n_units": 6,
        "verdict": "refuted",
        "why": "claimed 3.5 lies OUTSIDE [5.2, 5.8]",
        "evidence": {"source": "toy"},
    }
    return {"project": "dash_demo", "n_spec_errors": 0, "verdicts": {"refuted": 1}, "relationships": [row], **over}


def project(root: Path, *, claims: dict[str, Any] | None = None) -> Path:
    """A project that the real pipeline can run, already holding one verdict.

    `results/croissant.json` is absent, so its presence later says the pipeline ran.
    """
    (root / "data").mkdir(parents=True)
    (root / "data" / "rolls.csv").write_text("session,face\nS1,6\nS2,5\nS3,6\nS4,5\nS5,6\nS6,5\n")
    (root / "context.toml").write_text(CONTEXT)
    (root / "results").mkdir()
    (root / "results" / "claims.json").write_text(json.dumps(claims or claims_doc()))
    return root


class Reply:
    def __init__(self, status: int, headers: http.client.HTTPMessage, body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")

    @property
    def json(self) -> dict[str, Any]:
        return json.loads(self.body)


class Client:
    """Requests to one server. `headers` are sent exactly as given, and a value of None takes away a header that would
    otherwise be added."""

    def __init__(self, port: int) -> None:
        self.port = port

    def request(
        self, method: str, path: str, body: bytes | None = None, headers: dict[str, str | None] | None = None
    ) -> Reply:
        out: dict[str, str | None] = {"Host": f"127.0.0.1:{self.port}"}
        if body is not None:
            out["Content-Length"] = str(len(body))
        out.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for k, v in out.items():
                if v is not None:
                    conn.putheader(k, v.encode("utf-8"))
            conn.endheaders(body)
            resp = conn.getresponse()
            return Reply(resp.status, resp.headers, resp.read())
        finally:
            conn.close()

    def get(self, path: str = "/", headers: dict[str, str | None] | None = None) -> Reply:
        return self.request("GET", path, headers=headers)

    def token(self, path: str = "/") -> str:
        """The token as the page's own script would read it, or "" if the page has none."""
        return token_in(self.get(path).text)

    def post(
        self, path: str, doc: Any, *, token: str | None = None, headers: dict[str, str | None] | None = None
    ) -> Reply:
        """What the page sends: JSON, and the token it was served with."""
        return self.request(
            "POST",
            path,
            json.dumps(doc).encode("utf-8"),
            {
                "Content-Type": "application/json",
                TOKEN_HEADER: self.token() if token is None else token,
                **(headers or {}),
            },
        )


def token_in(page: str) -> str:
    m = re.search(r'const CC_TOKEN="([^"]*)"', page)
    return m.group(1) if m else ""


@contextlib.contextmanager
def running(server: http.server.ThreadingHTTPServer) -> Iterator[Client]:
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield Client(int(server.server_address[1]))
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def serving(root: Path, **kw: Any) -> contextlib.AbstractContextManager[Client]:
    return running(D.create_server(root, port=0, **kw))


@contextlib.contextmanager
def command_line(argv: list[str], *, cwd: Path) -> Iterator[Client]:
    """`python -m claimcheck.dashboard <argv> --serve` as its own process, on a free port."""
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "claimcheck.dashboard", *argv, "--serve", "--port", "0"],
        cwd=str(cwd),
        env={**os.environ, "PYTHONPATH": str(repo)},
        text=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    killer = threading.Timer(60, proc.kill)
    killer.start()
    try:
        said = ""
        for line in proc.stdout:
            said += line
            m = re.search(r"live dashboard -> http://127\.0\.0\.1:(\d+)/", line)
            if m:
                yield Client(int(m.group(1)))
                return
        raise AssertionError(f"the server did not start:\n{said}")
    finally:
        killer.cancel()
        proc.kill()
        proc.wait(60)
        proc.stdout.close()


@contextlib.contextmanager
def snakemake_lock(root: Path) -> Iterator[Path]:
    """The lock files that a Snakemake run keeps in a project while it replaces the results. A real run is tested in
    test_dashboard_serve.py."""
    locks = root / ".snakemake" / "locks"
    locks.mkdir(parents=True)
    for kind in ("input", "output"):
        (locks / f"0.{kind}.lock").write_text("results/claims.json\n")
    try:
        yield locks
    finally:
        shutil.rmtree(locks)


class StubLLM:
    """A stand-in that gives every request the same answer and remembers what it was sent.

    `reply` may be a function of the request, which returns a status and a document.
    """

    def __init__(self, reply: Any = None, status: int = 200, headers: dict[str, str] | None = None) -> None:
        # The words stand where OpenAI, Anthropic and Gemini each put them, so one stand-in serves for all three.
        self.reply = (
            reply
            if reply is not None
            else {
                "choices": [{"message": {"content": "stub reply"}}],
                "content": [{"type": "text", "text": "stub reply"}],
                "candidates": [{"content": {"parts": [{"text": "stub reply"}]}}],
            }
        )
        self.status = status
        self.extra = headers or {}
        self.seen: list[dict[str, Any]] = []
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def _answer(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                stub.seen.append(
                    {
                        "method": self.command,
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": json.loads(raw) if raw else None,
                    }
                )
                status, doc = stub.status, stub.reply
                if callable(doc):
                    status, doc = doc(stub.seen[-1])
                out = json.dumps(doc).encode("utf-8")
                self.send_response(status)
                for k, v in stub.extra.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_POST = do_GET = _answer

            def log_message(self, format: str, *args: object) -> None:
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._t = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> StubLLM:
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._t.join(timeout=5)


def stub_claude(bindir: Path, monkeypatch: Any) -> Path:
    """Put a `claude` first on PATH that only writes down how it was called.

    Without this a test that reaches the real one would start a paid session.
    Returns the log file, which does not exist until it is called.
    """
    bindir.mkdir(parents=True, exist_ok=True)
    log = bindir / "claude.log"
    exe = bindir / "claude"
    exe.write_text(f"#!/bin/sh\ncat > /dev/null\necho \"$@\" >> '{log}'\necho 'stub claude reply'\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir), prepend=":")
    return log


LLM_ENV = (
    "CLAIMCHECK_LLM_URL",
    "CLAIMCHECK_LLM_PROVIDER",
    "CLAIMCHECK_LLM_MODEL",
    "CLAIMCHECK_LLM_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
)


def no_llm_env(monkeypatch: Any) -> None:
    """Take away the settings for a language model, and every way to reach one. If a test of where a request goes
    fails, the request has really gone there. The proxy set here does not exist, so everything but this computer is
    refused, also in programs that a test starts."""
    for name in LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
