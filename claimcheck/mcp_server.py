"""Pure-stdlib Model Context Protocol (MCP) stdio server for claimcheck.

Allows any MCP-capable LLM or operator (Antigravity, Claude Desktop, Claude Code,
Cursor, VS Code) to inspect verdicts, read open questions, and write proposed
experiments directly next to each question in results/proposals.json and
results/dashboard.html.

    python -m claimcheck.mcp_server <experiment-dir>

MCP client configuration example:

    {
      "mcpServers": {
        "claimcheck": {
          "command": "python",
          "args": ["-m", "claimcheck.mcp_server", "/path/to/experiment"]
        }
      }
    }

Needs only the Python standard library; speaks JSON-RPC 2.0 over newline-delimited
stdin/stdout (MCP protocolVersion 2024-11-05).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from claimcheck import dashboard, grading, propose, validate

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "claimcheck", "version": "0.1.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "claimcheck_list_questions",
        "description": "List open questions (refutations, unverifiable claims, spec errors, missing controls, open belief assumptions) and any recorded answers.",
        "inputSchema": {
            "type": "object",
            "properties": {"root": {"type": "string", "description": "Optional experiment directory override."}},
        },
    },
    {
        "name": "claimcheck_propose_experiment",
        "description": "Write a proposed follow-up experiment and candidate context.toml claim block directly next to a question ID in results/proposals.json and rebuild results/dashboard.html.",
        "inputSchema": {
            "type": "object",
            "required": ["question_id", "proposed_experiment"],
            "properties": {
                "root": {"type": "string", "description": "Optional experiment directory override."},
                "question_id": {"type": "string", "description": "Question ID from claimcheck_list_questions."},
                "proposed_experiment": {"type": "string", "description": "Concise experiment proposal answering the question."},
                "next_claim_toml": {"type": "string", "description": "Optional candidate [[relationships]] TOML block."},
                "expected_cost": {"type": "string", "description": "Optional runtime/compute cost estimate."},
                "answered_by": {"type": "string", "description": "Model or operator name (default: mcp-operator)."},
            },
        },
    },
    {
        "name": "claimcheck_get_verdicts",
        "description": "Read the adjudicated verdicts from results/claims.json.",
        "inputSchema": {
            "type": "object",
            "properties": {"root": {"type": "string", "description": "Optional experiment directory override."}},
        },
    },
    {
        "name": "claimcheck_validate",
        "description": "Validate column and resampling_unit references in context.toml against existing dataset headers.",
        "inputSchema": {
            "type": "object",
            "properties": {"root": {"type": "string", "description": "Optional experiment directory override."}},
        },
    },
    {
        "name": "claimcheck_grade",
        "description": "Check provenance grades and whether results/graph.ttl is present.",
        "inputSchema": {
            "type": "object",
            "properties": {"root": {"type": "string", "description": "Optional experiment directory override."}},
        },
    },
    {
        "name": "claimcheck_build_dashboard",
        "description": "Rebuild the self-contained phosphor-terminal HTML dashboard (one figure per claim + open Q&A).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": {"type": "string", "description": "Optional experiment directory override."},
                "open_browser": {"type": "boolean", "description": "Open in browser when a display is available."},
            },
        },
    },
]


def _resolve_root(default_root: Path, args: dict[str, Any]) -> Path:
    return Path(args["root"]).resolve() if args.get("root") else default_root


def call_tool(default_root: Path, name: str, args: dict[str, Any]) -> dict[str, Any]:
    root = _resolve_root(default_root, args)
    if name == "claimcheck_list_questions":
        return propose.refresh_questions(root)
    if name == "claimcheck_propose_experiment":
        return propose.record_answer(
            root,
            str(args["question_id"]),
            str(args["proposed_experiment"]),
            next_claim_toml=str(args.get("next_claim_toml", "")),
            expected_cost=str(args.get("expected_cost", "")),
            answered_by=str(args.get("answered_by", "mcp-operator")),
            rebuild_dashboard=True,
        )
    if name == "claimcheck_get_verdicts":
        p = root / "results" / "claims.json"
        if not p.is_file():
            raise FileNotFoundError(f"no verdicts file at {p}")
        return json.loads(p.read_text())
    if name == "claimcheck_validate":
        return validate.validate(root)
    if name == "claimcheck_grade":
        return grading.report(root)
    if name == "claimcheck_build_dashboard":
        out = dashboard.build(root)
        opened = dashboard.open_dashboard(out) if args.get("open_browser") else False
        return {"dashboard": str(out), "uri": out.resolve().as_uri(), "opened": opened}
    raise KeyError(f"unknown tool {name!r}")


def handle_message(default_root: Path, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return the response (or None for notifications)."""
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return ok({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        })
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        params = msg.get("params") or {}
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            res = call_tool(default_root, name, args)
        except Exception as exc:
            return ok({"isError": True, "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}]})
        return ok({"isError": False, "content": [{"type": "text", "text": json.dumps(res, indent=2)}]})
    return err(-32601, f"method not found: {method!r}")


def serve(default_root: Path, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp: dict[str, Any] | None = {
                "jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {exc}"},
            }
        else:
            resp = handle_message(default_root, msg)
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m claimcheck.mcp_server",
                                 description="Run the stdlib MCP stdio server for claimcheck.")
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(),
                    help="default experiment directory (default: current working directory)")
    a = ap.parse_args(argv)
    return serve(a.root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
