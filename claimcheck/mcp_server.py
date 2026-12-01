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
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, TextIO

if sys.version_info < (3, 11):
    sys.stderr.write(
        f"ERROR: claimcheck.mcp_server requires Python >= 3.11 "
        f"(got {sys.version_info.major}.{sys.version_info.minor} at {sys.executable}). "
        "Re-register the MCP server with the full path to your Python 3.12 interpreter "
        "(e.g. `claude mcp remove claimcheck && claude mcp add claimcheck --env PYTHONPATH=... -- $(which python) -m claimcheck.mcp_server ...`).\n"
    )
    raise SystemExit(2)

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
    {
        "name": "claimcheck_roll_dice",
        "description": "Allowed experiment procedure 1: call dice_lab.roll_dice() on 1 to 3 dice at once (enforces the 3-dice instrument limit) and write a CSV under data/.",
        "inputSchema": {
            "type": "object",
            "required": ["die_ids", "out_csv"],
            "properties": {
                "root": {"type": "string", "description": "Optional experiment directory override."},
                "die_ids": {"type": "array", "items": {"type": "string"}, "description": "1 to 3 distinct die IDs (e.g. ['die_01', 'die_02', 'die_03'])."},
                "n_sessions": {"type": "integer", "default": 60, "description": "Number of independent sessions."},
                "rolls_per_session": {"type": "integer", "default": 10, "description": "Rolls per die per session."},
                "surface": {"type": "string", "default": "felt", "description": "Rolling surface ('felt' or 'glass')."},
                "seed": {"type": "integer", "default": 20261202, "description": "Random seed."},
                "out_csv": {"type": "string", "description": "Relative output CSV path under the experiment directory (e.g. 'data/batch1.csv')."},
            },
        },
    },
    {
        "name": "claimcheck_get_dice_statistics",
        "description": "Allowed experiment procedure 2: call dice_lab.get_dice_statistics() on a roll CSV for descriptive counts and means (not verdicts).",
        "inputSchema": {
            "type": "object",
            "required": ["csv_path"],
            "properties": {
                "root": {"type": "string", "description": "Optional experiment directory override."},
                "csv_path": {"type": "string", "description": "Relative path to a roll CSV (e.g. 'data/batch1.csv')."},
            },
        },
    },
    {
        "name": "claimcheck_register_claim",
        "description": "Append a dataset/variable/relationship TOML block to context.toml so Snakemake and claimcheck can adjudicate it.",
        "inputSchema": {
            "type": "object",
            "required": ["toml_block"],
            "properties": {
                "root": {"type": "string", "description": "Optional experiment directory override."},
                "toml_block": {"type": "string", "description": "Valid TOML block declaring [[datasets]], [[variables]], and/or [[relationships]]."},
            },
        },
    },
    {
        "name": "claimcheck_run_snakemake",
        "description": "Run `snakemake -n` followed by `snakemake -c1` in the experiment directory to adjudicate claims, render figures, update graph.ttl, and rebuild results/dashboard.html.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": {"type": "string", "description": "Optional experiment directory override."},
                "target": {"type": "string", "default": "all", "description": "Snakemake target (default: all)."},
            },
        },
    },
]


def _load_dice_lab(root: Path):
    lab_path = root / "dice_lab.py"
    if not lab_path.is_file():
        raise FileNotFoundError(f"no dice_lab.py in {root}")
    spec = importlib.util.spec_from_file_location("claimcheck_dice_lab", lab_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {lab_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    if name == "claimcheck_roll_dice":
        mod = _load_dice_lab(root)
        out_rel = str(args["out_csv"])
        out_path = (root / out_rel).resolve()
        if not str(out_path).startswith(str(root)):
            raise ValueError("out_csv must stay inside the experiment directory")
        rows = mod.roll_dice(
            args["die_ids"],
            n_sessions=int(args.get("n_sessions", 60)),
            rolls_per_session=int(args.get("rolls_per_session", 10)),
            surface=str(args.get("surface", "felt")),
            seed=int(args.get("seed", 20261202)),
            out_csv=out_path,
        )
        return {"out_csv": out_rel, "n_rows": len(rows), "die_ids": list(args["die_ids"]),
                "surface": str(args.get("surface", "felt"))}
    if name == "claimcheck_get_dice_statistics":
        mod = _load_dice_lab(root)
        csv_path = (root / str(args["csv_path"])).resolve()
        if not str(csv_path).startswith(str(root)):
            raise ValueError("csv_path must stay inside the experiment directory")
        return {"csv_path": str(args["csv_path"]), "statistics": mod.get_dice_statistics(csv_path)}
    if name == "claimcheck_register_claim":
        import tomllib
        ctx = root / "context.toml"
        old = ctx.read_text() if ctx.is_file() else ""
        # Remove empty top-level placeholders (`datasets = []` etc.) if appending [[...]] tables.
        block = str(args["toml_block"]).strip()
        cleaned = old
        for key in ("datasets", "variables", "relationships"):
            if f"[[{key}]]" in block:
                cleaned = "\n".join(ln for ln in cleaned.splitlines() if ln.strip() != f"{key} = []")
        candidate = cleaned.rstrip() + "\n\n" + block + "\n"
        tomllib.loads(candidate)  # validate TOML syntax before writing
        ctx.write_text(candidate, encoding="utf-8")
        return {"context_toml": str(ctx), "status": "registered"}
    if name == "claimcheck_run_snakemake":
        target = str(args.get("target", "all"))
        smk = shutil.which("snakemake") or str(Path(sys.executable).parent / "snakemake")
        if not Path(smk).is_file():
            raise FileNotFoundError("snakemake executable not found on PATH")
        env = {**os.environ, "CLAIMCHECK_PY": os.environ.get("CLAIMCHECK_PY", sys.executable),
               "CLAIMCHECK_AFTER_RESULT": os.environ.get("CLAIMCHECK_AFTER_RESULT", "/bin/true"),
               "CLAIMCHECK_OPEN_DASHBOARD": "0"}
        dry = subprocess.run([smk, "-n", target], cwd=root, env=env, capture_output=True, text=True)
        if dry.returncode != 0:
            raise RuntimeError(f"snakemake -n failed:\n{(dry.stdout + dry.stderr)[-1500:]}")
        run = subprocess.run([smk, "-c1", target], cwd=root, env=env, capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"snakemake -c1 failed:\n{(run.stdout + run.stderr)[-1500:]}")
        return {"target": target, "returncode": 0, "dashboard": str(root / "results" / "dashboard.html"),
                "tail": (run.stdout + run.stderr)[-1500:]}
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
        params = msg.get("params") or {}
        proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
        return ok({
            "protocolVersion": proto,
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


def _self_test_mcp(py_exe: str, repo_root: Path, exp_root: Path) -> None:
    """Verify the MCP server starts with `py_exe` and answers an `initialize` handshake."""
    init_req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "selftest", "version": "0"}}}) + "\n"
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    r = subprocess.run(
        [py_exe, "-m", "claimcheck.mcp_server", str(exp_root)],
        input=init_req, capture_output=True, text=True, env=env, timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"MCP self-test failed (rc={r.returncode}): {(r.stderr or r.stdout).strip()[:400]}")
    resp = json.loads(r.stdout.strip().splitlines()[0])
    if "result" not in resp or "serverInfo" not in resp["result"]:
        raise RuntimeError(f"MCP self-test returned unexpected response: {resp}")


def connect_claude_mcp(exp_root: Path | str, *, py_exe: str | None = None, name: str = "claimcheck") -> dict[str, Any]:
    """One-step MCP setup: self-test, write .mcp.json, clean stale Claude entries, and register user-scope MCP."""
    root = Path(exp_root).resolve()
    repo_root = Path(__file__).resolve().parents[1]
    py = py_exe or sys.executable
    _self_test_mcp(py, repo_root, root)

    mcp_doc = {
        "mcpServers": {
            name: {
                "command": py,
                "args": ["-m", "claimcheck.mcp_server", str(root)],
                "env": {"PYTHONPATH": str(repo_root)},
            }
        }
    }
    mcp_json_path = root / ".mcp.json"
    mcp_json_path.write_text(json.dumps(mcp_doc, indent=2) + "\n", encoding="utf-8")

    claude_exe = shutil.which("claude")
    claude_status = "claude CLI not found on PATH (wrote .mcp.json only)"
    if claude_exe:
        # Clean any stale project-scoped entries in $HOME and exp_root, plus user scope.
        for scope, cwd in (("local", Path.home()), ("local", root), ("user", root)):
            subprocess.run([claude_exe, "mcp", "remove", "-s", scope, name],
                           cwd=str(cwd), capture_output=True, text=True)
        add = subprocess.run(
            [claude_exe, "mcp", "add", "-s", "user", name,
             "--env", f"PYTHONPATH={repo_root}", "--", py, "-m", "claimcheck.mcp_server", str(root)],
            cwd=str(root), capture_output=True, text=True, timeout=20,
        )
        if add.returncode != 0:
            raise RuntimeError(f"claude mcp add failed: {(add.stderr or add.stdout).strip()[:400]}")
        claude_status = f"registered `{name}` in Claude Code (user scope) using {py}"

    return {
        "ok": True,
        "name": name,
        "python": py,
        "root": str(root),
        "mcp_json": str(mcp_json_path),
        "claude": claude_status,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m claimcheck.mcp_server",
                                 description="Run or auto-connect the stdlib MCP stdio server for claimcheck.")
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(),
                    help="default experiment directory (default: current working directory)")
    ap.add_argument("--connect", action="store_true",
                    help="self-test, write .mcp.json, and auto-register with Claude Code (user scope)")
    a = ap.parse_args(argv)
    if a.connect:
        info = connect_claude_mcp(a.root)
        print(json.dumps(info, indent=2))
        return 0
    return serve(a.root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
