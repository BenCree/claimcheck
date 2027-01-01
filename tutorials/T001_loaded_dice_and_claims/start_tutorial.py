"""Start tutorial 1 and show its dashboard. It needs Python 3.11 or newer, and no Jupyter.

    python start_tutorial.py                  # set up, offer to connect Claude Code, serve the dashboard
    python start_tutorial.py --connect-mcp    # connect Claude Code without asking
    python start_tutorial.py --no-mcp         # do not connect it, and do not ask
    python start_tutorial.py --reset          # first delete your rolls, results and claims
    python start_tutorial.py --port 8765      # another port for the dashboard
    python start_tutorial.py --no-serve       # write results/dashboard.html and stop there

It runs the Snakefile if Snakemake is installed. If not, claimcheck runs its own steps, but not the rules that you add.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TUTORIAL_DIR = Path(__file__).resolve().parent
REPO = TUTORIAL_DIR.parents[1]

STARTER_CONTEXT_TOML = """[project]
name = "t001_dice_investigation"
title = "T001: 10-dice investigation (empty starter)"
context = \"\"\"
Ten six-sided dice (die_01 to die_10) are available via `dice_lab.roll_dice()`
(at most 3 dice rolled per call) and `dice_lab.get_dice_statistics()`. Those are
the only two functions you may run as experiments. Register your datasets,
variables, and [[relationships]] claims here and run `snakemake -c1 all` (or
`claimcheck_run_snakemake`) to populate your dashboard.
\"\"\"
"""


def _atomic_write_text(path: Path, text: str) -> None:
    """Write the text to a temporary file beside `path` and rename it, so nobody ever reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _reset_tutorial(root: Path) -> None:
    """Delete the rolls, the results and Snakemake's records, and put a context.toml without claims back."""
    for dirname in ("data", "results", "figures", ".snakemake"):
        target = root / dirname
        if target.is_dir():
            shutil.rmtree(target)
    # verdicts.jsonl remembers what each claim said. Left there, it would warn about a new claim with an old id.
    for filename in ("verdicts.jsonl", ".mcp.json"):
        (root / filename).unlink(missing_ok=True)
    _atomic_write_text(root / "context.toml", STARTER_CONTEXT_TOML)


def _self_test_mcp(py: str, root: Path, env: dict[str, str]) -> None:
    """Start the MCP server once and greet it, so that a broken one shows up here and not in Claude Code."""
    req = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "start_tutorial", "version": "0.1.0"},
                },
            }
        )
        + "\n"
    )
    r = subprocess.run(
        [py, "-m", "claimcheck.mcp_server", str(root)],
        input=req,
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        detail = (r.stderr or r.stdout).strip()[:400]
        raise RuntimeError(f"MCP self-test failed (rc={r.returncode}): {detail}")
    resp = json.loads(r.stdout.strip().splitlines()[0])
    if "result" not in resp or "serverInfo" not in resp["result"]:
        raise RuntimeError(f"MCP self-test returned unexpected response: {resp}")


def _register_local_claude_mcp(py: str, root: Path, env: dict[str, str]) -> str:
    """Tell Claude Code about claimcheck's MCP server, in this clone. Returns a line that says how it went,
    or raises an error if the server or Claude Code refuses."""
    _self_test_mcp(py, root, env)
    claude_exe = shutil.which("claude")
    if not claude_exe:
        return "claude CLI not found on PATH; run command 1 below once installed."

    subprocess.run(
        [claude_exe, "mcp", "remove", "-s", "local", "claimcheck"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    add = subprocess.run(
        [
            claude_exe,
            "mcp",
            "add",
            "-s",
            "local",
            "claimcheck",
            "--env",
            f"PYTHONPATH={REPO}",
            "--",
            py,
            "-m",
            "claimcheck.mcp_server",
            str(root),
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    (root / ".mcp.json").unlink(missing_ok=True)
    if add.returncode != 0:
        detail = (add.stderr or add.stdout).strip()[:400]
        raise RuntimeError(f"claude mcp add -s local failed: {detail}")
    return f"REGISTERED (-s local for {root.name}) using {py}"


def main(argv: list[str] | None = None) -> int:
    """Run the steps, connect Claude Code if wanted, and serve the dashboard."""
    # This is started with whatever `python` is at hand, so check the version before anything needs a new one.
    if sys.version_info < (3, 11):  # noqa: UP036
        ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        print(
            f"ERROR: claimcheck requires Python >= 3.11 (running {ver} at {sys.executable}).\n\n"
            "Option A — Fast venv + pip / uv, with Python 3.11 to 3.13 (recommended, no Mamba needed):\n"
            "  cd ../.. && python3.13 -m venv .venv && source .venv/bin/activate && "
            "pip install -e '.[figures,graph]' snakemake\n"
            "  cd tutorials/T001_loaded_dice_and_claims && python start_tutorial.py\n\n"
            "Option B — Miniforge (mamba):\n"
            "  mamba shell init -s bash && source ~/.bashrc   # once after installing Miniforge\n"
            "  mamba env create -f ../environment.yml && mamba activate claimcheck-tutorials\n"
            "  python start_tutorial.py",
            file=sys.stderr,
        )
        return 1

    ap = argparse.ArgumentParser(
        description="Start the T001 claimcheck tutorial dashboard (no Jupyter or Mamba required)."
    )
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address for the live dashboard (default: 127.0.0.1). For a dashboard on another "
        "machine keep the default and run `ssh -L 8765:127.0.0.1:8765 host` on your own",
    )
    ap.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="also answer to this host name or address in the browser's address bar (repeatable)",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=8765,
        help="local HTTP port for the live dashboard (default: 8765)",
    )
    ap.add_argument("--no-open", action="store_true", help="do not auto-open the browser")
    ap.add_argument(
        "--no-serve",
        action="store_true",
        help="build results/dashboard.html and exit without serving",
    )
    ap.add_argument(
        "--reset",
        action="store_true",
        help="delete data/, results/, figures/ and verdicts.jsonl and restore starter context.toml before starting",
    )
    mcp_grp = ap.add_mutually_exclusive_group()
    mcp_grp.add_argument(
        "--connect-mcp",
        action="store_true",
        help="register claimcheck MCP server in Claude Code at -s local in this clone",
    )
    mcp_grp.add_argument(
        "--no-mcp",
        action="store_true",
        help="skip Claude Code MCP registration prompt",
    )
    a = ap.parse_args(argv)

    # Claude Code would find the same server a second time in a .mcp.json, so there must be none.
    (TUTORIAL_DIR / ".mcp.json").unlink(missing_ok=True)
    if a.reset:
        _reset_tutorial(TUTORIAL_DIR)
        print(f"[reset] Restored clean starter state in {TUTORIAL_DIR}")

    # The settings for the programs started below. The last two entries keep claimcheck from calling a program or
    # opening the browser after each result.
    py = os.environ.get("CLAIMCHECK_PY") or sys.executable
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "CLAIMCHECK_PY": py,
        "CLAIMCHECK_AFTER_RESULT": "/bin/true",
        "CLAIMCHECK_OPEN_DASHBOARD": "0",
    }

    # Run the steps, with Snakemake if there is one.
    sys.path.insert(0, str(REPO))
    from claimcheck.workflow import run_pipeline

    res = run_pipeline(TUTORIAL_DIR, py_exe=py)
    if not res["ok"]:
        print(res["error_summary"], file=sys.stderr)
        return res["returncode"]
    pipeline_mode = res["mode"]
    if pipeline_mode != "snakemake":
        pipeline_mode += " (no Snakemake found, so rules that you add to the Snakefile do not run)"

    # Connect Claude Code if the option says so, or if somebody is there to say yes.
    should_connect = False
    if a.connect_mcp:
        should_connect = True
    elif not a.no_mcp and sys.stdin.isatty() and shutil.which("claude"):
        try:
            ans = (
                input("Register claimcheck MCP server in Claude Code for this clone (-s local)? [Y/n]: ")
                .strip()
                .lower()
            )
            should_connect = ans in ("", "y", "yes")
        except (EOFError, KeyboardInterrupt):
            print()
            should_connect = False

    if should_connect:
        try:
            mcp_status = _register_local_claude_mcp(py, TUTORIAL_DIR, env)
        except Exception as exc:
            mcp_status = f"Local MCP registration skipped ({exc}); use command 1 below."
    elif a.no_mcp:
        mcp_status = "Skipped (--no-mcp); run command 1 below to register manually."
    else:
        mcp_status = "Not auto-registered; pass --connect-mcp or run command 1 below."

    # Delete it again, in case something has written one in the meantime.
    (TUTORIAL_DIR / ".mcp.json").unlink(missing_ok=True)

    # Say where everything is, and how to connect by hand.
    mcp_cfg = {
        "mcpServers": {
            "claimcheck": {
                "command": py,
                "args": ["-m", "claimcheck.mcp_server", str(TUTORIAL_DIR)],
                "env": {"PYTHONPATH": str(REPO)},
            }
        }
    }
    local_cmd = (
        f"claude mcp add -s local claimcheck --env PYTHONPATH={REPO} -- {py} -m claimcheck.mcp_server {TUTORIAL_DIR}"
    )

    print("=" * 72)
    print("T001 claimcheck 10-dice tutorial ready (no Jupyter required)")
    print("=" * 72)
    print(f"Tutorial dir:   {TUTORIAL_DIR}")
    print(f"Pipeline mode:  {pipeline_mode}")
    print(f"Dashboard HTML: {TUTORIAL_DIR / 'results' / 'dashboard.html'}")
    print(f"MCP status:     {mcp_status}")
    print("\n1) Register Claude Code MCP in this clone (-s local):")
    print(f"   cd {TUTORIAL_DIR} && {local_cmd}")
    print("\n2) Or add to Claude Desktop (claude_desktop_config.json):")
    print(json.dumps(mcp_cfg, indent=2))
    print("\n3) Or run Anthropic API directly for experiment proposals:")
    print(f"   ANTHROPIC_API_KEY=<your-key> PYTHONPATH={REPO} {py} -m claimcheck.propose {TUTORIAL_DIR} --llm")
    print("=" * 72)

    dash_cmd = [py, "-m", "claimcheck.dashboard", str(TUTORIAL_DIR)]
    if not a.no_serve:
        dash_cmd += ["--serve", "--host", a.host, "--port", str(a.port)]
        for name in a.allow_host:
            dash_cmd += ["--allow-host", name]
    if not a.no_open:
        dash_cmd.append("--open")
    return subprocess.run(dash_cmd, cwd=TUTORIAL_DIR, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
