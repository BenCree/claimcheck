"""Start the T001 10-dice tutorial and live dashboard without Jupyter.

    python start_tutorial.py                  # initialize, print Claude MCP setup, and serve dashboard
    python start_tutorial.py --port 8765      # choose HTTP port
    python start_tutorial.py --no-serve       # initialize and build results/dashboard.html only

Pure standard library; discovers the repository root and Snakemake relative to
this file so it works on any machine with no hardcoded user paths.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TUTORIAL_DIR = Path(__file__).resolve().parent
REPO = TUTORIAL_DIR.parents[1]


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        print(
            f"ERROR: claimcheck requires Python >= 3.11 (this interpreter is Python "
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}: {sys.executable}).\n"
            "Create and activate the tutorial environment first:\n"
            "  mamba env create -f ../environment.yml\n"
            "  mamba activate claimcheck-tutorials\n"
            "  python start_tutorial.py",
            file=sys.stderr,
        )
        return 1

    ap = argparse.ArgumentParser(description="Start the T001 claimcheck tutorial dashboard (no Jupyter required).")
    ap.add_argument("--port", type=int, default=8765, help="local HTTP port for the live dashboard (default: 8765)")
    ap.add_argument("--no-open", action="store_true", help="do not auto-open the browser")
    ap.add_argument("--no-serve", action="store_true", help="build results/dashboard.html and exit without serving")
    a = ap.parse_args(argv)

    py = os.environ.get("CLAIMCHECK_PY") or sys.executable
    sibling_smk = Path(py).parent / "snakemake"
    smk = str(sibling_smk) if sibling_smk.is_file() else (shutil.which("snakemake") or "")
    if not smk or not Path(smk).is_file():
        print(
            "ERROR: snakemake was not found beside this Python interpreter or on PATH.\n"
            "Create and activate the tutorial environment:\n"
            "  mamba env create -f ../environment.yml\n"
            "  mamba activate claimcheck-tutorials",
            file=sys.stderr,
        )
        return 1

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "CLAIMCHECK_PY": py,
        "CLAIMCHECK_AFTER_RESULT": "/bin/true",
        "CLAIMCHECK_OPEN_DASHBOARD": "0",
    }

    for step in (["-n", "all"], ["-c1", "all"]):
        res = subprocess.run([smk, *step], cwd=TUTORIAL_DIR, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout, file=sys.stderr)
            print(res.stderr, file=sys.stderr)
            return res.returncode

    # Auto-connect Claude Code MCP (self-tests Python 3.12 interpreter, cleans stale entries, writes .mcp.json).
    sys.path.insert(0, str(REPO))
    try:
        from claimcheck import mcp_server as _mcp
        mcp_info = _mcp.connect_claude_mcp(TUTORIAL_DIR, py_exe=py)
        mcp_status = f"AUTO-CONNECTED: {mcp_info['claude']}"
    except Exception as exc:  # noqa: BLE001
        mcp_status = f"Auto-connect skipped ({exc}); use the command below."

    mcp_cfg = {
        "mcpServers": {
            "claimcheck": {
                "command": py,
                "args": ["-m", "claimcheck.mcp_server", str(TUTORIAL_DIR)],
                "env": {"PYTHONPATH": str(REPO)},
            }
        }
    }

    print("=" * 72)
    print("T001 claimcheck 10-dice tutorial ready (no Jupyter required)")
    print("=" * 72)
    print(f"Tutorial dir:   {TUTORIAL_DIR}")
    print(f"Dashboard HTML: {TUTORIAL_DIR / 'results' / 'dashboard.html'}")
    print(f"MCP status:     {mcp_status}")
    print("\n1) Re-register Claude Code MCP manually if needed:")
    print(f"   claude mcp add -s user claimcheck --env PYTHONPATH={REPO} -- {py} -m claimcheck.mcp_server {TUTORIAL_DIR}")
    print("\n2) Or add to Claude Desktop (claude_desktop_config.json):")
    print(json.dumps(mcp_cfg, indent=2))
    print("\n3) Or run Anthropic API directly for experiment proposals:")
    print(f"   ANTHROPIC_API_KEY=<your-key> PYTHONPATH={REPO} {py} -m claimcheck.propose {TUTORIAL_DIR} --llm")
    print("=" * 72)

    dash_cmd = [py, "-m", "claimcheck.dashboard", str(TUTORIAL_DIR)]
    if not a.no_serve:
        dash_cmd += ["--serve", "--port", str(a.port)]
    if not a.no_open:
        dash_cmd.append("--open")
    return subprocess.run(dash_cmd, cwd=TUTORIAL_DIR, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
