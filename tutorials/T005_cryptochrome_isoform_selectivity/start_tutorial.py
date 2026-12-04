"""Start the T005 mammalian cryptochrome isoform-selectivity tutorial and live dashboard.

    python start_tutorial.py                  # build pipeline, prompt for local MCP, serve dashboard
    python start_tutorial.py --connect-mcp    # register Claude Code MCP at -s local
    python start_tutorial.py --no-mcp         # skip Claude Code MCP registration
    python start_tutorial.py --port 8765      # choose HTTP port
    python start_tutorial.py --no-serve       # build all artifacts + results/dashboard.html only

Pure standard library; runs Snakemake when installed and falls back cleanly to
claimcheck's direct Python modules so any Python >= 3.11 interpreter works immediately.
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
EXPECTED_DATA = (
    "data/pocket_vs_lid_sites.csv",
    "data/gatekeeper_in_vs_out_chains.csv",
    "data/selective_ligand_structures.csv",
    "data/chembl_carbazole_sar.csv",
    "data/headgroup_epimers.csv",
    "data/dual_assay_offset.csv",
)


def _run_python_fallback(py: str, root: Path, env: dict[str, str]) -> int:
    """Build T005 tables and claimcheck outputs without Snakemake using Python 3.11+."""
    if not all((root / rel).is_file() for rel in EXPECTED_DATA):
        prep = subprocess.run(
            [py, str(root / "scripts" / "prepare_cryptochrome_data.py")],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )
        if prep.returncode != 0:
            print(prep.stdout, file=sys.stderr)
            print(prep.stderr, file=sys.stderr)
            return prep.returncode

    sys.path.insert(0, str(REPO))
    try:
        from claimcheck import workflow as _cw  # type: ignore[attr-defined]
    except ImportError:
        _cw = None
    run_fn = getattr(_cw, "run_pipeline", None)
    if callable(run_fn):
        res = run_fn(root, target="all", py_exe=py)
        if isinstance(res, dict) and not res.get("ok", True):
            print(res.get("error_summary") or res.get("stderr") or "pipeline failed", file=sys.stderr)
            return int(res.get("returncode") or 1)
        return 0

    (root / "results").mkdir(parents=True, exist_ok=True)
    required_steps = [
        [py, "-m", "claimcheck.validate", ".", "--check"],
        [py, "-m", "claimcheck.relate", ".", "results/claims.json"],
        [py, "-m", "claimcheck.belief", ".", "results/belief.json"],
        [py, "-m", "claimcheck.croissant", ".", "results/croissant.json"],
    ]
    for cmd in required_steps:
        res = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout, file=sys.stderr)
            print(res.stderr, file=sys.stderr)
            return res.returncode

    optional_steps = [
        [py, "-m", "claimcheck.figures", ".", "figures/claims"],
        [py, "-m", "claimcheck.scrutiny", "."],
        [py, "-m", "claimcheck.propose", "."],
        [py, "-m", "claimcheck.graph", ".", "results/graph.ttl"],
        [py, "-m", "claimcheck.emit", "dcat", ".", "results/dcat.ttl"],
    ]
    for cmd in optional_steps:
        subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    return 0


def _self_test_mcp(py: str, root: Path, env: dict[str, str]) -> None:
    req = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "start_tutorial", "version": "0.1.0"},
        },
    }) + "\n"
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
    """Register `claimcheck` in Claude Code at `-s local` without writing `.mcp.json`."""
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
    if sys.version_info < (3, 11):
        ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        print(
            f"ERROR: claimcheck requires Python >= 3.11 (running {ver} at {sys.executable}).\n\n"
            "Option A — Fast venv + pip / uv (recommended, no Mamba needed):\n"
            "  cd ../.. && python3 -m venv .venv && source .venv/bin/activate && "
            "pip install -e '.[figures,graph]' snakemake\n"
            "  cd tutorials/T005_cryptochrome_isoform_selectivity && python start_tutorial.py\n\n"
            "Option B — Miniforge (mamba):\n"
            "  mamba shell init -s bash && source ~/.bashrc\n"
            "  mamba env create -f ../environment.yml && mamba activate claimcheck-tutorials\n"
            "  python start_tutorial.py",
            file=sys.stderr,
        )
        return 1

    ap = argparse.ArgumentParser(
        description="Start the T005 cryptochrome isoform-selectivity claimcheck dashboard."
    )
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address for the live dashboard (default: 127.0.0.1; use 0.0.0.0 on remote VMs)",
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
    mcp_grp = ap.add_mutually_exclusive_group()
    mcp_grp.add_argument(
        "--connect-mcp",
        action="store_true",
        help="register claimcheck MCP server in Claude Code at -s local for this folder",
    )
    mcp_grp.add_argument(
        "--no-mcp",
        action="store_true",
        help="skip Claude Code MCP registration prompt",
    )
    a = ap.parse_args(argv)

    (TUTORIAL_DIR / ".mcp.json").unlink(missing_ok=True)

    py = os.environ.get("CLAIMCHECK_PY") or sys.executable
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "CLAIMCHECK_PY": py,
        "CLAIMCHECK_AFTER_RESULT": "/bin/true",
        "CLAIMCHECK_OPEN_DASHBOARD": "0",
    }

    sibling_smk = Path(py).parent / "snakemake"
    smk = str(sibling_smk) if sibling_smk.is_file() else (shutil.which("snakemake") or "")
    if smk and Path(smk).is_file():
        pipeline_mode = f"snakemake ({smk})"
        for step in (["-n", "all"], ["-c1", "all"]):
            res = subprocess.run(
                [smk, *step], cwd=TUTORIAL_DIR, env=env, capture_output=True, text=True
            )
            if res.returncode != 0:
                print(res.stdout, file=sys.stderr)
                print(res.stderr, file=sys.stderr)
                return res.returncode
    else:
        pipeline_mode = "direct Python fallback (snakemake not installed)"
        print(f"[info] snakemake not found; initializing via {pipeline_mode}.")
        rc = _run_python_fallback(py, TUTORIAL_DIR, env)
        if rc != 0:
            return rc

    # Refresh proposals and dashboard after belief.json is written so caveats render immediately.
    subprocess.run(
        [py, "-m", "claimcheck.propose", str(TUTORIAL_DIR)],
        cwd=TUTORIAL_DIR,
        env=env,
        capture_output=True,
        text=True,
    )
    dash_build = subprocess.run(
        [py, "-m", "claimcheck.dashboard", str(TUTORIAL_DIR), "results/dashboard.html"],
        cwd=TUTORIAL_DIR,
        env=env,
        capture_output=True,
        text=True,
    )
    if dash_build.returncode != 0:
        print(dash_build.stdout, file=sys.stderr)
        print(dash_build.stderr, file=sys.stderr)
        return dash_build.returncode

    should_connect = False
    if a.connect_mcp:
        should_connect = True
    elif not a.no_mcp and sys.stdin.isatty() and shutil.which("claude"):
        try:
            ans = input(
                "Register claimcheck MCP server for this folder in Claude Code (-s local)? [Y/n]: "
            ).strip().lower()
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

    (TUTORIAL_DIR / ".mcp.json").unlink(missing_ok=True)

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
        f"claude mcp add -s local claimcheck --env PYTHONPATH={REPO} "
        f"-- {py} -m claimcheck.mcp_server {TUTORIAL_DIR}"
    )

    print("=" * 72)
    print("T005 mammalian cryptochrome isoform-selectivity tutorial ready")
    print("=" * 72)
    print(f"Tutorial dir:   {TUTORIAL_DIR}")
    print(f"Pipeline mode:  {pipeline_mode}")
    print(f"Dashboard HTML: {TUTORIAL_DIR / 'results' / 'dashboard.html'}")
    print(f"MCP status:     {mcp_status}")
    print("\n1) Register Claude Code MCP for this folder (-s local):")
    print(f"   cd {TUTORIAL_DIR} && {local_cmd}")
    print("\n2) Or add to Claude Desktop (claude_desktop_config.json):")
    print(json.dumps(mcp_cfg, indent=2))
    print("\n3) Or run Anthropic API directly for experiment proposals:")
    print(
        f"   ANTHROPIC_API_KEY=<your-key> PYTHONPATH={REPO} "
        f"{py} -m claimcheck.propose {TUTORIAL_DIR} --llm"
    )
    print("=" * 72)

    if a.no_serve:
        if not a.no_open:
            return subprocess.run(
                [py, "-m", "claimcheck.dashboard", str(TUTORIAL_DIR), "results/dashboard.html", "--open"],
                cwd=TUTORIAL_DIR,
                env=env,
            ).returncode
        return 0

    dash_cmd = [
        py,
        "-m",
        "claimcheck.dashboard",
        str(TUTORIAL_DIR),
        "--serve",
        "--host",
        a.host,
        "--port",
        str(a.port),
    ]
    if not a.no_open:
        dash_cmd.append("--open")
    return subprocess.run(dash_cmd, cwd=TUTORIAL_DIR, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
