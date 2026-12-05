"""The Snakemake rules every claimcheck project needs, defined once.

Every experiment in a claimcheck project exists to test a claim, so adjudicating
that claim and publishing the result is not per-project boilerplate: it is the
part that does not vary. It was nonetheless being copied. `claimcheck.scaffold`
writes the four rules into each new project's Snakefile, so 68 projects in one
repository carry 68 near-identical copies, and a fix to any of them reaches
none of the others.

Use it from a project's Snakefile:

    import sys
    sys.path.insert(0, "/home/ben/code/claimcheck")
    from claimcheck.workflow import RULES
    include: RULES

That is three lines against about fifty, and the rules' inputs come from the
project's own `context.toml` rather than being listed by hand, so a dataset
added to the declaration is automatically a dependency of the verdict.

`declared_files` is the function that does it, and it is public because the
inputs of a rule are a claim about what the result depends on. A reader should
be able to check that claim without reading the rules.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

__all__ = [
    "RULES",
    "NON_VERDICT_SECTIONS",
    "PROSE_KEYS",
    "declared_files",
    "interpreter",
    "run_pipeline",
    "verdict_digest",
]

#: Absolute path to the shared rules, for `include:`.
RULES = str(Path(__file__).with_name("claims.smk"))

#: The recorded backlog of claims whose column references do not resolve, which
#: `claimcheck.validate` grandfathers so that `check_claims` can block on anything NEW without
#: stopping 29 existing directories from rebuilding. It ships with the package so a stranger who
#: installs claimcheck gets the same behaviour, and a directory absent from it is held to zero.
#: Regenerate deliberately, never as part of a run:
#:     python -m claimcheck.validate --tree /home/ben/code/projects --tree /home/ben/code/shared \
#:         --write-baseline claimcheck/baselines/column_refs.json
COLUMN_BASELINE = (
    os.environ.get("CLAIMCHECK_BASELINE")
    or str(Path(__file__).resolve().parent.parent / "baselines" / "column_refs.json")
)

#: The only tables of `context.toml` left OUT of the digest, because each is the
#: input of its own rule: `belief` and `jobs` are consumed by rules that take
#: `results/claims.json` as an input and so are recomputed whenever a verdict is.
#:
#: EVERYTHING ELSE IS IN, AND THAT IS DELIBERATE. Naming the four tables `relate`
#: reads today (`project`, `datasets`, `variables`, `relationships`) would be an
#: allowlist, and a table added later would then be silently undigested, which is
#: the defect this digest exists to close. The cost is already visible: a
#: `[units]` table appears in two of the tree's declarations (for example
#: `/home/ben/code/projects/water-network/experiments/`
#: `mace_polar_charge_solvation_funnel/context.toml`),
#: nothing in this package reads it, and it is digested anyway.
NON_VERDICT_SECTIONS = frozenset({"belief", "jobs"})

#: Keys inside the digested tables that NO computation reads: prose for a person.
#:
#: A DENYLIST AND NOT AN ALLOWLIST, which is the whole safety argument. An
#: estimator added to `relate` brings new claim keys with it (`alpha`,
#: `tie_tol`, `baseline`, `group`, `interval`, `event` each arrived this way),
#: and a key nobody listed here is digested, so a claim registered with it
#: retriggers its own adjudication. An allowlist would silently fail to, which
#: is the defect this digest exists to close.
#:
#: `evidence.source` is DELIBERATELY NOT HERE, though it is prose: a control
#: label at the start of it is what `claimcheck.scrutiny` matches to raise
#: `refuted_control` (`claimcheck/scrutiny.py:402`), and that warning travels in
#: `results/claims.json`. `evidence.note` is here, and it is the key this lab
#: edits constantly.
PROSE_KEYS = frozenset({"note", "notes", "comment", "comments", "description", "title"})


def declared_files(root: Path | str) -> list[str]:
    """Every non-`results/` file the project's `context.toml` declares.

    These are exactly the files `claimcheck.relate` will open, so they are the
    inputs of the rule that produces the verdicts. Deriving them rather than
    listing them is what stops a Snakefile and a context.toml disagreeing about
    what a result was computed from, which is the disagreement this package
    exists to make impossible.

    `results/` paths are excluded because they are outputs of these same rules;
    including them would be a cycle.
    """
    root = Path(root)
    ctx = tomllib.loads((root / "context.toml").read_text())
    out: list[str] = []
    for spec in ctx.get("datasets", []):
        for f in spec.get("files", []):
            if not str(f).startswith("results/") and f not in out:
                out.append(f)
    return out


def _without_prose(value):
    """`value` with every prose key dropped, at any depth."""
    if isinstance(value, dict):
        return {k: _without_prose(v) for k, v in value.items() if k not in PROSE_KEYS}
    if isinstance(value, list):
        return [_without_prose(v) for v in value]
    return value


def verdict_digest(root: Path | str) -> str:
    """What a verdict is computed from, as one token, for a rerun trigger.

    EDITING A CLAIMED VALUE MUST RE-ADJUDICATE THE CLAIM. It did not. The shared
    `check_claims` rule takes `context.toml` as `ancient()`, which tells
    Snakemake to ignore its modification time, so changing `claimed`, `method`,
    `resampling_unit`, `x`, `y` or `baseline` left `results/claims.json` in
    place: a verdict computed from the previous declaration, carrying a
    `context_sha256` that no longer matched the file beside it. That breaks the
    one link the field exists to certify, and it defeated the legitimate case
    the rules REQUIRE, where a badly designed claim is kept and a dated
    replacement registered beside it.

    Removing `ancient()` would have fixed it at a price nobody would pay: every
    edit to the declaration would re-adjudicate, and the edit this lab makes
    most often is an `evidence.note`, which changes no number. A rule that
    re-runs a 49-minute adjudication for a sentence of prose is a rule somebody
    turns off. Worse, it would not even work where this lab needs it most:
    campaigns here run with `--rerun-triggers code input params software-env`,
    which drops mtime so a script edit cannot delete a running campaign's
    outputs, and under that set an mtime edge is dead. Measured on
    `/home/ben/code/projects/affinity-scoring/experiments/a71_scorer_cost`,
    2026-11-22: the param fires with mtime dropped and does not fire under
    `--rerun-triggers mtime`, which is the one trigger set that defeats it.

    So the trigger is this digest, declared as a `params` value of
    `check_claims`: `params` is one of Snakemake's default rerun triggers, it is
    compared against the value recorded in the metadata store for the output,
    and `ancient()` stays, so the modification time still does not count.

    It is the sha256 of the declaration with `NON_VERDICT_SECTIONS` and
    `PROSE_KEYS` dropped, as canonical JSON, to 16 hex characters, which is the
    width this package uses for `relate_sha256` and `context_sha256`. Parsing
    rather than digesting the bytes is also what makes a comment, a blank line
    and a reordered key free: `tomllib` never reports them.

    Returned with its name on it, because the value is read by whoever opens
    `.snakemake/metadata/<output>` and a bare hash there says nothing.
    """
    import hashlib
    import json

    ctx = tomllib.loads((Path(root) / "context.toml").read_text())
    body = {k: _without_prose(v) for k, v in ctx.items() if k not in NON_VERDICT_SECTIONS}
    # `default=str`: TOML has dates and `retrieved = 2026-08-15` is a real one.
    # `sort_keys`: a reordered table is not a different declaration.
    canonical = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    return "context-verdict-fields:" + hashlib.sha256(canonical.encode()).hexdigest()[:16]


#: Modules the emitters need and `relate` does not. `graph`, `dcat` and
#: `croissant` are the package's optional extras, so the interpreter running
#: Snakemake is often NOT the one that can run them: a workflow launched from an
#: environment holding only snakemake produces verdicts and then fails on the
#: first emit with `ModuleNotFoundError: rdflib`.
_EMIT_REQUIRES = ("rdflib", "mlcroissant")


def interpreter(candidates: list[str] | None = None) -> str:
    """The interpreter that can run every claimcheck job, not just some of them.

    Order: `CLAIMCHECK_PY` if set, then the running interpreter, then any
    candidate given. The first that imports the emit extras wins; if none does,
    the running interpreter is returned anyway so `relate` still works and the
    emit rules fail with their own clear error rather than being silently
    skipped.

    Chosen at workflow parse time rather than hardcoded in each project, because
    a path written into 68 Snakefiles is 68 places to edit when an environment
    is rebuilt.
    """
    tried = []
    for py in (
        [os.environ.get("CLAIMCHECK_PY"), sys.executable] + list(candidates or []) + _siblings()
    ):
        if not py or py in tried:
            continue
        tried.append(py)
        code = "import " + ", ".join(_EMIT_REQUIRES)
        try:
            r = subprocess.run([py, "-c", code], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0:
            return py
    return sys.executable


def _siblings() -> list[str]:
    """Other interpreters installed beside the running one.

    A conda or venv layout puts environments side by side, so when the
    interpreter running Snakemake cannot import the emit extras, the one that
    can is usually two directories away. Discovering them beats a hardcoded list:
    a path written into a workflow file is one more thing to edit when an
    environment is rebuilt, and it makes the file unusable on anyone else's
    machine.

    Ordered by name for a stable answer, and the running interpreter's own
    environment is skipped because it has already been tried.
    """
    here = Path(sys.executable).resolve()
    out: list[str] = []
    for envs in (here.parent.parent.parent, here.parent.parent.parent.parent):
        if not envs.is_dir():
            continue
        for cand in sorted(envs.glob("*/bin/python")):
            if cand.resolve() != here and str(cand) not in out:
                out.append(str(cand))
    return out


_BOILERPLATE_SUBSTRINGS = (
    "Command 'set -euo pipefail;",
    "Building DAG of jobs",
    "Using shell:",
    "Provided cores:",
    "Rules claiming more threads",
    "Select jobs to execute",
    "Execute 1 jobs",
    "Shutting down, this might take some time",
    "Exiting because a job execution failed",
    "Complete log",
    "Elapsed time:",
    "Removing output files of failed job",
    "command exited with non-zero exit code",
    "At least one job did not complete successfully",
    "CalledProcessError: Command",
)

_PRIORITY_PATTERNS = re.compile(
    r"(?:^\s*ERROR\s+)"
    r"|(?:^BLOCKED:\s+)"
    r"|(?:SPECIFICATION ERROR)"
    r"|(?:\b(?:DatasetError|BeliefError|EmitError|TOMLDecodeError)\b)"
    r"|(?:\b(?:MissingInputException|AmbiguousRuleException|WorkflowError|RuleException)\b)"
    r"|(?:\b(?:SyntaxError|ValueError|FileNotFoundError|KeyError|TypeError|RuntimeError|"
    r"ModuleNotFoundError|ImportError):)"
)


def _snakemake_python_ok(smk_path: Path) -> bool:
    """Return False when a script shebang targets a Python < 3.11 interpreter."""
    try:
        with smk_path.open("rb") as fh:
            first = fh.readline(256)
    except OSError:
        return False
    if not first.startswith(b"#!"):
        return True
    parts = first[2:].decode("utf-8", errors="ignore").strip().split()
    if not parts:
        return True
    interp = parts[1] if Path(parts[0]).name == "env" and len(parts) > 1 else parts[0]
    m = re.search(r"python(\d+)\.(\d+)", Path(interp).name)
    if m:
        return (int(m.group(1)), int(m.group(2))) >= (3, 11)
    return True


def _find_snakemake(py_exe: str | None = None) -> str | None:
    """Locate a runnable `snakemake` binary beside `py_exe`/`sys.executable` or on PATH."""
    if os.environ.get("CLAIMCHECK_FORCE_FALLBACK") == "1":
        return None
    candidates: list[Path] = []
    if py_exe:
        candidates.append(Path(py_exe).parent / "snakemake")
    candidates.append(Path(sys.executable).parent / "snakemake")
    which_smk = shutil.which("snakemake")
    if which_smk:
        candidates.append(Path(which_smk))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK) and _snakemake_python_ok(cand):
            return str(cand)
    return None


def _is_boilerplate_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if any(tok in line for tok in _BOILERPLATE_SUBSTRINGS):
        return True
    if "PYTHONPATH=" in s and "-m claimcheck." in s:
        return True
    if s.startswith("[") and s.endswith("]") and len(s) < 40 and ":" in s:
        return True
    if s in ("shell:", "Traceback (most recent call last):"):
        return True
    return False


def _extract_error_summary(raw_output: str, step: str = "") -> str:
    """Put validate/relate/Python exception lines FIRST and strip Snakemake shell boilerplate."""
    lines = raw_output.splitlines()
    priority: list[str] = []
    context_lines: list[str] = []
    capture_indented = False

    for line in lines:
        if _is_boilerplate_line(line):
            capture_indented = False
            continue
        s = line.strip()
        if s.startswith('File "') and ", line " in s:
            capture_indented = False
            continue
        if _PRIORITY_PATTERNS.search(line):
            if s not in priority:
                priority.append(s)
            capture_indented = any(
                k in line for k in ("DatasetError", "BeliefError", "SPECIFICATION ERROR")
            )
            continue
        if capture_indented and line.startswith("  "):
            if s not in priority:
                priority.append(f"  {s}")
            continue
        capture_indented = False
        if s.startswith("Error in rule ") or s.startswith("error: "):
            if s not in priority:
                priority.append(s)
            continue
        if s not in context_lines:
            context_lines.append(s)

    ordered = priority + [c for c in context_lines if c not in priority][:12]
    if not ordered:
        cleaned = [ln.strip() for ln in lines if ln.strip()][:10]
        ordered = cleaned or ([f"{step} failed with no output"] if step else ["pipeline failed"])
    prefix = f"[{step}] " if step and not ordered[0].startswith(f"[{step}]") else ""
    ordered[0] = prefix + ordered[0]
    return "\n".join(ordered)


def _pipeline_env(py: str, repo_root: str) -> dict[str, str]:
    existing_pp = os.environ.get("PYTHONPATH", "")
    py_path = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    after_cmd = "/bin/true" if Path("/bin/true").exists() else "true"
    return {
        **os.environ,
        "PYTHONPATH": py_path,
        "CLAIMCHECK_PY": py,
        "CLAIMCHECK_OPEN_DASHBOARD": "0",
        "CLAIMCHECK_AFTER_RESULT": os.environ.get("CLAIMCHECK_AFTER_RESULT", after_cmd),
    }


def _run_python_fallback(
    root_path: Path, target: str, py: str, env: dict[str, str]
) -> dict[str, Any]:
    """Execute the `claims.smk` module sequence directly when Snakemake is unavailable."""
    steps_run: list[str] = []
    warnings: list[str] = []
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    def _exec(step_name: str, argv: list[str]) -> subprocess.CompletedProcess[str]:
        steps_run.append(step_name)
        res = subprocess.run(argv, cwd=str(root_path), env=env, capture_output=True, text=True)
        if res.stdout:
            stdout_parts.append(res.stdout)
        if res.stderr:
            stderr_parts.append(res.stderr)
        return res

    def _fail(step_name: str, rc: int, out_text: str) -> dict[str, Any]:
        return {
            "ok": False,
            "mode": "python-fallback",
            "target": target,
            "returncode": rc or 1,
            "failed_step": step_name,
            "steps": steps_run,
            "warnings": warnings,
            "error_summary": _extract_error_summary(out_text, step_name),
            "stdout": "".join(stdout_parts),
            "stderr": "".join(stderr_parts),
            "dashboard": str(root_path / "results" / "dashboard.html"),
            "claims_json": str(root_path / "results" / "claims.json"),
        }

    # 1. Pre-flight schema and column validation (blocking).
    r_val = _exec("validate", [py, "-m", "claimcheck.validate", ".", "--check"])
    if r_val.returncode != 0:
        return _fail("validate", r_val.returncode, r_val.stdout + "\n" + r_val.stderr)

    # 2. Adjudicate claims (remove stale output first, matching Snakemake job semantics).
    claims_out = root_path / "results" / "claims.json"
    claims_out.unlink(missing_ok=True)
    r_rel = _exec("relate", [py, "-m", "claimcheck.relate", ".", "results/claims.json"])
    if not claims_out.is_file() or claims_out.stat().st_size == 0:
        return _fail("relate", r_rel.returncode or 1, r_rel.stdout + "\n" + r_rel.stderr)

    # 3. Side-effect steps from check_claims (warn-only so missing matplotlib never drops verdicts).
    for step_name, mod_args in (
        ("figures", ["claimcheck.figures", ".", "figures/claims"]),
        ("scrutiny", ["claimcheck.scrutiny", "."]),
        ("propose", ["claimcheck.propose", "."]),
    ):
        r_opt = _exec(step_name, [py, "-m", *mod_args])
        if r_opt.returncode != 0:
            opt_msg = _extract_error_summary(r_opt.stdout + "\n" + r_opt.stderr, step_name)
            warnings.append(f"{step_name}: {opt_msg}")

    if target != "results/claims.json":
        ctx_path = root_path / "context.toml"
        has_belief = False
        if ctx_path.is_file():
            try:
                has_belief = bool(tomllib.loads(ctx_path.read_text()).get("belief"))
            except (OSError, tomllib.TOMLDecodeError):
                has_belief = False

        # 4. Belief graph (when [belief] is declared in context.toml).
        if has_belief or target == "results/belief.json":
            r_bel = _exec("belief", [py, "-m", "claimcheck.belief", ".", "results/belief.json"])
            if r_bel.returncode != 0:
                return _fail("belief", r_bel.returncode, r_bel.stdout + "\n" + r_bel.stderr)

        # 5. Croissant metadata (stdlib).
        if target in ("all", "results/croissant.json", "results/graph.ttl"):
            r_cr = _exec(
                "croissant", [py, "-m", "claimcheck.croissant", ".", "results/croissant.json"]
            )
            if r_cr.returncode != 0:
                return _fail("croissant", r_cr.returncode, r_cr.stdout + "\n" + r_cr.stderr)

        # 6. RDF graph and DCAT (warn-only if optional `rdflib` extra is not installed).
        if target in ("all", "results/graph.ttl"):
            r_gr = _exec("graph", [py, "-m", "claimcheck.graph", ".", "results/graph.ttl"])
            if r_gr.returncode != 0:
                comb = r_gr.stdout + "\n" + r_gr.stderr
                if "rdflib" in comb:
                    warnings.append("graph: skipped because optional extra `rdflib` is missing")
                else:
                    return _fail("graph", r_gr.returncode, comb)

        if target in ("all", "results/dcat.ttl"):
            r_dc = _exec("dcat", [py, "-m", "claimcheck.emit", "dcat", ".", "results/dcat.ttl"])
            if r_dc.returncode != 0:
                comb = r_dc.stdout + "\n" + r_dc.stderr
                if "rdflib" in comb or "needs the 'graph' extra" in comb:
                    warnings.append("dcat: skipped because optional extra `rdflib` is missing")
                else:
                    return _fail("dcat", r_dc.returncode, comb)

    # 7. Self-contained HTML dashboard (built last so figures, beliefs, and proposals are inlined).
    r_dash = _exec("dashboard", [py, "-m", "claimcheck.dashboard", ".", "results/dashboard.html"])
    if r_dash.returncode != 0:
        dash_msg = _extract_error_summary(r_dash.stdout + "\n" + r_dash.stderr, "dashboard")
        warnings.append(f"dashboard: {dash_msg}")

    return {
        "ok": True,
        "mode": "python-fallback",
        "target": target,
        "returncode": 0,
        "steps": steps_run,
        "warnings": warnings,
        "error_summary": "",
        "stdout": "".join(stdout_parts),
        "stderr": "".join(stderr_parts),
        "dashboard": str(root_path / "results" / "dashboard.html"),
        "claims_json": str(claims_out),
    }


def run_pipeline(
    root: Path | str,
    target: str = "all",
    py_exe: str | None = None,
    *,
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Run Snakemake (`-n` then `-c1`) if installed, else fall back to pure-Python steps."""
    root_path = Path(root).resolve()
    repo_root = str(Path(__file__).resolve().parents[2])
    py = py_exe or os.environ.get("CLAIMCHECK_PY") or sys.executable
    env = _pipeline_env(py, repo_root)

    smk = None if force_fallback else _find_snakemake(py)
    if smk is not None and (root_path / "Snakefile").is_file():
        dry = subprocess.run(
            [smk, "-n", target], cwd=str(root_path), env=env, capture_output=True, text=True
        )
        if dry.returncode != 0:
            return {
                "ok": False,
                "mode": "snakemake",
                "target": target,
                "returncode": dry.returncode,
                "failed_step": "snakemake -n",
                "steps": ["snakemake -n"],
                "warnings": [],
                "error_summary": _extract_error_summary(
                    dry.stdout + "\n" + dry.stderr, "snakemake -n"
                ),
                "stdout": dry.stdout,
                "stderr": dry.stderr,
                "dashboard": str(root_path / "results" / "dashboard.html"),
                "claims_json": str(root_path / "results" / "claims.json"),
            }
        run = subprocess.run(
            [smk, "-c1", target], cwd=str(root_path), env=env, capture_output=True, text=True
        )
        if run.returncode != 0:
            return {
                "ok": False,
                "mode": "snakemake",
                "target": target,
                "returncode": run.returncode,
                "failed_step": "snakemake -c1",
                "steps": ["snakemake -n", "snakemake -c1"],
                "warnings": [],
                "error_summary": _extract_error_summary(
                    run.stdout + "\n" + run.stderr, "snakemake -c1"
                ),
                "stdout": run.stdout,
                "stderr": run.stderr,
                "dashboard": str(root_path / "results" / "dashboard.html"),
                "claims_json": str(root_path / "results" / "claims.json"),
            }
        return {
            "ok": True,
            "mode": "snakemake",
            "target": target,
            "returncode": 0,
            "steps": ["snakemake -n", "snakemake -c1"],
            "warnings": [],
            "error_summary": "",
            "stdout": run.stdout,
            "stderr": run.stderr,
            "dashboard": str(root_path / "results" / "dashboard.html"),
            "claims_json": str(root_path / "results" / "claims.json"),
        }

    return _run_python_fallback(root_path, target, py, env)
