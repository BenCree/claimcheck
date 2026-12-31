"""How a project runs, from the data to the page with the verdicts.

The steps are the same in every project, so they are written once, as Snakemake rules in `claims.smk` beside this
file. A project includes them in its own `Snakefile`:

    from claimcheck.workflow import RULES
    include: RULES

If claimcheck is not installed, put the folder that holds it on `sys.path` before these two lines.

This is what happens, in order:

1. `validate` looks for mistakes in `context.toml`. If it finds one, the run stops here.
2. `relate` computes every claim again and writes the verdicts to `results/claims.json`.
3. `figures` draws the claims, `scrutiny` warns about verdicts to be careful with, and `propose` lists the
   questions that are still open.
4. `belief` says what else is in doubt if a claim is refuted. `croissant`, `graph` and `dcat` write the data and the
   claims in formats for publishing.
5. `dashboard` puts everything on one page, `results/dashboard.html`.

`run_pipeline` does all this from Python. The MCP server calls it, and so does the button on the dashboard. It lets
Snakemake do the work if Snakemake is there, and otherwise starts the same commands itself, one after the other.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from claimcheck._io import read_context
from claimcheck.exceptions import ProjectError

__all__ = [
    "NON_VERDICT_SECTIONS",
    "PROSE_KEYS",
    "RULES",
    "can_import",
    "checkout",
    "declaration_digest",
    "declared_files",
    "interpreter",
    "quoted",
    "run_pipeline",
    "verdict_digest",
]

#: The path of the shared rules, for `include:` in a Snakefile.
RULES = str(Path(__file__).with_name("claims.smk"))

#: `validate` stops a project that has a mistake in its `context.toml`. With this file you can allow each project the
#: number of mistakes that it has today, so that only new ones stop it. That is for somebody with many old projects who
#: cannot repair them all at once. claimcheck comes without such a file, and then no mistake is allowed. Make one by
#: hand, not as part of a run, because it allows whatever it finds:
#:     python -m claimcheck.validate --tree <projects> --write-baseline <file>
#: Then put its path into the environment variable CLAIMCHECK_BASELINE. Without the variable the file is looked for at
#: `claimcheck/baselines/column_refs.json`, which serves everybody who shares one checkout.
COLUMN_BASELINE = os.environ.get("CLAIMCHECK_BASELINE") or str(
    Path(__file__).resolve().parent.parent / "baselines" / "column_refs.json"
)

#: The tables of `context.toml` that no verdict is computed from. All the others count, even one that nothing reads
#: yet. A list of the tables that matter would be the other way to do it, but it would miss the next table that
#: somebody adds, and a change in there would leave the old verdicts standing.
NON_VERDICT_SECTIONS = frozenset({"belief", "jobs"})

#: Keys that hold text for people. No verdict is computed from them, so a new note is no reason to judge the claims
#: again. Here too, a key that is not in the list counts: a new method can bring keys of its own, and a change to one
#: of those has to give a new verdict.
#:
#: The `source` of the evidence is text as well, and it is left out of this list on purpose. If it begins with words
#: like "negative control", `claimcheck.scrutiny` treats the claim as a control, and that can change a warning in
#: `results/claims.json`.
PROSE_KEYS = frozenset({"note", "notes", "comment", "comments", "description", "title"})


def declared_files(root: Path | str) -> list[str]:
    """The data files that the project in `root` declares, as `context.toml` writes them.

    The verdicts are computed from these files, so the rules take them as inputs. They are read from `context.toml`
    and not listed in the `Snakefile`, because two lists would sooner or later disagree about what a result was
    computed from.

    Files under `results/` are left out. The rules write into that folder, and a rule cannot wait for its own output.
    """
    root = Path(root)
    ctx = read_context(root)
    out: list[str] = []
    for spec in ctx.get("datasets", []):
        for f in spec.get("files", []):
            if not str(f).startswith("results/") and f not in out:
                out.append(f)
    return out


def _without_prose(value: Any) -> Any:
    """`value` with every prose key dropped, at any depth."""
    if isinstance(value, dict):
        return {k: _without_prose(v) for k, v in value.items() if k not in PROSE_KEYS}
    if isinstance(value, list):
        return [_without_prose(v) for v in value]
    return value


def verdict_digest(root: Path | str) -> str:
    """A short code that changes when `context.toml` changes in a way that matters for a verdict.

    The rule `check_claims` gives this code to Snakemake as a parameter. Snakemake remembers the parameters of every
    file it made, and makes the file again when one of them is different. So a new claimed value or another method
    leads to new verdicts. A new note does not, and neither does a comment, an empty line or another order of the
    keys.

    The time at which `context.toml` was last saved would be a worse signal. It changes with every edit, and computing
    all claims again can take a while. It also has no effect in a run that tells Snakemake to ignore times, as
    `--rerun-triggers code input params software-env` does. The other way round, `--rerun-triggers mtime` looks at
    nothing but times. Do not use it here, because it does not notice this code, and an edited claim keeps its old
    verdict.

    The code is the start of a sha256 over everything in the file except `NON_VERDICT_SECTIONS` and `PROSE_KEYS`. It
    has a name in front, so that it means something to people who look into `.snakemake/metadata`.
    """
    ctx = read_context(root)
    return _digest(
        "context-verdict-fields", {k: _without_prose(v) for k, v in ctx.items() if k not in NON_VERDICT_SECTIONS}
    )


def declaration_digest(root: Path | str) -> str:
    """A short code that changes when any value in `context.toml` changes, also a title, a note or a belief.

    It is for the rules that describe the project, because such text is part of what they write. As with
    `verdict_digest`, a comment, an empty line or another order of the keys makes no difference.
    """
    return _digest("context-all-fields", read_context(root))


def _digest(name: str, body: dict) -> str:
    """The parsed `body` as a short code with `name` in front. The order of its keys makes no difference."""
    # TOML has dates and JSON has none, so `default=str` writes them as text.
    canonical = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    return f"{name}:" + hashlib.sha256(canonical.encode()).hexdigest()[:16]


def checkout() -> str | None:
    """The folder that another Python needs as its PYTHONPATH to find this claimcheck, or None if it is installed.

    A checkout holds only our own files, so every Python can use it. An installed claimcheck lies in `site-packages`,
    beside everything else that was installed for this one Python. Another Python must not get that folder, because
    packages such as numpy only load in the version of Python that they were made for.
    """
    folder = Path(__file__).parents[2]
    return None if folder.name in ("site-packages", "dist-packages") else str(folder)


def interpreter(candidates: list[str] | None = None) -> str:
    """The Python that the rules start their commands with.

    If the environment variable `CLAIMCHECK_PY` names one, that is the answer. Otherwise it is the first one that has
    `rdflib`, the only package from outside that the rules need, for `graph` and `dcat`: the running one, then the
    `candidates`, and then others that are installed nearby. If none has it, you get the running one. The claims can
    still be judged with that, and a format that needs more says so itself. A Python that is too old for claimcheck
    does not count. It has no `tomllib`, which came with Python 3.11.

    The ones nearby only count for a checkout. They cannot use a claimcheck that is installed for the running one.

    Looking for it at the start of each run means that no project has to write down a path, which would only be right
    on one computer.

    Parameters
    ----------
    candidates
        Paths of other Pythons to try. If claimcheck is installed, they need it too.
    """
    if chosen := os.environ.get("CLAIMCHECK_PY"):
        return chosen
    nearby, needed = (_siblings(), "tomllib") if checkout() else ([], "claimcheck")
    for py in [sys.executable, *(candidates or []), *nearby]:
        if can_import(py, needed, "rdflib"):
            return py
    return sys.executable


def can_import(py: str, *modules: str) -> bool:
    """Whether the Python at the path `py` starts and can import all of `modules`."""
    try:
        return (
            subprocess.run([py, "-c", "import " + ", ".join(modules)], capture_output=True, timeout=60).returncode == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def quoted(path: str) -> str:
    """A path for a command, in quotes only if the shell could split or change it.

    `shlex.quote` puts them around every ü too. The command would mean the same, but Snakemake runs a finished rule
    again when the text of its command changes.

    Examples
    --------
    >>> print(quoted("/data/müller/claimcheck"), quoted("/my env/bin/python"))
    /data/müller/claimcheck '/my env/bin/python'
    """
    return path if re.fullmatch(r"[\w@%+=:,./~^\x80-\U0010ffff-]+", path) else shlex.quote(path)


def _siblings() -> list[str]:
    """The Pythons that are installed near the running one, sorted by name so that the answer is always the same.

    conda, for example, keeps all its environments in one folder, so one with more packages can be next door.
    """
    # `here` is something like .../envs/NAME/bin/python, so the other environments are three folders up. The folder
    # above that one is tried too.
    here = Path(sys.executable).resolve()
    out: list[str] = []
    for envs in (here.parent.parent.parent, here.parent.parent.parent.parent):
        if not envs.is_dir():
            continue
        for cand in sorted(envs.glob("*/bin/python")):
            if cand.resolve() != here and str(cand) not in out:
                out.append(str(cand))
    return out


#: A line of output with one of these in it says nothing about what went wrong.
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
    "Assuming unrestricted shared filesystem usage",
)

#: Two tables that Snakemake 9 prints: one about itself and this computer, and one with the jobs to do.
_SNAKEMAKE_TABLES = re.compile(r"^(?:SNAKEMAKE\n=+|Job stats:)\n(?:.*\S.*\n)*", re.M)

#: What it prints about every job, also if the job works.
_JOB_DETAILS = re.compile(r"^    (?:jobid: \d+|reason: .*|resources: .*|message: None)$")

#: The lines that say what went wrong: errors of claimcheck, of Snakemake, and of Python itself.
_PRIORITY_PATTERNS = re.compile(
    r"(?:^\s*(?:ERROR\s+|error: ))"
    r"|(?:^BLOCKED:\s+)"
    r"|(?:SPECIFICATION ERROR)"
    r"|(?:\b(?:DatasetError|BeliefError|EmitError|TOMLDecodeError)\b)"
    r"|(?:\b(?:MissingInputException|AmbiguousRuleException|WorkflowError|RuleException)\b)"
    r"|(?:\b(?:SyntaxError|ValueError|FileNotFoundError|KeyError|TypeError|RuntimeError|"
    r"ModuleNotFoundError|ImportError):)"
)


def _snakemake_python_ok(smk_path: Path) -> bool:
    """Whether this `snakemake` runs on Python 3.11 or newer, which claimcheck needs.

    The program is a small script, and its first line names the Python that runs it, as in `#!/opt/env/bin/python3.11`.
    A line without a version counts as fine.
    """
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
    # In `#!/usr/bin/env python3.11` the Python is the second word.
    interp = parts[1] if Path(parts[0]).name == "env" and len(parts) > 1 else parts[0]
    m = re.search(r"python(\d+)\.(\d+)", Path(interp).name)
    if m:
        return (int(m.group(1)), int(m.group(2))) >= (3, 11)
    return True


def _find_snakemake(py_exe: str | None = None) -> str | None:
    """The path of a `snakemake` that can run here, or None.

    One that is installed with the Python `py_exe`, or with the running one, comes before one on the PATH.
    """
    # A way to try out what happens on a computer without Snakemake.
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
    """Whether a line of output can be left out, because it says nothing about what went wrong."""
    s = line.strip()
    if not s:
        return True
    if any(tok in line for tok in _BOILERPLATE_SUBSTRINGS):
        return True
    # The command of a rule, printed in full. If claimcheck is installed, it begins with the Python. A message that
    # names a command has a ` before it, or a : behind the name.
    if ("PYTHONPATH=" in s and "-m claimcheck." in s) or re.match(r"('[^']+'|[^\s`]+) -m claimcheck\.\w+ ", s):
        return True
    # The time, which Snakemake prints above each job.
    if s.startswith("[") and s.endswith("]") and len(s) < 40 and ":" in s:
        return True
    if s in ("shell:", "Traceback (most recent call last):"):
        return True
    return _JOB_DETAILS.match(line) is not None


def _extract_error_summary(raw_output: str, step: str = "") -> str:
    """What went wrong in a step, in few lines, taken from everything that the step printed.

    The lines that name an error come first. After them come the last 12 of the others, because the end of the output
    is where a run stopped. What Snakemake prints about itself and this computer is left out.
    """
    lines = _SNAKEMAKE_TABLES.sub("", raw_output).splitlines()
    priority: list[str] = []
    context_lines: list[str] = []
    # Some errors of claimcheck go on over several lines, and the lines after the first are indented. This says that
    # the line before belongs to such an error.
    capture_indented = False

    for line in lines:
        if _is_boilerplate_line(line):
            capture_indented = False
            continue
        s = line.strip()
        # The place in the code, from a Python traceback. It does not help somebody who reads a summary.
        if s.startswith('File "') and ", line " in s:
            capture_indented = False
            continue
        if _PRIORITY_PATTERNS.search(line):
            if s not in priority:
                priority.append(s)
            capture_indented = any(
                k in line for k in ("error: ", "DatasetError", "BeliefError", "SPECIFICATION ERROR")
            )
            continue
        if capture_indented and line.startswith("  "):
            if s not in priority:
                priority.append(f"  {s}")
            continue
        capture_indented = False
        if s.startswith("Error in rule "):
            if s not in priority:
                priority.append(s)
            continue
        if s not in context_lines:
            context_lines.append(s)

    ordered = priority + [c for c in context_lines if c not in priority][-12:]
    # If every line was left out, show the beginning of the output as it is, or at least say which step it was.
    if not ordered:
        cleaned = [ln.strip() for ln in lines if ln.strip()][:10]
        ordered = cleaned or ([f"{step} failed with no output"] if step else ["pipeline failed"])
    prefix = f"[{step}] " if step and not ordered[0].startswith(f"[{step}]") else ""
    ordered[0] = prefix + ordered[0]
    return "\n".join(ordered)


def _pipeline_env(py: str) -> dict[str, str]:
    """The environment variables for the steps, so that they use this claimcheck and open nothing on the screen."""
    # A project can have rules that run with another Python, so an installed claimcheck adds no folder here.
    folders = [folder for folder in (checkout(), os.environ.get("PYTHONPATH")) if folder]
    # The rules can start a program of yours after a result (see `claims.smk`). A run from here does that only if
    # CLAIMCHECK_AFTER_RESULT names one. Otherwise it gets `true`, a program that does nothing.
    after_cmd = "/bin/true" if Path("/bin/true").exists() else "true"
    return {
        **os.environ,
        **({"PYTHONPATH": os.pathsep.join(folders)} if folders else {}),
        "CLAIMCHECK_PY": py,
        "CLAIMCHECK_OPEN_DASHBOARD": "0",
        "CLAIMCHECK_AFTER_RESULT": os.environ.get("CLAIMCHECK_AFTER_RESULT", after_cmd),
    }


def _run_command(command: list[str], root: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run a command in the folder of the project, and keep everything that it prints.

    It gets an empty standard input. The MCP server receives the requests of its client on that channel, and a step
    that reads from it would swallow them.
    """
    return subprocess.run(
        command,
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )


def _printed(run: subprocess.CompletedProcess[str]) -> str:
    """Everything that a command printed, to look for the reason why it failed."""
    return run.stdout + "\n" + run.stderr


def _outcome(
    mode: str,
    root: Path,
    target: str,
    steps: list[str],
    warnings: list[str],
    runs: list[subprocess.CompletedProcess[str]],
    *,
    failed: bool = False,
) -> dict[str, Any]:
    """What `run_pipeline` returns, made from the commands in `runs`.

    A run stops at the first step that it cannot do without. So if it failed, the last step is the one that went wrong.
    """
    outcome: dict[str, Any] = {
        "ok": not failed,
        "mode": mode,
        "target": target,
        "returncode": (runs[-1].returncode or 1) if failed else 0,
    }
    if failed:
        outcome["failed_step"] = steps[-1]
    return outcome | {
        "steps": steps,
        "warnings": warnings,
        "error_summary": _extract_error_summary(_printed(runs[-1]), steps[-1]) if failed else "",
        "stdout": "".join(run.stdout for run in runs),
        "stderr": "".join(run.stderr for run in runs),
        "dashboard": str(root / "results" / "dashboard.html"),
        "claims_json": str(root / "results" / "claims.json"),
    }


def _practice_changed(root: Path) -> bool:
    """Whether the best-practice checks warn about something else now than when Snakemake had the claims judged.

    Snakemake does not know the files that these checks read. It would leave a warning about one that was repaired.
    """
    from claimcheck.bestpractices import BEST_PRACTICE
    from claimcheck.bestpractices.__main__ import failed_checks
    from claimcheck.grading import run_record

    try:
        # Without a record no rule makes this file, and Snakemake would stop if it were told to make it again.
        if not run_record(root, "results/claims.json"):
            return False
        verdicts = json.loads((root / "results" / "claims.json").read_text(encoding="utf-8"))
        found, all_asked = failed_checks(root)
        return all_asked and found != [w for w in verdicts["warnings"] if w["code"] == BEST_PRACTICE]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _run_snakemake(smk: str, root: Path, target: str, env: dict[str, str]) -> dict[str, Any]:
    """Let Snakemake do the work, and say how it went.

    First comes a dry run, which finds a missing file or a wrong name before anything is computed.
    """
    steps: list[str] = []
    # Snakemake would make the verdicts again for any target, and whatever they need, so only do it for these.
    asked = target in ("all", "check_claims", "results/claims.json")
    again = ["--forcerun", "results/claims.json"] if asked and _practice_changed(root) else []
    for option in ("-n", "-c1"):
        steps.append(f"snakemake {option}")
        run = _run_command([smk, option, target, *again], root, env)
        if run.returncode != 0:
            return _outcome("snakemake", root, target, steps, [], [run], failed=True)
    return _outcome("snakemake", root, target, steps, [], [run])


def _steps_for(root: Path, target: str) -> Iterator[tuple[str, list[str]]]:
    """The steps that lead to `target`, in their order: the name of each, and what goes after `python -m`.

    These are the steps of the rules in `claims.smk`, except that no program of yours is started after a result.
    """
    # Look for mistakes in `context.toml`, and judge the claims.
    yield "validate", ["claimcheck.validate", ".", "--check", "--baseline", COLUMN_BASELINE]
    yield "relate", ["claimcheck.relate", ".", "results/claims.json"]

    # Draw the claims, look for one that could not have failed, and list the questions that are still open.
    yield "figures", ["claimcheck.figures", ".", "figures/claims"]
    yield "scrutiny", ["claimcheck.scrutiny", "."]
    yield "propose", ["claimcheck.propose", "."]

    if target != "results/claims.json":
        # The beliefs, if the project has any or the caller asks for them.
        try:
            has_belief = bool(read_context(root).get("belief"))
        except (OSError, ProjectError):
            has_belief = False
        if has_belief or target == "results/belief.json":
            yield "belief", ["claimcheck.belief", ".", "results/belief.json"]

        # The description of the data. The graph is made from this file, so it is needed there too.
        if target in ("all", "results/croissant.json", "results/graph.ttl"):
            yield "croissant", ["claimcheck.croissant", ".", "results/croissant.json"]
        if target in ("all", "results/graph.ttl"):
            yield "graph", ["claimcheck.graph", ".", "results/graph.ttl"]

        # The entry for a data catalogue.
        if target in ("all", "results/dcat.ttl"):
            yield "dcat", ["claimcheck.emit", "dcat", ".", "results/dcat.ttl"]

    # The page comes last, so that it can show everything that was made before.
    yield "dashboard", ["claimcheck.dashboard", ".", "results/dashboard.html"]


def _warning_after(step: str, run: subprocess.CompletedProcess[str]) -> str | None:
    """What to say about a step that failed if the run can go on without it, or None if it cannot."""
    printed = _printed(run)
    # Extras around the verdicts, which stand without them.
    if step in ("figures", "scrutiny", "propose", "dashboard"):
        return f"{step}: {_extract_error_summary(printed, step)}"
    # These two need the package `rdflib`, which not everybody has installed.
    without_rdflib = "rdflib" in printed or (step == "dcat" and "needs the 'graph' extra" in printed)
    if step in ("graph", "dcat") and without_rdflib:
        return f"{step}: skipped because optional extra `rdflib` is missing"
    return None


def _run_python_fallback(root_path: Path, target: str, py: str, env: dict[str, str]) -> dict[str, Any]:
    """Run the steps of `claims.smk` one after the other, without Snakemake, and say how it went."""
    claims_out = root_path / "results" / "claims.json"
    steps: list[str] = []
    warnings: list[str] = []
    runs: list[subprocess.CompletedProcess[str]] = []
    for step, arguments in _steps_for(root_path, target):
        # The old verdicts go first, as in Snakemake, so a file that is there afterwards is new.
        if step == "relate":
            claims_out.unlink(missing_ok=True)
        steps.append(step)
        run = _run_command([py, "-m", *arguments], root_path, env)
        runs.append(run)

        # `relate` ends with an error if one claim has a mistake in it, but by then it has written the verdicts of all.
        # So it only failed if they are not there.
        if step == "relate":
            failed = not claims_out.is_file() or claims_out.stat().st_size == 0
        else:
            failed = run.returncode != 0
        if not failed:
            continue
        warning = _warning_after(step, run)
        if warning is None:
            return _outcome("python-fallback", root_path, target, steps, warnings, runs, failed=True)
        warnings.append(warning)
    return _outcome("python-fallback", root_path, target, steps, warnings, runs)


def run_pipeline(
    root: Path | str,
    target: str = "all",
    py_exe: str | None = None,
    *,
    force_fallback: bool = False,
) -> dict[str, Any]:
    """Run a project, from the data to the page with the verdicts, and say how it went.

    Snakemake does the work if it is installed and the project has a `Snakefile`: a dry run first, which finds a
    missing file or a wrong name before anything is computed, and then the real one. Otherwise the same steps are
    started from here, but then CLAIMCHECK_AFTER_RESULT has no effect.

    Parameters
    ----------
    root
        The folder with `context.toml`.
    target
        What to make: `all`, the name of a rule, or a file such as `results/claims.json`. Without Snakemake a rule
        name other than `all` is not understood, so name the file.
    py_exe
        The Python for the steps. Without it, the one in the environment variable `CLAIMCHECK_PY`, or the running one.
    force_fallback
        Do without Snakemake even if it is there.

    Returns
    -------
    dict
        `ok` says whether it worked. If not, `failed_step` names the step and `error_summary` what went wrong in it.
        `mode` is `snakemake` or `python-fallback`. `steps` lists what ran, and `warnings` the extras that did not
        work. `stdout` and `stderr` hold what was printed, `returncode` is the exit status, and `dashboard` and
        `claims_json` are the paths of the two main results.

    Raises
    ------
    ValueError
        If `target` is not a text, is empty, or begins with a `-`. Snakemake would read a `-` as an option, and one of
        them, `--snakefile`, runs a workflow from anywhere on the computer.
    """
    if not isinstance(target, str) or not target.strip() or target.lstrip().startswith("-"):
        raise ValueError(f"target must be a rule or file name, not {target!r}; options cannot be passed as a target")
    root_path = Path(root).resolve()
    py = py_exe or os.environ.get("CLAIMCHECK_PY") or sys.executable
    env = _pipeline_env(py)

    smk = None if force_fallback else _find_snakemake(py)
    if smk is None or not (root_path / "Snakefile").is_file():
        return _run_python_fallback(root_path, target, py, env)
    outcome = _run_snakemake(smk, root_path, target, env)
    # A Snakemake from another environment cannot read the Snakefile. Going on without it would leave out the rules of
    # the project, and could judge old data.
    if outcome.get("failed_step") == "snakemake -n" and "No module named 'claimcheck'" in outcome["error_summary"]:
        outcome["error_summary"] = f"{smk} does not find claimcheck. Install both in one environment."
    return outcome
