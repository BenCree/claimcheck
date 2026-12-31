"""One misspelt claim must not cost a project its other verdicts, and a checker that breaks down must be noticed.

Snakemake deletes the output of a failed job. When a claim names something that does not exist, `relate` writes all
verdicts and then ends with an error. So the rule lets that error pass if the file is there.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from test_context_retrigger import CONTEXT, ROWS, SNAKEFILE  # noqa: E402

from claimcheck.workflow import RULES  # noqa: E402

UNSOUND = """
[[relationships]]
id = "R2_names_a_method_that_does_not_exist"
x = "runs.a"
y = "runs.b"
kind = "correlation"
method = "not_a_method"
claimed = 1.0
resampling_unit = "batch"
"""


def _project(tmp_path: Path, context: str) -> Path:
    """Write a project of one table, with a Snakefile that takes in the rules of claimcheck."""
    proj = tmp_path / "fixture"
    (proj / "data").mkdir(parents=True)
    (proj / "context.toml").write_text(context.lstrip())
    (proj / "data" / "rows.csv").write_text(ROWS)
    (proj / "Snakefile").write_text(SNAKEFILE.format(repo=str(REPO), rules=RULES).lstrip())
    return proj


def _run(proj: Path, python: str, *extra, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Let Snakemake make the verdicts, with `python` as the Python that the rules start."""
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    env = {**os.environ, "PYTHONPATH": str(REPO), "CLAIMCHECK_PY": python, **(env_extra or {})}
    return subprocess.run(
        [*snakemake_cmd(), "-c1", "results/claims.json", *extra],
        capture_output=True,
        text=True,
        cwd=str(proj),
        env=env,
    )


def test_a_specification_error_keeps_the_verdict_file(tmp_path):
    proj = _project(tmp_path, CONTEXT + UNSOUND)
    # `validate` runs first and stops at the unknown method.
    r_unrecorded = _run(proj, sys.executable)
    assert r_unrecorded.returncode != 0
    assert "not_a_method" in r_unrecorded.stdout + r_unrecorded.stderr

    # A baseline says how many errors a project is known to have. With one recorded, `validate` lets it pass.
    base = tmp_path / "baseline.json"
    base.write_text(json.dumps({str(proj.resolve()): 1}))
    r = _run(proj, sys.executable, env_extra={"CLAIMCHECK_BASELINE": str(base)})
    out = proj / "results" / "claims.json"
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert out.is_file(), "one unsound claim must not remove the verdicts"
    doc = json.loads(out.read_text())
    assert doc["n_spec_errors"] == 1
    rows = {row["id"]: row for row in doc["relationships"]}
    assert rows["R1_b_tracks_a"]["verdict"] == "agrees", "the sound claim is still adjudicated"
    assert rows["R2_names_a_method_that_does_not_exist"]["spec_error"]
    assert "SPECIFICATION ERROR" in r.stdout + r.stderr, "and it is still said loudly"


def test_a_run_without_snakemake_reads_the_baseline_too(tmp_path):
    """The steps ask for the baseline when the module is loaded, so this needs a Python of its own."""
    proj = _project(tmp_path, CONTEXT + UNSOUND)
    base = tmp_path / "baseline.json"
    base.write_text(json.dumps({str(proj.resolve()): 1}))
    run = "import sys; from claimcheck.workflow import run_pipeline as r; print(r(sys.argv[1], force_fallback=True)['ok'])"
    said = []
    for more in ({}, {"CLAIMCHECK_BASELINE": str(base)}):
        env = {**os.environ, "PYTHONPATH": str(REPO), **more}
        done = subprocess.run([sys.executable, "-c", run, str(proj)], env=env, capture_output=True, text=True)
        said.append(done.stdout.strip())
    assert said == ["False", "True"]


def test_a_checker_that_writes_nothing_fails_the_rule_and_leaves_no_old_verdicts(tmp_path):
    """Verdicts of an earlier run that stay behind would look like the result of this one."""
    proj = _project(tmp_path, CONTEXT)
    out = proj / "results" / "claims.json"
    out.parent.mkdir()
    out.write_text('{"relationships": "OLD"}\n')
    # A Python that fails when it is asked to run `claimcheck.relate`, and otherwise works.
    stub = tmp_path / "python_without_relate"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'for a in "$@"; do [ "$a" = claimcheck.relate ] && exit 1; done\n'
        f'exec {sys.executable} "$@"\n'
    )
    stub.chmod(0o755)
    r = _run(proj, str(stub), "-f")
    assert r.returncode != 0, (r.stdout + r.stderr)[-2000:]
    assert not out.exists()
