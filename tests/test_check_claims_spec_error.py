"""A specification error must not cost a directory its verdicts, and a checker that crashes must.

`relate` exits 1 when a claim names something that is not in the data. It has written results/claims.json by
then, with the sound claims adjudicated and the unsound one marked. Inside `check_claims` that exit failed the
job, and Snakemake deletes the outputs of a failed job, so one unsound claim removed every verdict in the
directory. The column check run before `relate` does not prevent it: it passes an error recorded in the
baseline, and it does not look at the method name.

The second test is the other side: where `relate` fails without writing, the rule must still fail and no earlier
verdict file may be left standing as though this run had produced it.

Run: /home/ben/miniforge3/envs/al_mace/bin/python -m pytest tests/test_check_claims_spec_error.py -q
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

from claimcheck.workflow import RULES  # noqa: E402
from test_context_retrigger import CONTEXT, ROWS, SNAKEFILE  # noqa: E402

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
    proj = tmp_path / "fixture"
    (proj / "data").mkdir(parents=True)
    (proj / "context.toml").write_text(context.lstrip())
    (proj / "data" / "rows.csv").write_text(ROWS)
    (proj / "Snakefile").write_text(SNAKEFILE.format(repo=str(REPO), rules=RULES).lstrip())
    return proj


def _run(proj: Path, python: str, *extra, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    env = {**os.environ, "PYTHONPATH": str(REPO), "CLAIMCHECK_PY": python, **(env_extra or {})}
    return subprocess.run([*snakemake_cmd(), "-c1", "results/claims.json", *extra],
                          capture_output=True, text=True, cwd=str(proj), env=env)


def test_a_specification_error_keeps_the_verdict_file(tmp_path):
    proj = _project(tmp_path, CONTEXT + UNSOUND)
    # New unknown-method errors are caught pre-flight by validate unless grandfathered in baseline.
    r_unrecorded = _run(proj, sys.executable)
    assert r_unrecorded.returncode != 0
    assert "not_a_method" in r_unrecorded.stdout + r_unrecorded.stderr

    # When recorded in the baseline, validate lets it through and check_claims keeps results/claims.json.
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


def test_a_checker_that_writes_nothing_fails_the_rule_and_leaves_no_old_verdicts(tmp_path):
    proj = _project(tmp_path, CONTEXT)
    out = proj / "results" / "claims.json"
    out.parent.mkdir()
    out.write_text('{"relationships": "OLD"}\n')
    stub = tmp_path / "python_without_relate"
    stub.write_text("#!/usr/bin/env bash\n"
                    'for a in "$@"; do [ "$a" = claimcheck.relate ] && exit 1; done\n'
                    f'exec {sys.executable} "$@"\n')
    stub.chmod(0o755)
    r = _run(proj, str(stub), "-f")
    assert r.returncode != 0, (r.stdout + r.stderr)[-2000:]
    assert not out.exists()
