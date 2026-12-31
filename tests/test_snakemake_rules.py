"""The tests that Snakemake writes for the rules of `examples/energy_vs_affinity`, run together with ours.

`snakemake --generate-unit-tests` writes one test for each rule, and that test runs the rule alone on a
copy of its inputs. We did not write them, and we change one word in them (see the last test). This file
runs them, and it fails when a rule has no test, because nothing else would show that.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"
GENERATED = EXAMPLE / ".tests" / "unit"


def _rules_in_snakefile() -> set[str]:
    text = (EXAMPLE / "Snakefile").read_text()
    # Snakemake writes no test for `all`, because that rule runs nothing.
    return {m for m in re.findall(r"^rule (\w+):", text, re.M) if m != "all"}


def test_a_generated_test_exists_for_every_rule():
    """Somebody who adds a rule and forgets to generate its test would otherwise see every test pass."""
    if not GENERATED.is_dir():
        pytest.skip("run `snakemake --generate-unit-tests` in examples/energy_vs_affinity/")
    have = {p.stem[len("test_") :] for p in GENERATED.glob("test_*.py")}
    missing = _rules_in_snakefile() - have
    assert not missing, (
        f"rules with no generated test: {sorted(missing)}. Regenerate with "
        f'`cd examples/energy_vs_affinity && snakemake --generate-unit-tests`, then replace "python" '
        f"by sys.executable in the new files."
    )


def test_snakemakes_generated_rule_tests_pass(tmp_path):
    """Each rule runs alone in a temporary folder, on a copy of its inputs."""
    if not GENERATED.is_dir():
        pytest.skip("run `snakemake --generate-unit-tests` in examples/energy_vs_affinity/")
    if snakemake_cmd() is None:
        pytest.skip(why_not())
    import hashlib
    import json
    import shutil

    from claimcheck import relate

    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    unit = work / ".tests" / "unit"
    # The expected result names the version of `relate.py` that made it. That one field is set to the
    # version we have here, so that the comparison is about the verdicts.
    exp_claims = unit / "check_claims" / "expected" / "results" / "claims.json"
    if exp_claims.is_file() and relate.__file__:
        doc = json.loads(exp_claims.read_text())
        doc["relate_sha256"] = hashlib.sha256(Path(relate.__file__).read_bytes()).hexdigest()[:16]
        exp_claims.write_text(json.dumps(doc, indent=2) + "\n")
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", str(unit)],
        capture_output=True,
        text=True,
        cwd=str(work),
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]


def test_the_generated_tests_use_this_interpreter():
    """Snakemake writes a plain `python` into the tests, and that can be another Python, one without
    claimcheck. So `sys.executable` has to be put in its place after the tests are generated."""
    if not GENERATED.is_dir():
        pytest.skip("run `snakemake --generate-unit-tests` in examples/energy_vs_affinity/")
    for p in GENERATED.glob("test_*.py"):
        src = p.read_text()
        assert '"python",' not in src, (
            f"{p.name} still calls a bare `python`; re-pin it to `sys.executable` after regenerating"
        )
