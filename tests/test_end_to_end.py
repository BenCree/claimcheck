"""The example project, run through Snakemake as a reader of the README would run it.

Other tests look at single functions. This one checks the whole promise: two commands give a description of the data
with its claims checked, and the official validator of the format accepts it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from _snakemake import snakemake_cmd, why_not

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "energy_vs_affinity"


def _run(*argv, cwd=EXAMPLE):
    return subprocess.run(
        argv, capture_output=True, text=True, cwd=str(cwd), env={**os.environ, "PYTHONPATH": str(REPO)}
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The example, built in a copy without results. Results that somebody left behind would let every test here pass
    without running anything."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    work = tmp_path_factory.mktemp("e2e") / "example"
    shutil.copytree(EXAMPLE, work)
    shutil.rmtree(work / "results", ignore_errors=True)
    r = _run(*sm, "-c1", cwd=work)
    assert r.returncode == 0, r.stderr[-2000:]
    return work


def test_the_dry_run_lists_every_rule(tmp_path):
    """In a copy without results. Where they exist, `snakemake -n` rightly answers that there is nothing to do."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work)
    shutil.rmtree(work / "results", ignore_errors=True)
    r = _run(*sm, "-n", cwd=work)
    assert r.returncode == 0, r.stderr[-1500:]
    for rule in ("check_claims", "belief", "croissant", "graph", "dcat"):
        assert f"rule {rule}:" in r.stdout, rule


def test_a_first_run_shows_both_verdicts(built):
    """One claim agrees and the other one is refuted, so a reader learns from the
    first run that both exist."""
    d = json.loads((built / "results/claims.json").read_text())
    assert d["verdicts"] == {"agrees": 1, "refuted": 1}, d["verdicts"]


def test_a_mistake_in_one_claim_keeps_the_verdict_on_the_other(tmp_path):
    """`relate` ends with an error then, and Snakemake deletes the results of a job that fails."""
    sm = snakemake_cmd()
    if sm is None:
        pytest.skip(why_not())
    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work, ignore=shutil.ignore_patterns(".*", "results"))
    text = (work / "context.toml").read_text()
    (work / "context.toml").write_text(text.replace('kind = "correlation"', 'kind = "corelation"', 1))
    r = _run(*sm, "-c1", "check_claims", cwd=work)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads((work / "results/claims.json").read_text())
    assert d["n_spec_errors"] == 1 and d["verdicts"]["unverifiable"] == 1 and len(d["verdicts"]) == 2


def test_snakemake_recorded_the_dataset_digest_without_us_writing_one(built):
    """claimcheck writes no record of a run, because Snakemake already keeps a checksum of every input. It keeps none
    of an output. So the rule that makes croissant.json has to have the data files as inputs, or their checksums are
    nowhere."""
    import base64

    records = list((built / ".snakemake" / "metadata").rglob("*"))
    found = {}
    for f in (p for p in records if p.is_file()):
        target = base64.b64decode(f.name).decode()
        rec = json.loads(f.read_text())
        found[Path(target).name] = rec.get("input_checksums") or {}

    croissant = found.get("croissant.json")
    assert croissant, f"no metadata record for croissant.json; saw {list(found)}"
    hashed = {Path(k).name: v for k, v in croissant.items()}
    for name in ("energies.csv", "experimental_affinity.csv"):
        assert name in hashed, hashed
        assert hashed[name].startswith("sha256:"), hashed
    # The file that stands for a table that somebody exported by hand has a checksum too, because a rule reads it.
    # context.toml has one as well, so nobody can edit a claim without a trace.
    assert "context.toml" in hashed, hashed


def test_the_croissant_validates(built):
    if shutil.which("mlcroissant") is None:
        pytest.skip("mlcroissant is not installed")
    out = built / "results/croissant.json"
    r = subprocess.run(["mlcroissant", "validate", "--jsonld", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "error(s)" not in r.stderr, r.stderr[-1500:]


def test_the_croissant_carries_units_croissant_itself_cannot_express(built):
    """Croissant 1.1 has no place for a unit: the specification has no `unitText`, `unitCode`, `PropertyValue` or
    `variableMeasured`, and nothing of QUDT, a vocabulary for units. So the units go in under claimcheck's own
    names."""
    d = json.loads((built / "results/croissant.json").read_text())
    from claimcheck.namespace import NS as ns

    fields = [f for rs in d["recordSet"] for f in rs["field"]]
    assert len(fields) == 3
    for f in fields:
        assert f[f"{ns}unit"], f
        assert f[f"{ns}unitSystem"] == "UDUNITS-2"
