"""End-to-end regression suite for T005 (mammalian cryptochrome isoform selectivity).

Verifies SHA-256 digests of the five upstream CSVs, presence and structure of
`LITERATURE_QUOTES.md` and `tutorial.ipynb`, and clean execution of the full
pure-stdlib `claimcheck` pipeline (`prepare_cryptochrome_data.py`, `validate`,
`relate`, `belief`, `scrutiny`, `grading --origins`, and `dashboard.build`) in an
isolated `tmp_path` copy.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from claimcheck import belief, dashboard, grading, relate, scrutiny, validate

REPO = Path(__file__).resolve().parents[1]
TUTORIALS_DIR = REPO / "tutorials"
DATA_DIR = TUTORIALS_DIR / "data"
T005_DIR = TUTORIALS_DIR / "T005_cryptochrome_isoform_selectivity"

EXPECTED_UPSTREAM_SHA256: dict[str, str] = {
    "cryptochrome_rcsb_chains.csv": (
        "5fb963a759c457a6264dcabb1877bbc0cb1a4f9aff1c350fbbbde01a56cde3e9"
    ),
    "cryptochrome_pocket_vs_lid_7d0m_7d0n.csv": (
        "ff081486b848f41168276d55d6899fa0a4aa3efb40d33db65af8dbac6bfe5fa7"
    ),
    "cryptochrome_chembl4257306_sar.csv": (
        "f0d6301661c05a17fa6b5f743782ded5eb22d7a629ed24980da24317c49e6f71"
    ),
    "cryptochrome_aid1797653_epimers.csv": (
        "551e06078217170444beb427113be8b35236fc06314afd650541bed9c3bedcc4"
    ),
    "cryptochrome_dual_assay_flag3_vs_per2.csv": (
        "74b607d6c86de4013cda45b25dd059309f5c214696c0ae77df3007c8676dfbdd"
    ),
}

EXPECTED_PDB_IDS: tuple[str, ...] = (
    "4K0R", "4CT0", "5T5X", "6KX4", "6KX5", "6KX6", "6KX7", "6LUE",
    "6OF7", "7D0M", "7D19", "7D1C", "7DLI", "7WVA", "4I6E", "4I6G",
    "4I6J", "4MLP", "4U8H", "6KX8", "7D0N", "7EJ9", "7V8Y", "7V8Z",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def built_t005(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Copy T005 and upstream CSVs into an isolated temp tree and run the pipeline."""
    work_tutorials = tmp_path_factory.mktemp("t005_e2e") / "tutorials"
    work_data = work_tutorials / "data"
    work_data.mkdir(parents=True, exist_ok=True)
    for csv_name in EXPECTED_UPSTREAM_SHA256:
        shutil.copy2(DATA_DIR / csv_name, work_data / csv_name)

    work_t005 = work_tutorials / "T005_cryptochrome_isoform_selectivity"
    shutil.copytree(
        T005_DIR,
        work_t005,
        ignore=shutil.ignore_patterns(
            "data", "results", "figures", ".snakemake", "__pycache__", "*.pyc",
        ),
    )

    prep = subprocess.run(
        [sys.executable, "scripts/prepare_cryptochrome_data.py"],
        cwd=str(work_t005),
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
    )
    assert prep.returncode == 0, prep.stdout + prep.stderr

    val = validate.validate(work_t005)
    assert val["n_errors"] == 0, val["problems"]
    assert val.get("n_warnings", 0) == 0, val["problems"]
    assert val["n_pending"] == 0, val["problems"]
    assert validate.main([str(work_t005), "--check"]) == 0

    claims_out = work_t005 / "results" / "claims.json"
    assert relate.main([str(work_t005), str(claims_out)]) == 0
    assert claims_out.is_file()

    belief_out = work_t005 / "results" / "belief.json"
    assert belief.main([str(work_t005), str(belief_out)]) == 0
    assert belief_out.is_file()

    dash_out = dashboard.build(work_t005)
    assert dash_out.is_file()
    return work_t005


def test_t005_upstream_csv_sha256_digests() -> None:
    for csv_name, expected_digest in EXPECTED_UPSTREAM_SHA256.items():
        csv_path = DATA_DIR / csv_name
        assert csv_path.is_file(), f"Missing upstream dataset: {csv_path}"
        assert _sha256(csv_path) == expected_digest, f"SHA-256 mismatch on {csv_name}"


def test_t005_literature_quotes_compendium() -> None:
    quotes_path = T005_DIR / "LITERATURE_QUOTES.md"
    readme_path = T005_DIR / "README.md"
    assert quotes_path.is_file(), "LITERATURE_QUOTES.md must exist"
    assert readme_path.is_file(), "T005 README.md must exist"

    quotes_text = quotes_path.read_text(encoding="utf-8")
    for acc in ("P97784", "Q16526", "Q9R194", "Q49AN0", "W418"):
        assert acc in quotes_text, f"Expected {acc} in LITERATURE_QUOTES.md"
    for pdb_id in EXPECTED_PDB_IDS:
        assert pdb_id in quotes_text, f"Expected PDB ID {pdb_id} in LITERATURE_QUOTES.md"
    assert not scrutiny.PROSE_TRIPLE.findall(quotes_text)
    assert not scrutiny.PROSE_TRIPLE.findall(readme_path.read_text(encoding="utf-8"))


def test_t005_tutorial_notebook_valid_nbformat4() -> None:
    nb_path = T005_DIR / "tutorial.ipynb"
    assert nb_path.is_file(), "tutorial.ipynb must exist"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, f"Expected nbformat == 4, got {nb.get('nbformat')}"
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) > 0


def test_t005_adjudicated_verdicts(built_t005: Path) -> None:
    doc = json.loads((built_t005 / "results" / "claims.json").read_text(encoding="utf-8"))
    assert doc.get("n_spec_errors", 0) == 0
    verdicts = doc.get("verdicts") or {}
    assert verdicts.get("agrees", 0) >= 1, verdicts
    assert verdicts.get("refuted", 0) >= 1, verdicts

    rows_by_id = {str(r.get("id", "")): r for r in doc.get("relationships", [])}
    s1_ids = [cid for cid in rows_by_id if cid == "S1" or cid.startswith("S1_")]
    assert s1_ids, f"Expected S1 structural claim in {sorted(rows_by_id)}"
    assert rows_by_id[s1_ids[0]]["verdict"] == "refuted", rows_by_id[s1_ids[0]]


def test_t005_belief_propagation_routes_s1_refutation(built_t005: Path) -> None:
    g = belief.BeliefGraph.from_project(built_t005)
    assert "rigid_homology_docking_shortlist" in g.rests_on, g.rests_on
    assert "isoform_selective_lead_triage" in g.rests_on, g.rests_on

    rigid_caveats = g.caveats_on("rigid_homology_docking_shortlist")
    falsified_rigid = [c for c in rigid_caveats if c["status"] == "falsified"]
    assert falsified_rigid, (
        f"Expected S1 refutation to propagate a falsified caveat to "
        f"rigid_homology_docking_shortlist; got {rigid_caveats}"
    )

    triage_caveats = g.caveats_on("isoform_selective_lead_triage")
    falsified_triage = [c for c in triage_caveats if c["status"] == "falsified"]
    assert not falsified_triage, (
        f"isoform_selective_lead_triage must have no falsified dependency; "
        f"got {falsified_triage}"
    )


def test_t005_scrutiny_and_origins_are_clean(built_t005: Path) -> None:
    rep = scrutiny.audit(built_t005)
    assert rep["total"] == 0, rep["warnings"]
    assert rep["warnings"] == []
    assert scrutiny.main([str(built_t005), "--check"]) == 0

    origin_rows = grading.check_origins(built_t005)
    assert origin_rows, "Expected declared datasets in context.toml"
    assert all(r["ok"] for r in origin_rows), origin_rows
    assert grading.main([str(built_t005), "--origins"]) == 0


def test_t005_dashboard_side_by_side_layout(built_t005: Path) -> None:
    html_text = (built_t005 / "results" / "dashboard.html").read_text(encoding="utf-8")
    for marker in (
        "card-grid",
        "fig-panel",
        "ci-panel",
        "ci-svg",
        "DATA FIGURE",
        "CONFIDENCE INTERVAL &amp; REFEREE VERDICT",
        "Belief Propagation",
        "S1_naive_lid_equals_pocket_ca_shift",
        "rigid_homology_docking_shortlist",
        "isoform_selective_lead_triage",
    ):
        assert marker in html_text, f"Missing side-by-side dashboard marker: {marker}"
