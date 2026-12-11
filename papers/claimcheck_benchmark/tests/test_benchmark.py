"""Verification tests for claimcheck_benchmark tables, verdicts, and figures."""
from __future__ import annotations

import json
from pathlib import Path

from claimcheck import belief, grading, scrutiny, validate

BENCH_DIR = Path(__file__).resolve().parents[1]


def test_benchmark_validation_and_scrutiny_clean() -> None:
    v = validate.validate(BENCH_DIR)
    assert v["n_errors"] == 0, v["problems"]
    assert v["n_pending"] == 0, v["problems"]

    doc = json.loads((BENCH_DIR / "results" / "claims.json").read_text(encoding="utf-8"))
    assert doc.get("n_spec_errors", 0) == 0
    assert "null_screen" in (doc.get("families") or {})
    fam = doc["families"]["null_screen"]
    assert fam["family_size"] == 4
    assert fam["n_null_rejected"] == 0

    by_id = {r["id"]: r for r in doc["relationships"]}
    f1_row = by_id["BM_RET_F1_P1_shortlist_f1_with_confusion_counts"]
    assert (f1_row["tp"], f1_row["fp"], f1_row["fn"], f1_row["tn"]) == (12, 3, 4, 41)
    psdi_row = by_id["BM_PSDI_P1_plain_dcat_25_shacl_violations_resolved"]
    assert psdi_row["n_units"] >= 15 and psdi_row["verdict"] == "agrees"
    assert by_id["BM_CRY_S1_naive_lid_equals_pocket_ca_shift"]["verdict"] == "refuted"

    rep = scrutiny.audit(BENCH_DIR)
    assert rep["total"] == 0, rep["warnings"]
    assert all(r["ok"] for r in grading.check_origins(BENCH_DIR))


def test_benchmark_belief_and_figures() -> None:
    g = belief.BeliefGraph.from_project(BENCH_DIR)
    assert any(c["status"] == "falsified" for c in g.caveats_on("rigid_homology_docking_shortlist"))
    assert not any(c["status"] == "falsified" for c in g.caveats_on("isoform_selective_lead_triage"))

    for stem in (
        "F2_calibration_and_multiplicity",
        "F3_conformance_and_provenance",
        "F4_cryptochrome_selectivity_and_belief",
        "F5_cryptochrome_ligands_and_lid_geometry",
    ):
        png = BENCH_DIR / "figures" / f"{stem}.png"
        side = BENCH_DIR / "figures" / f"{stem}.commentary.md"
        assert png.is_file() and png.stat().st_size > 10_000
        assert side.is_file() and "\u2014" not in side.read_text(encoding="utf-8")
