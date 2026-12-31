"""Tutorial 5 from its made-up data to its dashboard: the 16 verdicts, and which result gets a caveat."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from claimcheck import belief, dashboard, grading, relate, scrutiny, validate

REPO = Path(__file__).resolve().parents[1]
T005 = REPO / "tutorials" / "T005_isoform_selectivity"
S1 = "S1_naive_lid_equals_pocket_ca_shift"
VERDICTS = {
    S1: "refuted",
    "S2_lid_loop_sidechain_displacement": "agrees",
    "S3_gatekeeper_in_vs_out_chi2_split": "agrees",
    "S4_selective_complexes_follow_gatekeeper_rule": "agrees",
    "E1_mirror_pair_sign_test": "agrees",
    "E2_mirror_pair_mean_shift": "agrees",
    "C1_fluorine_potency_gain": "agrees",
    "C2_subseries_variance_pool_check": "refuted",
    "C3_within_subseries_pec50_pooled_sd": "agrees",
    "C4_logp_vs_size_hit_enrichment": "agrees",
    "A1_cell_assay_exceeds_protein_assay": "agrees",
    "KA1_coordinate_translation_shift_KNOWN_ANSWER": "agrees",
    "KA2_sar_pec50_copy_spearman_KNOWN_ANSWER": "agrees",
    "KA3_heavy_atom_self_diff_KNOWN_ANSWER": "agrees",
    "CTL1_shuffled_pec50_spearman_CONTROL": "agrees",
    "CTL2_random_score_roc_auc_CONTROL": "agrees",
}
# What would point at a real entry: a database, the number of an assay in it, a DOI, or a PDB id, which is a digit and
# three more characters.
REAL_ENTRY = r"chembl|pubchem|uniprot|\baid ?\d|\bdoi\b|\b10\.\d{4}|\b[1-9](?=\d{0,2}[a-z])[a-z0-9]{3}\b"


def build(root: Path, lid_extra_shift: str = "1.8") -> Path:
    """Copy the tutorial to `root`, set how much further the lid moves than the pocket, and run the steps."""
    made = shutil.ignore_patterns("data", "results", "figures", "verdicts.jsonl", ".*", "__pycache__")
    shutil.copytree(T005, root, ignore=made)
    script = root / "scripts" / "make_data.py"
    text = script.read_text(encoding="utf-8").replace("LID_EXTRA_SHIFT = 1.8", f"LID_EXTRA_SHIFT = {lid_extra_shift}")
    script.write_text(text, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, str(script)], env=env, check=True)
    assert relate.main([str(root)]) == belief.main([str(root)]) == 0
    dashboard.build(root)
    return root


def verdicts(root: Path) -> dict[str, str]:
    doc = json.loads((root / "results" / "claims.json").read_text(encoding="utf-8"))
    return {claim["id"]: claim["verdict"] for claim in doc["relationships"]}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build(tmp_path_factory.mktemp("t005") / T005.name)


def test_every_claim_gets_its_verdict(built: Path) -> None:
    assert verdicts(built) == VERDICTS


def test_only_the_result_that_rests_on_the_refuted_claim_gets_a_caveat(built: Path, tmp_path: Path) -> None:
    graph = belief.BeliefGraph.from_project(built)
    caveats = graph.caveats_on("rigid_homology_docking_shortlist")
    assert [(c["status"], c["recomputed_from"]) for c in caveats] == [("falsified", S1)]
    assert graph.caveats_on("isoform_selective_lead_triage") == []
    # The caveat comes from the data. If the lid moves no further than the pocket, S1 holds and there is no caveat.
    calm = build(tmp_path / T005.name, lid_extra_shift="0.0")
    assert verdicts(calm)[S1] == "agrees"
    assert belief.BeliefGraph.from_project(calm).caveats_on("rigid_homology_docking_shortlist") == []


def test_the_checks_have_nothing_to_say(built: Path) -> None:
    assert validate.validate(built)["problems"] == []
    assert scrutiny.audit(built)["warnings"] == []
    assert grading.main([str(built), "--origins"]) == 0


def test_the_dashboard_shows_every_claim_and_both_results(built: Path) -> None:
    page = (built / "results" / "dashboard.html").read_text(encoding="utf-8")
    names = [*VERDICTS, "rigid_homology_docking_shortlist", "isoform_selective_lead_triage", "made_up_enzyme"]
    assert [name for name in names if name not in page] == []


def test_the_readme_says_that_the_data_are_made_up_and_gives_the_verdicts() -> None:
    readme = (T005 / "README.md").read_text(encoding="utf-8")
    assert "Everything here is made up" in readme
    table = re.findall(r"^\| (\w+) \|.*\| (agrees|refuted)", readme, re.MULTILINE)
    assert table == [(name.split("_")[0], verdict) for name, verdict in VERDICTS.items()]


def test_the_notebook_is_valid_and_stores_no_output() -> None:
    notebook = json.loads((T005 / "tutorial.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert not any(cell.get("outputs") or cell.get("execution_count") for cell in notebook["cells"])


def test_every_row_says_that_it_is_made_up(built: Path) -> None:
    for table in (built / "data").glob("*.csv"):
        rows = table.read_text(encoding="utf-8").splitlines()[1:]
        assert rows and all(row.startswith("made-up-") for row in rows), table


def test_nothing_points_at_a_real_entry(built: Path) -> None:
    # Not in what the checker writes: that has digests, and four characters of a digest can look like a PDB id.
    for path in [p for p in built.rglob("*") if p.is_file() and p.parent.name != "results" and p.suffix != ".jsonl"]:
        assert re.findall(REAL_ENTRY, path.read_text(encoding="utf-8"), re.IGNORECASE) == [], path
