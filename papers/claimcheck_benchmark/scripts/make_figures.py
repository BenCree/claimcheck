#!/usr/bin/env python3
"""Render Nature-styled benchmark and structure figures (183 mm, 300 dpi) for claimcheck_benchmark."""
from __future__ import annotations

import csv
import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parents[1]
REPO = BENCH_DIR.parents[1]
FIG_DIR = BENCH_DIR / "figures"
DATA_DIR = BENCH_DIR / "data"
TUT_DATA = REPO / "tutorials" / "data"
CLAIMS_JSON = BENCH_DIR / "results" / "claims.json"

BLUE = "#1f5aa6"
VERMILION = "#c0392b"
TEAL = "#0b6e4f"
GREY = "#5c6773"
MM = 1.0 / 25.4


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="both", which="major", labelsize=6.5, width=0.6, length=3.0)
    ax.tick_params(axis="both", which="minor", bottom=False, left=False)
    ax.grid(False)


def _panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.16,
        1.05,
        letter,
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _load_claims() -> dict[str, dict]:
    doc = json.loads(CLAIMS_JSON.read_text(encoding="utf-8"))
    return {str(r["id"]): r for r in doc["relationships"]}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def draw_f2_calibration_and_multiplicity(by_id: dict[str, dict]) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(183.0 * MM, 74.0 * MM), dpi=300)
    fig.subplots_adjust(wspace=0.34, left=0.10, right=0.98, bottom=0.22, top=0.90)

    # Panel a: Multiplicity null_screen family (4 null claims) vs planted signal
    mult_ids = [
        ("BM_MULT_N1_null_family_feature_1", "Null 1"),
        ("BM_MULT_N2_null_family_feature_2", "Null 2"),
        ("BM_MULT_N3_null_family_feature_3", "Null 3"),
        ("BM_MULT_N4_null_family_feature_4", "Null 4"),
        ("BM_MULT_SIG_P1_planted_signal_rank_recovery", "Signal"),
    ]
    ax1.axhline(0.0, color=GREY, lw=0.55, ls="--")
    for idx, (cid, _) in enumerate(mult_ids):
        r = by_id[cid]
        est = float(r["estimate"])
        lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
        is_sig = idx == 4
        col = TEAL if is_sig else BLUE
        marker = "s" if is_sig else "o"
        lbl_key = "Planted signal" if is_sig else ("Null family (maxT)" if idx == 0 else None)
        ax1.errorbar(
            [idx],
            [est],
            yerr=[[est - lo], [hi - est]],
            fmt=marker,
            color=col,
            ms=4.5,
            lw=0.8,
            capsize=2.5,
            capthick=0.7,
            label=lbl_key,
        )
    ax1.set_xticks(range(len(mult_ids)))
    ax1.set_xticklabels([m[1] for m in mult_ids], rotation=22, ha="right")
    ax1.set_ylabel("Spearman correlation (1)", fontsize=7.0)
    ax1.set_xlabel("Hypothesis index (1)", fontsize=7.0)
    ax1.set_ylim(-0.55, 1.05)
    ax1.legend(frameon=False, fontsize=6.0, loc="upper left")
    _clean_ax(ax1)
    _panel_label(ax1, "a")

    # Panel b: Binary retrieval estimators (F1, precision, recall, oracle, random)
    ret_ids = [
        ("BM_RET_F1_P1_shortlist_f1_with_confusion_counts", "F1", BLUE, "o"),
        ("BM_RET_PREC_P2_shortlist_precision", "Precision", BLUE, "o"),
        ("BM_RET_REC_P3_shortlist_recall", "Recall", BLUE, "o"),
        ("BM_RET_KA1_perfect_oracle_f1_KNOWN_ANSWER", "Oracle F1", TEAL, "s"),
        ("BM_RET_RC1_random_shortlist_f1_CONTROL", "Random F1", VERMILION, "^"),
    ]
    seen_lbls: set[str] = set()
    for idx, (cid, _, col, mk) in enumerate(ret_ids):
        r = by_id[cid]
        est = float(r["estimate"])
        lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
        grp_lbl = (
            "Shortlist retrieval"
            if col == BLUE
            else ("Known-answer oracle" if col == TEAL else "Random control")
        )
        key_arg = grp_lbl if grp_lbl not in seen_lbls else None
        seen_lbls.add(grp_lbl)
        ax2.errorbar(
            [idx],
            [est],
            yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
            fmt=mk,
            color=col,
            ms=4.5,
            lw=0.8,
            capsize=2.5,
            capthick=0.7,
            label=key_arg,
        )
    ax2.set_xticks(range(len(ret_ids)))
    ax2.set_xticklabels([m[1] for m in ret_ids], rotation=22, ha="right")
    ax2.set_ylabel("Retrieval metric (1)", fontsize=7.0)
    ax2.set_xlabel("Estimator and control (1)", fontsize=7.0)
    ax2.set_ylim(-0.05, 1.08)
    ax2.legend(frameon=False, fontsize=6.0, loc="lower left")
    _clean_ax(ax2)
    _panel_label(ax2, "b")

    out = FIG_DIR / "F2_calibration_and_multiplicity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    out.with_suffix(".commentary.md").write_text(
        "# Figure commentary: Family-wise multiplicity calibration and binary retrieval confusion estimators\n\n"
        "Panel a plots Spearman rank correlations across 40 independent clusters (`data/multiplicity_family.csv`): "
        "blue circles show the four `null_screen` family descriptors adjusted jointly by Westfall-Young `maxT` and Holm "
        "step-down (`2,000` cluster permutations; dashed line marks zero correlation), and the teal square shows the "
        "planted monotone signal control; vertical bars represent 95% cluster-bootstrap intervals. "
        "Panel b plots binary retrieval metrics across 60 compounds (`data/retrieval_shortlist.csv`): blue circles "
        "show shortlist `f1`, `precision`, and `recall`, the teal square shows the self-truth oracle known answer, "
        "and the vermilion triangle shows the seeded random 15-compound shortlist control; vertical bars represent "
        "95% bootstrap intervals over compounds.\n",
        encoding="utf-8",
    )


def draw_f3_conformance_and_provenance(by_id: dict[str, dict]) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(183.0 * MM, 74.0 * MM), dpi=300)
    fig.subplots_adjust(wspace=0.34, left=0.10, right=0.98, bottom=0.24, top=0.90)

    left_items = [
        ("BM_STDLIB_P1_core_modules_run_without_third_party_imports", "Stdlib core", BLUE, "o"),
        ("BM_CAL_P1_three_valued_interval_calibration_accuracy", "3-verdict cal", BLUE, "o"),
        ("BM_PSDI_P1_plain_dcat_25_shacl_violations_resolved", "PSDI SHACL", TEAL, "s"),
        ("BM_CONF_P1_published_formats_validate_and_read_back", "Readback", TEAL, "s"),
        ("BM_CONF_K1_malformed_metadata_twins_refused_KNOWN_ANSWER", "Bad accepted", VERMILION, "^"),
    ]
    seen_l: set[str] = set()
    for idx, (cid, _, col, mk) in enumerate(left_items):
        r = by_id[cid]
        est, lo, hi = float(r["estimate"]), float(r["ci_lo"]), float(r["ci_hi"])
        gl = "Core & calibration" if col == BLUE else ("Metadata & PSDI" if col == TEAL else "Malformed accepted")
        lbl = gl if gl not in seen_l else None
        seen_l.add(gl)
        ax1.errorbar(
            [idx],
            [est],
            yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
            fmt=mk,
            color=col,
            ms=4.5,
            lw=0.8,
            capsize=2.5,
            capthick=0.7,
            label=lbl,
        )
    ax1.axhline(0.5, color=GREY, lw=0.55, ls="--")
    ax1.set_xticks(range(len(left_items)))
    ax1.set_xticklabels([x[1] for x in left_items], rotation=22, ha="right")
    ax1.set_ylabel("Observed proportion (1)", fontsize=7.0)
    ax1.set_xlabel("Core and metadata suite (1)", fontsize=7.0)
    ax1.set_ylim(-0.05, 1.08)
    ax1.legend(frameon=False, fontsize=5.8, loc="center left")
    _clean_ax(ax1)
    _panel_label(ax1, "a")

    right_items = [
        ("BM_PROV_K1_planted_provenance_and_scrutiny_defects_detected_KNOWN_ANSWER", "Planted caught", TEAL, "s"),
        ("BM_PROV_R1_clean_provenance_and_default_dashboards_pass_CONTROL", "Clean false flag", VERMILION, "^"),
        ("BM_CAL_RC1_permuted_verdict_labels_CONTROL", "Permuted match", GREY, "o"),
    ]
    for idx, (cid, name, col, mk) in enumerate(right_items):
        r = by_id[cid]
        est, lo, hi = float(r["estimate"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax2.errorbar(
            [idx],
            [est],
            yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
            fmt=mk,
            color=col,
            ms=4.8,
            lw=0.8,
            capsize=2.5,
            capthick=0.7,
            label=name,
        )
    ax2.axhline(0.5, color=GREY, lw=0.55, ls="--")
    ax2.set_xticks(range(len(right_items)))
    ax2.set_xticklabels([x[1] for x in right_items], rotation=18, ha="right")
    ax2.set_ylabel("Observed proportion (1)", fontsize=7.0)
    ax2.set_xlabel("Provenance and control suite (1)", fontsize=7.0)
    ax2.set_ylim(-0.05, 1.08)
    ax2.legend(frameon=False, fontsize=5.8, loc="center right")
    _clean_ax(ax2)
    _panel_label(ax2, "b")

    out = FIG_DIR / "F3_conformance_and_provenance.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    out.with_suffix(".commentary.md").write_text(
        "# Figure commentary: Stdlib core, PSDI-SHACL conformance, and Snakemake provenance verification\n\n"
        "Panel a plots binomial proportions and exact 95% Clopper-Pearson intervals across stdlib-only core "
        "execution (`14` modules), three-valued interval calibration (`12` scenarios), resolution of all `25` "
        "PSDI-SHACL violations found on plain DCAT, published format readback (`8` checks), and malformed metadata "
        "twin acceptance (`0` of `8` accepted); dashed line marks `0.5`. "
        "Panel b plots two-sided Snakemake provenance, `validate`, `scrutiny`, and default `dashboard.html` checks: "
        "`10` of `10` planted provenance and scrutiny defects detected (teal square), `0` of `8` false flags across "
        "clean workflows and dashboards (vermilion triangle), and permuted calibration verdict matches (grey circle).\n",
        encoding="utf-8",
    )


def draw_f4_cryptochrome_selectivity() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(183.0 * MM, 76.0 * MM), dpi=300)
    fig.subplots_adjust(wspace=0.34, left=0.10, right=0.98, bottom=0.22, top=0.90)

    sites = _read_csv(DATA_DIR / "cry_sites.csv")
    p_x = [float(r["ca_displacement_angstrom"]) for r in sites if int(r["is_lid_loop"]) == 0]
    p_y = [float(r["sidechain_rmsd_angstrom"]) for r in sites if int(r["is_lid_loop"]) == 0]
    l_x = [float(r["ca_displacement_angstrom"]) for r in sites if int(r["is_lid_loop"]) == 1]
    l_y = [float(r["sidechain_rmsd_angstrom"]) for r in sites if int(r["is_lid_loop"]) == 1]

    ax1.scatter(p_x, p_y, s=22, color=BLUE, marker="o", alpha=0.88, label="FAD pocket (17 sites)")
    ax1.scatter(l_x, l_y, s=26, color=VERMILION, marker="^", alpha=0.92, label="FFQQFFHC lid (8 sites)")
    ax1.set_xlabel("C-alpha displacement (Å)", fontsize=7.0)
    ax1.set_ylabel("Side-chain RMSD (Å)", fontsize=7.0)
    ax1.set_xlim(0.15, 4.0)
    ax1.set_ylim(0.0, 11.2)
    ax1.legend(frameon=False, fontsize=6.0, loc="upper left")
    _clean_ax(ax1)
    _panel_label(ax1, "a")

    pdbs = _read_csv(DATA_DIR / "cry_selective_pdbs.csv")
    ax2.axhline(0.0, color=GREY, lw=0.55, ls="--")
    seen_sel: set[str] = set()
    for idx, r in enumerate(pdbs):
        cls = r["selectivity_class"]
        val = float(r["mean_chi2_deg"])
        is_c1 = cls == "CRY1-selective"
        col = BLUE if is_c1 else VERMILION
        mk = "o" if is_c1 else "s"
        lbl = cls if cls not in seen_sel else None
        seen_sel.add(cls)
        ax2.scatter([idx], [val], s=28, color=col, marker=mk, label=lbl)
    ax2.set_xticks(range(len(pdbs)))
    ax2.set_xticklabels([r["pdb_id"] for r in pdbs], rotation=30, ha="right")
    ax2.set_xlabel("Co-crystal PDB structure (1)", fontsize=7.0)
    ax2.set_ylabel("Trp W399/W417 chi2 (deg)", fontsize=7.0)
    ax2.set_ylim(-135.0, 115.0)
    ax2.legend(frameon=False, fontsize=6.0, loc="lower right")
    _clean_ax(ax2)
    _panel_label(ax2, "b")

    out = FIG_DIR / "F4_cryptochrome_selectivity_and_belief.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    out.with_suffix(".commentary.md").write_text(
        "# Figure commentary: Mammalian CRY1 versus CRY2 lid-loop displacement and selective Trp chi2 partition\n\n"
        "Panel a plots heavy-atom side-chain RMSD (`Å`) against C-alpha displacement (`Å`) across `25` aligned "
        "residues comparing superposed apo mouse CRY1 (`7D0M`) and CRY2 (`7D0N`): blue circles denote the `17` "
        "primary FAD-pocket sites and vermilion triangles denote the `8` sequence-identical `FFQQFFHC` lid-loop "
        "sites (`data/cry_sites.csv`); no error bars on single residue pairs. "
        "Panel b plots chain-mean Trp `W399`/`W417` `chi2` dihedral angles (`deg`) across all `9` isoform-selective "
        "co-crystal PDB structures (`data/cry_selective_pdbs.csv`): blue circles denote `CRY1-selective` complexes "
        "(`6KX6` KL101, `6LUE` KL201, `7D19` TH129, `7D1C` TH303, all `< 0 deg`) and vermilion squares denote "
        "`CRY2-selective` complexes (`6KX7`, `6KX8`, `7EJ9` TH301, `7V8Y` SHP1703, `7V8Z` SHP656, all `> 0 deg`); "
        "dashed line marks `0 deg`.\n",
        encoding="utf-8",
    )


def draw_f5_top10_ligands_and_3d_sidechains() -> None:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Draw import rdMolDraw2D

    sar_raw = [r for r in _read_csv(TUT_DATA / "cryptochrome_chembl4257306_sar.csv") if r["standard_relation"].strip() == "="]
    # Deduplicate by molecule_chembl_id keeping highest pEC50, then take top 10
    best_by_id: dict[str, dict[str, str]] = {}
    for r in sar_raw:
        cid = r["molecule_chembl_id"].strip()
        if cid not in best_by_id or float(r["pec50"]) > float(best_by_id[cid]["pec50"]):
            best_by_id[cid] = r
    top10 = sorted(best_by_id.values(), key=lambda r: (-float(r["pec50"]), r["molecule_chembl_id"]))[:10]

    cell_w, cell_h = 430, 320
    top_grid = Image.new("RGB", (5 * cell_w, 2 * cell_h), (255, 255, 255))
    for idx, rec in enumerate(top10):
        mol = Chem.MolFromSmiles(rec["canonical_smiles"].strip())
        if mol is None:
            raise RuntimeError(f"Invalid SMILES for {rec['molecule_chembl_id']}")
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DCairo(cell_w, cell_h)
        opts = drawer.drawOptions()
        opts.bondLineWidth = 2.0
        opts.padding = 0.09
        opts.legendFontSize = 22
        leg = f"{rec['molecule_chembl_id']} (pEC50 {float(rec['pec50']):.2f})"
        drawer.DrawMolecule(mol, legend=leg)
        drawer.FinishDrawing()
        tile = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")
        r_i, c_i = divmod(idx, 5)
        top_grid.paste(tile, (c_i * cell_w, r_i * cell_h))

    # Bottom strip: 25-residue CRY1 (7D0M) vs CRY2 (7D0N) pocket & lid side-chain RMSD profile
    sites_full = _read_csv(TUT_DATA / "cryptochrome_pocket_vs_lid_7d0m_7d0n.csv")
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(183.0 * MM, 56.0 * MM), dpi=300)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.33, top=0.90)
    xs = list(range(len(sites_full)))
    sc_vals = [float(r["sidechain_rmsd_angstrom"]) for r in sites_full]
    ca_vals = [float(r["ca_displacement_angstrom"]) for r in sites_full]
    cols = [VERMILION if int(r["is_lid_loop"]) == 1 else BLUE for r in sites_full]
    for i, (xv, sv, cv, col) in enumerate(zip(xs, sc_vals, ca_vals, cols, strict=True)):
        lbl_s = (
            "Pocket side-chain RMSD"
            if i == 0
            else ("Lid-loop side-chain RMSD" if i == 17 else None)
        )
        ax.bar(xv - 0.16, sv, width=0.32, color=col, alpha=0.86, label=lbl_s)
        lbl_c = "C-alpha shift" if i == 0 else None
        ax.bar(xv + 0.16, cv, width=0.32, color=GREY, alpha=0.72, label=lbl_c)
    labels = [f"{r['human_isoform1_q16526']}/{r['human_isoform2_q49an0']}" for r in sites_full]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=5.4)
    ax.set_ylabel("3D shift 7D0M vs 7D0N (Å)", fontsize=6.8)
    ax.set_xlabel("Aligned CRY1 / CRY2 pocket and lid residue pair (1)", fontsize=6.8)
    ax.legend(frameon=False, fontsize=5.8, loc="upper left", ncol=3)
    _clean_ax(ax)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    bot_img = Image.open(buf).convert("RGB")
    bot_resized = bot_img.resize(
        (top_grid.width, int(round(bot_img.height * (top_grid.width / bot_img.width)))),
        Image.Resampling.LANCZOS,
    )

    pad = 42
    combined = Image.new("RGB", (top_grid.width, top_grid.height + bot_resized.height + 2 * pad), (255, 255, 255))
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 4), "a", fill=(0, 0, 0), font=font)
    combined.paste(top_grid, (0, pad))
    draw.text((12, pad + top_grid.height + 4), "b", fill=(0, 0, 0), font=font)
    combined.paste(bot_resized, (0, 2 * pad + top_grid.height))

    out = FIG_DIR / "F5_cryptochrome_ligands_and_lid_geometry.png"
    combined.save(out, format="PNG", dpi=(300, 300))
    top_ids = ", ".join(f"{r['molecule_chembl_id']} ({float(r['pec50']):.2f})" for r in top10)
    out.with_suffix(".commentary.md").write_text(
        "# Figure commentary: Top 10 ChEMBL4257306 carbazole molecules and 3D CRY1/CRY2 pocket-lid side-chain differences\n\n"
        f"Panel a displays two-dimensional RDKit chemical structures of the top `10` compounds in the ChEMBL4257306 "
        f"carbazole circadian period cohort ranked by `pEC50` (`{top_ids}`), highlighting `3,6`-difluorocarbazole cores "
        "and cyclic sulfonamide or sultam headgroups. "
        "Panel b displays residue-by-residue three-dimensional heavy-atom side-chain RMSD (blue bars for `17` FAD-pocket "
        "residues including `I392/V411` and `W399/W418`; vermilion bars for `8` `FFQQFFHC` lid-loop residues `F405/F424` "
        "through `C412/C431`) alongside backbone C-alpha displacement (grey bars) between superposed apo CRY1 (`7D0M`) "
        "and apo CRY2 (`7D0N`). No error bars apply to single crystal structure pairs.\n",
        encoding="utf-8",
    )


def main() -> int:
    by_id = _load_claims()
    draw_f2_calibration_and_multiplicity(by_id)
    draw_f3_conformance_and_provenance(by_id)
    draw_f4_cryptochrome_selectivity()
    draw_f5_top10_ligands_and_3d_sidechains()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
