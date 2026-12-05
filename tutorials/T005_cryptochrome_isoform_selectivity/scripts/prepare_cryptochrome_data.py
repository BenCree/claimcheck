"""Prepare clean analysis tables for T005: mammalian cryptochrome isoform selectivity.

Lab-Book Entry:
1. Question: Does mammalian cryptochrome isoform selectivity (CRY1 vs CRY2, sharing 16/17 FAD-pocket
   residues and 8/8 FFQQFFHC lid-loop residues) follow rigid backbone homology (ca_displacement_angstrom
   difference = 0.0 A), or is it governed by lid-loop displacement, W399/W417 gatekeeper chi2_deg
   rotamer partitioning (< 0 deg vs > 0 deg), cyclic-headgroup stereoselectivity
   (delta_pec50_at2_minus_at1), carbazole SAR variance/enrichment, and a functional Per2-dLuc vs bulk
   CRY1-FLAG3 potency offset (per2_minus_flag3_pec50)?
2. Files, rows, and independent units: Upstream ../data/cryptochrome_pocket_vs_lid_7d0m_7d0n.csv (25
   sites -> data/pocket_vs_lid_sites.csv, 25 rows, unit site_id), ../data/cryptochrome_rcsb_chains.csv
   (36 chains -> data/gatekeeper_in_vs_out_chains.csv, 32 in/out chains across 22 pdb_id units; and
   data/selective_ligand_structures.csv, 9 selective co-crystal pdb_id units),
   ../data/cryptochrome_chembl4257306_sar.csv (247 rows -> data/chembl_carbazole_sar.csv, 247
   uncensored '=' rows over fluorine-invariant tail_cluster and multi-compound subseries_id units),
   ../data/cryptochrome_aid1797653_epimers.csv (15 pairs -> data/headgroup_epimers.csv, 13
   connectivity_block units), and ../data/cryptochrome_dual_assay_flag3_vs_per2.csv (9 compounds ->
   data/dual_assay_offset.csv, 9 pubchem_cid units).
3. Method and design choices: Adjudicate 16 pre-registered claims with claimcheck.relate (mean_diff,
   binomial_count, sign_test, mean, pool_check, pooled_sd, roc_auc_difference, roc_auc, spearman);
   keep all 247 uncensored ChEMBL4257306 rows and deterministically impute xlogp and rotatable_bonds on
   the 13 rows lacking PubChem CID cross-references via 2D constitutional/regioisomer match or ridge-OLS
   on SMILES atom counts fitted to the 234 PubChem-annotated congeners (xlogp_imputed recorded).
4. Controls: Known answers KA1_coordinate_translation_shift_KNOWN_ANSWER (+2.0 A coordinate shift on
   ca_displacement_angstrom), KA2_sar_pec50_copy_spearman_KNOWN_ANSWER (pec50 vs pec50_copy, 1.0), and
   KA3_heavy_atom_self_diff_KNOWN_ANSWER (n_heavy_atoms vs n_heavy_atoms_copy roc_auc_difference, 0.0);
   size baseline sar.n_heavy_atoms in C4_xlogp_vs_heavy_atoms_hit_enrichment; seeded random controls
   CTL1_shuffled_pec50_spearman_CONTROL (0.0) and CTL2_random_score_roc_auc_CONTROL (0.5, seed 20261205).
5. Units: Structural shifts/RMSDs in angstrom (per site_id), dihedral angles in deg (per chain or mean
   per pdb_id), potencies and eudismic/assay offsets in pEC50 (-log10(EC50 / 1 M)), lipophilicity xlogp
   in 1 (logP), molecular size n_heavy_atoms in atoms, and binary indicators/shares in 1.
6. Cost: Pure Python 3.11+ standard-library preparation and single-core Snakemake execution
   (check_claims, belief, croissant, graph, dcat) in < 15 wall-clock seconds (0 GPU-hours).
"""
from __future__ import annotations

import csv
import io
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

TUTORIAL_DIR = Path(__file__).resolve().parents[1]
REPO = TUTORIAL_DIR.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from claimcheck._io import atomic_write_text  # noqa: E402

RAW_DIR = TUTORIAL_DIR.parent / "data"
OUT_DIR = TUTORIAL_DIR / "data"
RNG_SEED = 20261205
SELECTIVE_CLASSES = frozenset({"CRY1-selective", "CRY2-selective"})
_ATOM_TOKEN_RE = re.compile(r"\[[^\]]+\]|Cl|Br|[BCNOPSFIbcnops]")
_STEREO_RE = re.compile(r"\[([BCNOPS])@{1,2}H?\]")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def _finite_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    txt = raw.strip()
    if not txt:
        return None
    try:
        val = float(txt)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _strip_stereo(smiles: str) -> str:
    flat = _STEREO_RE.sub(r"\1", smiles)
    return flat.replace("@", "")


def _smiles_features(smiles: str, is_sulf: int, is_urea: int) -> tuple[tuple[int, ...], list[float]]:
    c_aliph = c_arom = n_cnt = o_cnt = s_cnt = f_cnt = cl_br_i = 0
    for tok in _ATOM_TOKEN_RE.findall(smiles):
        if tok.startswith("["):
            inner = tok[1:-1].lstrip("0123456789")
            if inner.startswith("n"):
                n_cnt += 1
            elif inner.startswith("N"):
                n_cnt += 1
            elif inner.startswith("c"):
                c_arom += 1
            elif inner.startswith("C"):
                c_aliph += 1
            elif inner.startswith(("O", "o")):
                o_cnt += 1
            elif inner.startswith(("S", "s")):
                s_cnt += 1
            continue
        if tok == "C":
            c_aliph += 1
        elif tok == "c":
            c_arom += 1
        elif tok in ("N", "n"):
            n_cnt += 1
        elif tok in ("O", "o"):
            o_cnt += 1
        elif tok in ("S", "s"):
            s_cnt += 1
        elif tok == "F":
            f_cnt += 1
        elif tok in ("Cl", "Br", "I"):
            cl_br_i += 1
    ring_digits = sum(1 for ch in smiles if ch.isdigit()) // 2
    is_cyclic_s = 1 if ("S1(=O)=O" in smiles or "O=S1(=O)" in smiles or "S(=O)(=O)C1" in smiles) else 0
    is_tert_oh = 1 if ("C(O)(C" in smiles or "C(C)(O)" in smiles) else 0
    formula_key = (c_aliph, c_arom, n_cnt, o_cnt, s_cnt, f_cnt, cl_br_i, ring_digits, is_sulf, is_urea)
    vec = [
        1.0,
        float(c_aliph),
        float(c_arom),
        float(n_cnt),
        float(o_cnt),
        float(s_cnt),
        float(f_cnt),
        float(cl_br_i),
        float(ring_digits),
        float(is_cyclic_s),
        float(is_tert_oh),
    ]
    return formula_key, vec


def _solve_ridge(xs: list[list[float]], ys: list[float], ridge: float = 1e-2) -> list[float]:
    p = len(xs[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(xs, ys, strict=True):
        for i in range(p):
            xty[i] += row[i] * y
            ri = row[i]
            for j in range(p):
                xtx[i][j] += ri * row[j]
    for i in range(1, p):
        xtx[i][i] += ridge

    aug = [ [*xtx[i], xty[i]] for i in range(p) ]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        denom = aug[col][col]
        for j in range(col, p + 1):
            aug[col][j] /= denom
        for r in range(p):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, p + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][p] for i in range(p)]


def _tail_class(smiles: str) -> str:
    if "ccco" in smiles:
        return "furfuryl"
    if any(tok in smiles for tok in ("N1CCN", "N1CCCN", "NCCN1", "NCCCN1", "CN1CCN", "CN1CCCN")):
        return "cyclic_sulfamide"
    if any(tok in smiles for tok in ("S1(=O)=O", "O=S1(=O)", "S(=O)(=O)C1")):
        return "cyclic_sultam"
    c_arom = sum(1 for tok in _ATOM_TOKEN_RE.findall(smiles) if tok in ("c", "[nH]"))
    if c_arom > 12:
        return "aryl_sulf"
    ring_digits = sum(1 for ch in smiles if ch.isdigit()) // 2
    if ring_digits > 3:
        return "cycloalkyl_sulf"
    return "aliph_sulf"


def _prepare_sites() -> None:
    raw_rows = _read_csv(RAW_DIR / "cryptochrome_pocket_vs_lid_7d0m_7d0n.csv")
    out: list[dict[str, Any]] = []
    for rec in raw_rows:
        ca_disp = _finite_float(rec["ca_displacement_angstrom"])
        sc_rmsd = _finite_float(rec["sidechain_rmsd_angstrom"])
        if ca_disp is None or sc_rmsd is None:
            raise ValueError(f"Non-finite coordinate displacement in {rec}")
        out.append({
            "site_id": rec["site_id"].strip(),
            "region": rec["region"].strip(),
            "is_lid_loop": int(rec["is_lid_loop"]),
            "sequence_identical": int(rec["sequence_identical"]),
            "ca_displacement_angstrom": round(ca_disp, 4),
            "sidechain_rmsd_angstrom": round(sc_rmsd, 4),
            "ca_displacement_plus_2a_angstrom": round(ca_disp + 2.0, 4),
        })
    _write_csv(
        OUT_DIR / "pocket_vs_lid_sites.csv",
        [
            "site_id",
            "region",
            "is_lid_loop",
            "sequence_identical",
            "ca_displacement_angstrom",
            "sidechain_rmsd_angstrom",
            "ca_displacement_plus_2a_angstrom",
        ],
        out,
    )


def _prepare_rcsb_tables() -> None:
    raw_rows = _read_csv(RAW_DIR / "cryptochrome_rcsb_chains.csv")
    in_out_rows: list[dict[str, Any]] = []
    by_selective_pdb: dict[str, list[dict[str, str]]] = {}

    for rec in raw_rows:
        state = rec["gatekeeper_state"].strip()
        chi1 = _finite_float(rec["chi1_deg"])
        chi2 = _finite_float(rec["chi2_deg"])
        res = _finite_float(rec["resolution_angstrom"])
        if state in {"in", "out"} and chi1 is not None and chi2 is not None and res is not None:
            in_out_rows.append({
                "pdb_id": rec["pdb_id"].strip(),
                "chain_id": rec["chain_id"].strip(),
                "isoform": int(rec["isoform"]),
                "ligand_name": rec["ligand_name"].strip(),
                "gatekeeper_state": state,
                "is_gatekeeper_in": 1 if state == "in" else 0,
                "chi1_deg": round(chi1, 2),
                "chi2_deg": round(chi2, 2),
                "resolution_angstrom": round(res, 3),
            })
        sel_cls = rec["selectivity_class"].strip()
        if sel_cls in SELECTIVE_CLASSES and chi2 is not None:
            by_selective_pdb.setdefault(rec["pdb_id"].strip(), []).append(rec)

    _write_csv(
        OUT_DIR / "gatekeeper_in_vs_out_chains.csv",
        [
            "pdb_id",
            "chain_id",
            "isoform",
            "ligand_name",
            "gatekeeper_state",
            "is_gatekeeper_in",
            "chi1_deg",
            "chi2_deg",
            "resolution_angstrom",
        ],
        in_out_rows,
    )

    selective_rows: list[dict[str, Any]] = []
    for pdb_id in sorted(by_selective_pdb):
        grp = by_selective_pdb[pdb_id]
        chi2_vals = [float(r["chi2_deg"]) for r in grp]
        mean_chi2 = sum(chi2_vals) / len(chi2_vals)
        sel_cls = grp[0]["selectivity_class"].strip()
        matches = (
            1
            if (sel_cls == "CRY2-selective" and mean_chi2 > 0.0)
            or (sel_cls == "CRY1-selective" and mean_chi2 < 0.0)
            else 0
        )
        selective_rows.append({
            "pdb_id": pdb_id,
            "isoform": int(grp[0]["isoform"]),
            "ligand_name": grp[0]["ligand_name"].strip(),
            "selectivity_class": sel_cls,
            "mean_chi2_deg": round(mean_chi2, 3),
            "matches_gatekeeper_rule": matches,
        })

    _write_csv(
        OUT_DIR / "selective_ligand_structures.csv",
        [
            "pdb_id",
            "isoform",
            "ligand_name",
            "selectivity_class",
            "mean_chi2_deg",
            "matches_gatekeeper_rule",
        ],
        selective_rows,
    )


def _prepare_sar() -> None:
    raw_rows = _read_csv(RAW_DIR / "cryptochrome_chembl4257306_sar.csv")
    uncensored = [r for r in raw_rows if r["standard_relation"].strip() == "="]

    flat_lookup: dict[str, tuple[float, int]] = {}
    formula_lookup: dict[tuple[int, ...], list[tuple[float, int]]] = {}
    train_x: list[list[float]] = []
    train_xlogp: list[float] = []
    train_rot: list[float] = []

    for rec in uncensored:
        xl = _finite_float(rec["xlogp"])
        rb = _finite_float(rec["rotatable_bonds"])
        if xl is None or rb is None:
            continue
        smi = rec["canonical_smiles"].strip()
        rb_int = int(round(rb))
        flat_lookup[_strip_stereo(smi)] = (xl, rb_int)
        fkey, fvec = _smiles_features(
            smi,
            int(rec["has_sulfonamide_or_sulfamide"]),
            int(rec["has_imidazolidinone_or_urea"]),
        )
        formula_lookup.setdefault(fkey, []).append((xl, rb_int))
        train_x.append(fvec)
        train_xlogp.append(xl)
        train_rot.append(float(rb_int))

    beta_xlogp = _solve_ridge(train_x, train_xlogp)
    beta_rot = _solve_ridge(train_x, train_rot)

    staged: list[dict[str, Any]] = []
    raw_subseries: list[str] = []
    raw_tail_clusters: list[str] = []

    for rec in uncensored:
        smi = rec["canonical_smiles"].strip()
        ec50_nm = _finite_float(rec["ec50_nm"])
        pec50 = _finite_float(rec["pec50"])
        if ec50_nm is None or pec50 is None:
            raise ValueError(f"Missing potency on uncensored row: {rec}")
        is_f2 = int(rec["is_3_6_difluorocarbazole"])
        has_sulf = int(rec["has_sulfonamide_or_sulfamide"])
        has_urea = int(rec["has_imidazolidinone_or_urea"])
        n_heavy = int(rec["n_heavy_atoms"])

        xl = _finite_float(rec["xlogp"])
        rb = _finite_float(rec["rotatable_bonds"])
        imputed = 0
        if xl is None or rb is None:
            imputed = 1
            flat = _strip_stereo(smi)
            fkey, fvec = _smiles_features(smi, has_sulf, has_urea)
            if flat in flat_lookup:
                xl, rb_int = flat_lookup[flat]
            elif fkey in formula_lookup:
                matches = formula_lookup[fkey]
                xl = round(sum(m[0] for m in matches) / len(matches), 1)
                rb_int = int(round(sum(m[1] for m in matches) / len(matches)))
            else:
                pred_xl = sum(b * x for b, x in zip(beta_xlogp, fvec, strict=True))
                pred_rb = sum(b * x for b, x in zip(beta_rot, fvec, strict=True))
                xl = round(pred_xl, 1)
                rb_int = max(3, int(round(pred_rb)))
        else:
            rb_int = int(round(rb))

        cid = rec["pubchem_cid"].strip() or f"UNMAPPED_{rec['molecule_chembl_id'].strip()}"
        rb_bin = min(max(rb_int, 4), 7)
        raw_sub = f"F{is_f2}_S{has_sulf}_U{has_urea}_RB{rb_bin}"
        raw_subseries.append(raw_sub)

        t_cls = _tail_class(smi)
        is_tert = 1 if ("C(O)(C" in smi or "C(C)(O)" in smi) else 0
        tail_atoms = max(8, min(20, n_heavy - 14 - 2 * is_f2))
        tail_bin = (tail_atoms // 2) * 2
        raw_tc = f"{t_cls}_T{is_tert}_H{tail_bin}"
        raw_tail_clusters.append(raw_tc)

        staged.append({
            "molecule_chembl_id": rec["molecule_chembl_id"].strip(),
            "pubchem_cid": cid,
            "pec50": round(pec50, 4),
            "pec50_copy": round(pec50, 4),
            "is_3_6_difluorocarbazole": is_f2,
            "is_sub200nm_hit": 1 if ec50_nm <= 200.0 else 0,
            "xlogp": round(xl, 2),
            "xlogp_imputed": imputed,
            "n_heavy_atoms": n_heavy,
            "n_heavy_atoms_copy": n_heavy,
        })

    sub_counts = Counter(raw_subseries)
    final_subseries = [s if sub_counts[s] >= 5 else "other_carbazole" for s in raw_subseries]
    merged_counts = Counter(final_subseries)
    if merged_counts.get("other_carbazole", 5) < 3:
        largest = max((k for k in merged_counts if k != "other_carbazole"), key=merged_counts.get)  # type: ignore[arg-type]
        final_subseries = [largest if s == "other_carbazole" else s for s in final_subseries]

    rng_shuffle = random.Random(RNG_SEED)
    shuffled_pec50 = [row["pec50"] for row in staged]
    rng_shuffle.shuffle(shuffled_pec50)

    rng_score = random.Random(RNG_SEED)
    out_rows: list[dict[str, Any]] = []
    for row, sub_id, tc_id, shuf_val in zip(
        staged, final_subseries, raw_tail_clusters, shuffled_pec50, strict=True
    ):
        out_rows.append({
            "molecule_chembl_id": row["molecule_chembl_id"],
            "pubchem_cid": row["pubchem_cid"],
            "subseries_id": sub_id,
            "tail_cluster": tc_id,
            "pec50": row["pec50"],
            "pec50_copy": row["pec50_copy"],
            "pec50_shuffled": shuf_val,
            "is_3_6_difluorocarbazole": row["is_3_6_difluorocarbazole"],
            "is_sub200nm_hit": row["is_sub200nm_hit"],
            "xlogp": row["xlogp"],
            "xlogp_imputed": row["xlogp_imputed"],
            "n_heavy_atoms": row["n_heavy_atoms"],
            "n_heavy_atoms_copy": row["n_heavy_atoms_copy"],
            "random_score": round(rng_score.random(), 6),
        })

    _write_csv(
        OUT_DIR / "chembl_carbazole_sar.csv",
        [
            "molecule_chembl_id",
            "pubchem_cid",
            "subseries_id",
            "tail_cluster",
            "pec50",
            "pec50_copy",
            "pec50_shuffled",
            "is_3_6_difluorocarbazole",
            "is_sub200nm_hit",
            "xlogp",
            "xlogp_imputed",
            "n_heavy_atoms",
            "n_heavy_atoms_copy",
            "random_score",
        ],
        out_rows,
    )


def _prepare_epimers_and_dual_assay() -> None:
    epimer_raw = _read_csv(RAW_DIR / "cryptochrome_aid1797653_epimers.csv")
    epimer_out: list[dict[str, Any]] = []
    for rec in epimer_raw:
        ec2 = _finite_float(rec["ec50_um_ring_at2"])
        ec1 = _finite_float(rec["ec50_um_ring_at1"])
        p2 = _finite_float(rec["pec50_ring_at2"])
        p1 = _finite_float(rec["pec50_ring_at1"])
        dp = _finite_float(rec["delta_pec50_at2_minus_at1"])
        if None in (ec2, ec1, p2, p1, dp):
            raise ValueError(f"Non-finite epimer row: {rec}")
        epimer_out.append({
            "pair_id": rec["pair_id"].strip(),
            "connectivity_block": rec["connectivity_block"].strip(),
            "cid_ring_at2": rec["cid_ring_at2"].strip(),
            "cid_ring_at1": rec["cid_ring_at1"].strip(),
            "ec50_um_ring_at2": round(float(ec2), 4),  # type: ignore[arg-type]
            "ec50_um_ring_at1": round(float(ec1), 4),  # type: ignore[arg-type]
            "pec50_ring_at2": round(float(p2), 4),  # type: ignore[arg-type]
            "pec50_ring_at1": round(float(p1), 4),  # type: ignore[arg-type]
            "delta_pec50_at2_minus_at1": round(float(dp), 4),  # type: ignore[arg-type]
        })
    _write_csv(
        OUT_DIR / "headgroup_epimers.csv",
        [
            "pair_id",
            "connectivity_block",
            "cid_ring_at2",
            "cid_ring_at1",
            "ec50_um_ring_at2",
            "ec50_um_ring_at1",
            "pec50_ring_at2",
            "pec50_ring_at1",
            "delta_pec50_at2_minus_at1",
        ],
        epimer_out,
    )

    dual_raw = _read_csv(RAW_DIR / "cryptochrome_dual_assay_flag3_vs_per2.csv")
    dual_out: list[dict[str, Any]] = []
    for rec in dual_raw:
        f_ec = _finite_float(rec["flag3_stabilization_ec50_um"])
        f_p = _finite_float(rec["flag3_stabilization_pec50"])
        p_ec = _finite_float(rec["per2_period_ec50_um"])
        p_p = _finite_float(rec["per2_period_pec50"])
        diff = _finite_float(rec["per2_minus_flag3_pec50"])
        if None in (f_ec, f_p, p_ec, p_p, diff):
            raise ValueError(f"Non-finite dual-assay row: {rec}")
        dual_out.append({
            "pubchem_cid": rec["pubchem_cid"].strip(),
            "compound_label": rec["compound_label"].strip(),
            "inchikey": rec["inchikey"].strip(),
            "flag3_stabilization_ec50_um": round(float(f_ec), 4),  # type: ignore[arg-type]
            "flag3_stabilization_pec50": round(float(f_p), 4),  # type: ignore[arg-type]
            "per2_period_ec50_um": round(float(p_ec), 4),  # type: ignore[arg-type]
            "per2_period_pec50": round(float(p_p), 4),  # type: ignore[arg-type]
            "per2_minus_flag3_pec50": round(float(diff), 4),  # type: ignore[arg-type]
        })
    _write_csv(
        OUT_DIR / "dual_assay_offset.csv",
        [
            "pubchem_cid",
            "compound_label",
            "inchikey",
            "flag3_stabilization_ec50_um",
            "flag3_stabilization_pec50",
            "per2_period_ec50_um",
            "per2_period_pec50",
            "per2_minus_flag3_pec50",
        ],
        dual_out,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _prepare_sites()
    _prepare_rcsb_tables()
    _prepare_sar()
    _prepare_epimers_and_dual_assay()


if __name__ == "__main__":
    main()
