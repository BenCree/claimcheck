"""Prepare a compact Moonshot table for T004: provenance, RDF graph, and belief propagation.

Only invoked by Snakefile (rule prepare_moonshot_provenance). Pure standard library.
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

RAW = Path("../data/covid_moonshot_activity_data.csv")
OUT = Path("data/moonshot_triage.csv")
_ATOM_RE = re.compile(r"\[[^\]]+\]|Cl|Br|[BCNOPSFIbcnops]")


def count_heavy_atoms(smiles: str) -> int:
    count = 0
    for tok in _ATOM_RE.findall(smiles):
        if tok.startswith("["):
            inner = tok[1:-1].lstrip("0123456789")
            if inner.startswith("H") and (len(inner) == 1 or not inner[1].islower()):
                continue
        count += 1
    return count


def _float(val: str) -> float | None:
    val = val.strip()
    if not val:
        return None
    try:
        x = float(val)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def main() -> None:
    rows: list[dict] = []
    with RAW.open(newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            smiles = rec.get("SMILES", "").strip()
            cid = rec.get("canonical_CID", "").strip() or rec.get("CID", "").strip()
            f_ic50 = _float(rec.get("f_avg_IC50", ""))
            r_ic50 = _float(rec.get("r_avg_IC50", ""))
            if not smiles or not cid or f_ic50 is None or f_ic50 <= 0 or r_ic50 is None or r_ic50 <= 0:
                continue
            f_pic = 6.0 - math.log10(f_ic50)
            r_pic = 6.0 - math.log10(r_ic50)
            rows.append({
                "cid": cid,
                "series_unit": rec.get("series", "").strip() or cid,
                "f_pIC50": round(f_pic, 6),
                "r_pIC50": round(r_pic, 6),
                "f_minus_r_pIC50": round(f_pic - r_pic, 6),
                "n_heavy_atoms": count_heavy_atoms(smiles),
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cid", "series_unit", "f_pIC50", "r_pIC50", "f_minus_r_pIC50", "n_heavy_atoms"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
