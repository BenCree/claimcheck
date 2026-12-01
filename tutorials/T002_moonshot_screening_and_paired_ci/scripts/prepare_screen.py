"""Prepare the COVID Moonshot Mpro screening table for T002.

Only invoked by Snakefile (rule prepare_moonshot_screen). Uses pure standard
library so the tutorial runs anywhere without RDKit or pandas.
"""
from __future__ import annotations

import csv
import math
import random
import re
from pathlib import Path

RAW = Path("../data/covid_moonshot_activity_data.csv")
OUT = Path("data/moonshot_screen.csv")

# Match organic-subset and bracketed heavy atoms in SMILES (excluding explicit H).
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
    rng = random.Random(20261202)
    rows: list[dict] = []
    with RAW.open(newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            smiles = rec.get("SMILES", "").strip()
            cid = rec.get("canonical_CID", "").strip() or rec.get("CID", "").strip()
            f_ic50 = _float(rec.get("f_avg_IC50", ""))
            r_ic50 = _float(rec.get("r_avg_IC50", ""))
            if not smiles or not cid or f_ic50 is None or f_ic50 <= 0 or r_ic50 is None or r_ic50 <= 0:
                continue
            series = rec.get("series", "").strip() or cid
            n_heavy = count_heavy_atoms(smiles)
            r_pic50 = 6.0 - math.log10(r_ic50)
            is_hit = 1 if f_ic50 <= 1.0 else 0
            rows.append({
                "cid": cid,
                "series_unit": series,
                "f_avg_IC50_uM": round(f_ic50, 6),
                "is_hit": is_hit,
                "r_pIC50": round(r_pic50, 6),
                "r_pIC50_copy": round(r_pic50, 6),
                "n_heavy_atoms": n_heavy,
                "random_score": round(rng.random(), 6),
            })

    # Top-50 shortlist indicator ranked by RapidFire pIC50.
    order = sorted(range(len(rows)), key=lambda i: rows[i]["r_pIC50"], reverse=True)
    top50 = set(order[:50])
    for i, r in enumerate(rows):
        r["in_top50_rf"] = 1 if i in top50 else 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "cid", "series_unit", "f_avg_IC50_uM", "is_hit",
        "r_pIC50", "r_pIC50_copy", "n_heavy_atoms",
        "random_score", "in_top50_rf",
    ]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
