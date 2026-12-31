"""Make data/moonshot_screen.csv, the table of tutorial 2, from the public COVID Moonshot data in tutorials/data.

It has the compounds that were measured in both assays, fluorescence and RapidFire mass spectrometry. A compound is a
hit if fluorescence gives an IC50 of 1 uM or less, and RapidFire is the score that should find the hits. The size of
the molecule and a random number are there to compare with.

The Snakefile runs this. To run it by hand: `python scripts/prepare_screen.py` in the tutorial's folder. It needs
nothing but Python.
"""

from __future__ import annotations

import csv
import math
import random
import re
from pathlib import Path

RAW = Path("../data/covid_moonshot_activity_data.csv")
OUT = Path("data/moonshot_screen.csv")

# An atom in a SMILES: anything in brackets, or one of the elements that can stand without them.
_ATOM_RE = re.compile(r"\[[^\]]+\]|Cl|Br|[BCNOPSFIbcnops]")


def count_heavy_atoms(smiles: str) -> int:
    """The number of atoms that are not hydrogen."""
    count = 0
    for tok in _ATOM_RE.findall(smiles):
        if tok.startswith("["):
            # [H] and [2H] are hydrogen, and [Hg] is not.
            inner = tok[1:-1].lstrip("0123456789")
            if inner.startswith("H") and (len(inner) == 1 or not inner[1].islower()):
                continue
        count += 1
    return count


def _float(val: str) -> float | None:
    """The number in a cell, or None if there is none."""
    val = val.strip()
    if not val:
        return None
    try:
        x = float(val)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def main() -> None:
    """Read the public table and write the one for this tutorial."""
    rng = random.Random(20261202)
    rows: list[dict] = []
    with RAW.open(newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            smiles = rec.get("SMILES", "").strip()
            cid = rec.get("canonical_CID", "").strip() or rec.get("CID", "").strip()
            f_ic50 = _float(rec.get("f_avg_IC50", ""))
            r_ic50 = _float(rec.get("r_avg_IC50", ""))
            # Only compounds with an IC50 above 0 in both assays. The RapidFire one needs that for its logarithm.
            if not smiles or not cid or f_ic50 is None or f_ic50 <= 0 or r_ic50 is None or r_ic50 <= 0:
                continue
            # The compounds of a series resemble each other and count as one unit. One without a series counts alone.
            series = rec.get("series", "").strip() or cid
            n_heavy = count_heavy_atoms(smiles)
            # The IC50 is in uM, so this is -log10 of the IC50 in M.
            r_pic50 = 6.0 - math.log10(r_ic50)
            is_hit = 1 if f_ic50 <= 1.0 else 0
            rows.append(
                {
                    "cid": cid,
                    "series_unit": series,
                    "f_avg_IC50_uM": round(f_ic50, 6),
                    "is_hit": is_hit,
                    "r_pIC50": round(r_pic50, 6),
                    "r_pIC50_copy": round(r_pic50, 6),
                    "n_heavy_atoms": n_heavy,
                    "random_score": round(rng.random(), 6),
                }
            )

    # Mark the shortlist: the 50 compounds with the highest RapidFire value.
    order = sorted(range(len(rows)), key=lambda i: rows[i]["r_pIC50"], reverse=True)
    top50 = set(order[:50])
    for i, r in enumerate(rows):
        r["in_top50_rf"] = 1 if i in top50 else 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "cid",
        "series_unit",
        "f_avg_IC50_uM",
        "is_hit",
        "r_pIC50",
        "r_pIC50_copy",
        "n_heavy_atoms",
        "random_score",
        "in_top50_rf",
    ]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
