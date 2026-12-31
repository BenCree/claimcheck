"""Make data/moonshot_triage.csv, the table of tutorial 4, from the public COVID Moonshot data in tutorials/data.

It has the compounds that were measured in both assays, fluorescence and RapidFire mass spectrometry, with the
difference between the two and the size of the molecule.

The Snakefile runs this. To run it by hand: `python scripts/prepare_provenance.py` in the tutorial's folder. It needs
nothing but Python.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

RAW = Path("../data/covid_moonshot_activity_data.csv")
OUT = Path("data/moonshot_triage.csv")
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
    rows: list[dict] = []
    with RAW.open(newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            smiles = rec.get("SMILES", "").strip()
            cid = rec.get("canonical_CID", "").strip() or rec.get("CID", "").strip()
            f_ic50 = _float(rec.get("f_avg_IC50", ""))
            r_ic50 = _float(rec.get("r_avg_IC50", ""))
            # Only compounds with a value in both assays. It has to be above 0, because 0 has no logarithm.
            if not smiles or not cid or f_ic50 is None or f_ic50 <= 0 or r_ic50 is None or r_ic50 <= 0:
                continue
            # The IC50 is in uM, so this is -log10 of the IC50 in M.
            f_pic = 6.0 - math.log10(f_ic50)
            r_pic = 6.0 - math.log10(r_ic50)
            rows.append(
                {
                    "cid": cid,
                    # The compounds of a series count as one unit. One without a series counts alone.
                    "series_unit": rec.get("series", "").strip() or cid,
                    "f_pIC50": round(f_pic, 6),
                    "r_pIC50": round(r_pic, 6),
                    "f_minus_r_pIC50": round(f_pic - r_pic, 6),
                    "n_heavy_atoms": count_heavy_atoms(smiles),
                }
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["cid", "series_unit", "f_pIC50", "r_pIC50", "f_minus_r_pIC50", "n_heavy_atoms"]
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
