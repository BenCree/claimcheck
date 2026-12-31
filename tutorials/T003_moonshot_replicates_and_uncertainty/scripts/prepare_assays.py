"""Make the two tables of tutorial 3 from the public COVID Moonshot data in tutorials/data.

data/orthogonal_assays.csv has the compounds that were measured in both assays, fluorescence and RapidFire mass
spectrometry, and shows how well the two agree. data/series_potency.csv has the compounds with a fluorescence value
and a series, and shows how much the potency differs within a series.

The Snakefile runs this. To run it by hand: `python scripts/prepare_assays.py` in the tutorial's folder. It needs
nothing but Python.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

RAW = Path("../data/covid_moonshot_activity_data.csv")
OUT_ASSAYS = Path("data/orthogonal_assays.csv")
OUT_SERIES = Path("data/series_potency.csv")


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


def to_pic50(ic50_uM: float) -> float:
    """-log10 of the IC50 in M, from the IC50 in uM."""
    return 6.0 - math.log10(ic50_uM)


def main() -> None:
    """Read the public table and write the two for this tutorial."""
    rng = random.Random(20261202)
    assay_rows: list[dict] = []
    series_rows: list[dict] = []

    with RAW.open(newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            cid = rec.get("canonical_CID", "").strip() or rec.get("CID", "").strip()
            if not cid:
                continue
            series = rec.get("series", "").strip()
            f_ic50 = _float(rec.get("f_avg_IC50", ""))
            r_ic50 = _float(rec.get("r_avg_IC50", ""))
            # A compound with one of these two groups can bind to the protein covalently.
            is_cov = (
                1
                if (rec.get("acrylamide", "").strip() == "True" or rec.get("chloroacetamide", "").strip() == "True")
                else 0
            )

            # The first table. A compound without a series counts as a unit of its own.
            if f_ic50 is not None and f_ic50 > 0 and r_ic50 is not None and r_ic50 > 0:
                f_pic = to_pic50(f_ic50)
                r_pic = to_pic50(r_ic50)
                assay_rows.append(
                    {
                        "cid": cid,
                        "series_unit": series or cid,
                        "f_pIC50": round(f_pic, 6),
                        "f_pIC50_copy": round(f_pic, 6),
                        "r_pIC50": round(r_pic, 6),
                        "f_minus_r_pIC50": round(f_pic - r_pic, 6),
                    }
                )

            # The second table.
            if f_ic50 is not None and f_ic50 > 0 and series:
                series_rows.append(
                    {
                        "cid": cid,
                        "series": series,
                        "f_pIC50": round(to_pic50(f_ic50), 6),
                        "is_covalent": is_cov,
                    }
                )

    # The control: in random order the RapidFire values must not go with the fluorescence ones.
    shuffled = [r["r_pIC50"] for r in assay_rows]
    rng.shuffle(shuffled)
    for row, shuf in zip(assay_rows, shuffled, strict=True):
        row["r_pIC50_shuffled"] = shuf

    OUT_ASSAYS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_ASSAYS.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "cid",
                "series_unit",
                "f_pIC50",
                "f_pIC50_copy",
                "r_pIC50",
                "f_minus_r_pIC50",
                "r_pIC50_shuffled",
            ],
        )
        w.writeheader()
        w.writerows(assay_rows)

    with OUT_SERIES.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cid", "series", "f_pIC50", "is_covalent"])
        w.writeheader()
        w.writerows(series_rows)


if __name__ == "__main__":
    main()
