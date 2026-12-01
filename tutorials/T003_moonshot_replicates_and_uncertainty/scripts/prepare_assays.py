"""Prepare orthogonal-assay and within-series potency tables from COVID Moonshot for T003.

Only invoked by Snakefile (rule prepare_moonshot_assays). Pure standard library.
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
    val = val.strip()
    if not val:
        return None
    try:
        x = float(val)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def to_pic50(ic50_uM: float) -> float:
    return 6.0 - math.log10(ic50_uM)


def main() -> None:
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
            is_cov = 1 if (rec.get("acrylamide", "").strip() == "True"
                           or rec.get("chloroacetamide", "").strip() == "True") else 0

            if f_ic50 is not None and f_ic50 > 0 and r_ic50 is not None and r_ic50 > 0:
                f_pic = to_pic50(f_ic50)
                r_pic = to_pic50(r_ic50)
                assay_rows.append({
                    "cid": cid,
                    "series_unit": series or cid,
                    "f_pIC50": round(f_pic, 6),
                    "f_pIC50_copy": round(f_pic, 6),
                    "r_pIC50": round(r_pic, 6),
                    "f_minus_r_pIC50": round(f_pic - r_pic, 6),
                })

            if f_ic50 is not None and f_ic50 > 0 and series:
                series_rows.append({
                    "cid": cid,
                    "series": series,
                    "f_pIC50": round(to_pic50(f_ic50), 6),
                    "is_covalent": is_cov,
                })

    # Add a shuffled r_pIC50 control column for the orthogonal-assay correlation.
    shuffled = [r["r_pIC50"] for r in assay_rows]
    rng.shuffle(shuffled)
    for row, shuf in zip(assay_rows, shuffled, strict=True):
        row["r_pIC50_shuffled"] = shuf

    OUT_ASSAYS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_ASSAYS.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "cid", "series_unit", "f_pIC50", "f_pIC50_copy",
            "r_pIC50", "f_minus_r_pIC50", "r_pIC50_shuffled",
        ])
        w.writeheader()
        w.writerows(assay_rows)

    with OUT_SERIES.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cid", "series", "f_pIC50", "is_covalent"])
        w.writeheader()
        w.writerows(series_rows)


if __name__ == "__main__":
    main()
