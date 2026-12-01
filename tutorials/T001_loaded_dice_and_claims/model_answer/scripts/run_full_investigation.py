"""Model-answer Snakemake driver for T001: solves the 10-dice mystery in <=3-die batches."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dice_lab import DICE_IDS, roll_dice  # noqa: E402

OUT = Path("data")


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    # 1. Screen all 10 dice on 'felt' in compliant batches of at most 3 dice (60 sessions x 10 rolls).
    felt: dict[str, list[dict]] = {}
    batches = [
        ["die_01", "die_02", "die_03"],
        ["die_04", "die_05", "die_06"],
        ["die_07", "die_08", "die_09"],
        ["die_10"],
    ]
    for batch in batches:
        rows = roll_dice(batch, n_sessions=60, rolls_per_session=10, surface="felt")
        for die in batch:
            drows = [r for r in rows if r["die_id"] == die]
            felt[die] = drows
            _write(OUT / f"{die}_felt.csv", drows)

    # 2. Screen all 10 dice on 'glass' in compliant batches of <=3 dice; save die_07_glass and mixed surfaces.
    glass: dict[str, list[dict]] = {}
    for batch in batches:
        rows = roll_dice(batch, n_sessions=60, rolls_per_session=10, surface="glass")
        for die in batch:
            glass[die] = [r for r in rows if r["die_id"] == die]
    _write(OUT / "die_07_glass.csv", glass["die_07"])
    die07_mixed = (
        [{**r, "session": f"F_{r['session']}"} for r in felt["die_07"][:300]]
        + [{**r, "session": f"G_{r['session']}"} for r in glass["die_07"][:300]]
    )
    _write(OUT / "die_07_mixed_surfaces.csv", die07_mixed)

    # 3. Small-N pilot for die_04 (6 sessions x 5 rolls = 30 rolls).
    roll_dice(["die_04"], n_sessions=6, rolls_per_session=5, surface="felt", out_csv=OUT / "die_04_small.csv")

    # 4. Paired comparisons (die_04 vs fair die_01; die_07 glass vs felt; fair die_01 vs die_03 control).
    def paired(pos_rows: list[dict], neg_rows: list[dict]) -> list[dict]:
        return ([{"session": r["session"], "is_target": 1, "face": r["face"]} for r in pos_rows]
                + [{"session": r["session"], "is_target": 0, "face": r["face"]} for r in neg_rows])

    _write(OUT / "die_04_vs_die_01.csv", paired(felt["die_04"], felt["die_01"]))
    _write(OUT / "die_07_glass_vs_felt.csv", paired(glass["die_07"], felt["die_07"]))
    _write(OUT / "die_01_vs_die_03_control.csv", paired(felt["die_01"], felt["die_03"]))

    # 5. Session-level comparison for sign_test and 8/8 Clopper-Pearson vs bootstrap slice.
    sess_rows = []
    for s in range(1, 61):
        sid = f"S{s:02d}"
        m4 = sum(r["face"] for r in felt["die_04"] if r["session"] == sid) / 10.0
        m1 = sum(r["face"] for r in felt["die_01"] if r["session"] == sid) / 10.0
        sess_rows.append({"session": sid, "mean_die04": round(m4, 4), "mean_die01": round(m1, 4), "diff_4_minus_1": round(m4 - m1, 4)})
    _write(OUT / "session_comparison.csv", sess_rows)

    pass_8 = [{"session": r["session"], "above_fair": 1} for r in sess_rows if r["mean_die04"] > 3.5][:8]
    _write(OUT / "die_04_8_sessions.csv", pass_8)
    assert len(felt) == len(DICE_IDS) == 10


if __name__ == "__main__":
    main()
