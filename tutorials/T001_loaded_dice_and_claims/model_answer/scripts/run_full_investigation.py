"""Model-answer Snakemake driver for T001: solves the 10-dice mystery in <=3-die batches."""
from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dice_lab import DICE_IDS, roll_dice  # noqa: E402

OUT = Path("data")


def _atomic_write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    # 1. Screen all 10 dice on 'felt' in <=3-die batches using per_die_dir (60 sessions x 10 rolls).
    batches = [
        ["die_01", "die_02", "die_03"],
        ["die_04", "die_05", "die_06"],
        ["die_07", "die_08", "die_09"],
        ["die_10"],
    ]
    for batch in batches:
        roll_dice(batch, n_sessions=60, rolls_per_session=10, surface="felt", per_die_dir=OUT)

    # 2. Surface invariance & glass-vs-felt check on die_07 via surface="both" (uses is_glass).
    roll_dice(
        ["die_07"],
        n_sessions=30,
        rolls_per_session=10,
        surface="both",
        out_csv=OUT / "die_07_both.csv",
    )

    # 3. Default small-N pilot on die_04 (default n_sessions=10 x 10 rolls = 100 rolls).
    roll_dice(["die_04"], surface="felt", out_csv=OUT / "die_04_small.csv")

    # 4. Single-roll independent sessions on die_04 (180 sessions x 1 roll) for binomial_count.
    roll_dice(
        ["die_04"],
        n_sessions=180,
        rolls_per_session=1,
        surface="felt",
        out_csv=OUT / "die_04_single_rolls.csv",
    )

    # 5. Zero-script paired comparisons using built-in is_first_die indicator column.
    pair_4_1 = roll_dice(
        ["die_04", "die_01"],
        n_sessions=60,
        rolls_per_session=10,
        surface="felt",
        out_csv=OUT / "die_04_vs_die_01.csv",
    )
    roll_dice(
        ["die_01", "die_03"],
        n_sessions=60,
        rolls_per_session=10,
        surface="felt",
        out_csv=OUT / "die_01_vs_die_03_control.csv",
    )

    # 6. Session-level comparison for sign_test and 8/8 Clopper-Pearson vs bootstrap slice.
    d4_rows = [r for r in pair_4_1 if r["die_id"] == "die_04"]
    d1_rows = [r for r in pair_4_1 if r["die_id"] == "die_01"]
    sess_rows: list[dict[str, float | int | str]] = []
    for s in range(1, 61):
        sid = f"S{s:02d}"
        m4 = sum(int(r["face"]) for r in d4_rows if r["session"] == sid) / 10.0
        m1 = sum(int(r["face"]) for r in d1_rows if r["session"] == sid) / 10.0
        sess_rows.append({
            "session": sid,
            "mean_die04": round(m4, 4),
            "mean_die01": round(m1, 4),
            "diff_4_minus_1": round(m4 - m1, 4),
        })
    _atomic_write_csv(OUT / "session_comparison.csv", sess_rows)

    pass_8: list[dict[str, float | int | str]] = [
        {"session": r["session"], "above_fair": 1}
        for r in sess_rows
        if float(r["mean_die04"]) > 3.5
    ][:8]
    _atomic_write_csv(OUT / "die_04_8_sessions.csv", pass_8)
    assert all((OUT / f"{d}_felt.csv").is_file() for d in DICE_IDS)


if __name__ == "__main__":
    main()
