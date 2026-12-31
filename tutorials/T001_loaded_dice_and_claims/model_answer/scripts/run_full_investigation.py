"""Roll the dice for the model answer of tutorial 1, in six small experiments. The tables go to data/.

The Snakefile one folder up runs this in its own folder, and context.toml beside it has the claims about the tables.
All of this gives the answer away, so do the tutorial first.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dice_lab import DICE_IDS, roll_dice

OUT = Path("data")


def _atomic_write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    """Write the rows to a temporary file beside `path` and rename it, so nobody ever reads half a table."""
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
    """Run the six experiments, and work out two more tables from the fifth one."""
    # Each experiment has its own seed, one number after the other. With the same one a die would only show the same
    # rolls again, and that confirms nothing.

    # 1. All ten dice on felt, at most three in one roll, for the claims D01 to D10 that each of them is fair.
    batches = [
        ["die_01", "die_02", "die_03"],
        ["die_04", "die_05", "die_06"],
        ["die_07", "die_08", "die_09"],
        ["die_10"],
    ]
    for batch in batches:
        roll_dice(batch, n_sessions=60, rolls_per_session=10, surface="felt", seed=20261202, per_die_dir=OUT)

    # 2. One die on both surfaces: may the two be pooled (P1), and does the surface change the mean (P2)?
    roll_dice(
        ["die_07"],
        n_sessions=30,
        rolls_per_session=10,
        surface="both",
        seed=20261203,
        out_csv=OUT / "die_07_both.csv",
    )

    # 3. One die in the default 10 sessions of 10 rolls, to see what so few can tell (CI1, CI5 and CI6).
    roll_dice(["die_04"], surface="felt", seed=20261204, out_csv=OUT / "die_04_small.csv")

    # 4. The same die again, now rolled once in each of 180 sessions, because `binomial_count` takes one row per
    # session (B2b).
    roll_dice(
        ["die_04"],
        n_sessions=180,
        rolls_per_session=1,
        surface="felt",
        seed=20261205,
        out_csv=OUT / "die_04_single_rolls.csv",
    )

    # 5. Two dice in the same sessions. What a session does to both drops out of their difference (B1).
    pair_4_1 = roll_dice(
        ["die_04", "die_01"],
        n_sessions=60,
        rolls_per_session=10,
        surface="felt",
        seed=20261206,
        out_csv=OUT / "die_04_vs_die_01.csv",
    )

    # 6. The control: the same with two dice that both came out fair (CTL1).
    roll_dice(
        ["die_01", "die_03"],
        n_sessions=60,
        rolls_per_session=10,
        surface="felt",
        seed=20261207,
        out_csv=OUT / "die_01_vs_die_03_control.csv",
    )

    # No new rolls from here on. This is the pair of experiment 5 again, with one row for each session, for the sign
    # test (B3).
    d4_rows = [r for r in pair_4_1 if r["die_id"] == "die_04"]
    d1_rows = [r for r in pair_4_1 if r["die_id"] == "die_01"]
    sess_rows: list[dict[str, float | int | str]] = []
    for s in range(1, 61):
        sid = f"S{s:02d}"
        m4 = sum(int(r["face"]) for r in d4_rows if r["session"] == sid) / 10.0
        m1 = sum(int(r["face"]) for r in d1_rows if r["session"] == sid) / 10.0
        sess_rows.append(
            {
                "session": sid,
                "mean_die04": round(m4, 4),
                "mean_die01": round(m1, 4),
                "diff_4_minus_1": round(m4 - m1, 4),
            }
        )
    _atomic_write_csv(OUT / "session_comparison.csv", sess_rows)

    # The first eight sessions in which die_04 had a mean above 3.5, so 8 of 8 are above it. CI3 and CI4 show what the
    # bootstrap and the exact interval make of that.
    pass_8: list[dict[str, float | int | str]] = [
        {"session": r["session"], "above_fair": 1} for r in sess_rows if float(r["mean_die04"]) > 3.5
    ][:8]
    _atomic_write_csv(OUT / "die_04_8_sessions.csv", pass_8)
    assert all((OUT / f"{d}_felt.csv").is_file() for d in DICE_IDS)


if __name__ == "__main__":
    main()
