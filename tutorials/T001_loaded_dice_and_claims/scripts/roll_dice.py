"""Generate seeded dice-roll tables for T001: four dice, three fair and one loaded.

Only invoked by Snakefile (rule simulate_dice). Pure standard library so the tutorial
runs anywhere without extra dependencies.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

OUT = Path("data")

# Three fair dice (A, B, D) and one loaded die (C: P(6) = 0.35, P(1..5) = 0.13 each).
WEIGHTS = {
    "die_A": [1 / 6] * 6,
    "die_B": [1 / 6] * 6,
    "die_C": [0.13, 0.13, 0.13, 0.13, 0.13, 0.35],
    "die_D": [1 / 6] * 6,
}


def roll_once(rng: random.Random, weights: list[float]) -> int:
    u = rng.random()
    acc = 0.0
    for face, w in enumerate(weights, start=1):
        acc += w
        if u <= acc:
            return face
    return 6


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rng = random.Random(20261202)

    # 1. Large cohort: 60 sessions x 10 rolls per die = 600 rolls per die.
    large_by_die: dict[str, list[dict]] = {d: [] for d in WEIGHTS}
    session_means: dict[tuple[str, int], float] = {}
    for die, weights in WEIGHTS.items():
        for sess in range(1, 61):
            vals = []
            for r in range(1, 11):
                face = roll_once(rng, weights)
                vals.append(face)
                large_by_die[die].append({
                    "session": f"S{sess:02d}",
                    "roll_id": f"{die}_S{sess:02d}_R{r:02d}",
                    "face": face,
                    "face_copy": face,
                    "is_six": 1 if face == 6 else 0,
                })
            session_means[(die, sess)] = sum(vals) / len(vals)

    for die, rows in large_by_die.items():
        write_csv(OUT / f"{die}_large.csv", ["session", "roll_id", "face", "face_copy", "is_six"], rows)

    # 2. Paired comparison tables (die_C vs die_A, and fair control die_A vs die_B).
    def paired_rows(pos_die: str, neg_die: str) -> list[dict]:
        rows = []
        for r in large_by_die[pos_die]:
            rows.append({"session": r["session"], "is_target_die": 1, "face": r["face"]})
        for r in large_by_die[neg_die]:
            rows.append({"session": r["session"], "is_target_die": 0, "face": r["face"]})
        return rows

    write_csv(OUT / "die_C_vs_A.csv", ["session", "is_target_die", "face"], paired_rows("die_C", "die_A"))
    write_csv(OUT / "die_A_vs_B.csv", ["session", "is_target_die", "face"], paired_rows("die_A", "die_B"))

    # 3. Small cohort for die_C: first 6 sessions x 5 rolls = 30 rolls (to show wide CI vs large cohort,
    #    and chi2 vs bootstrap pooled_sd below the 35-group cut-off).
    small_c = [
        {"session": f"S{sess:02d}", "face": row["face"], "is_six": row["is_six"]}
        for sess in range(1, 7)
        for row in large_by_die["die_C"][(sess - 1) * 10 : (sess - 1) * 10 + 5]
    ]
    write_csv(OUT / "die_C_small.csv", ["session", "face", "is_six"], small_c)

    # 4. Session-level comparison (60 sessions): does die_C beat die_A in most sessions?
    sess_comp = []
    for sess in range(1, 61):
        diff = session_means[("die_C", sess)] - session_means[("die_A", sess)]
        sess_comp.append({
            "session": f"S{sess:02d}",
            "mean_C": round(session_means[("die_C", sess)], 4),
            "mean_A": round(session_means[("die_A", sess)], 4),
            "diff_C_minus_A": round(diff, 4),
            "C_beats_A": 1 if diff > 0 else 0,
        })
    write_csv(OUT / "session_comparison.csv",
              ["session", "mean_C", "mean_A", "diff_C_minus_A", "C_beats_A"], sess_comp)

    # 5. Small 8-session slice where all 8 sessions have die_C mean > 3.5 (to contrast bootstrap
    #    CI collapsing to [1.0, 1.0] against exact Clopper-Pearson [0.631, 1.0]).
    passing = [r for r in sess_comp if r["mean_C"] > 3.5][:8]
    pass_8 = [{"session": r["session"], "above_fair": 1} for r in passing]
    write_csv(OUT / "die_C_8_sessions.csv", ["session", "above_fair"], pass_8)


if __name__ == "__main__":
    main()
