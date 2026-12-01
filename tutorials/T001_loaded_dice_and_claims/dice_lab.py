"""Black-box 10-dice laboratory for T001 (max 3 dice rolled at once).

STANDING RULE (NO CHEATING):
  - Do NOT read the hidden weights below, SEALED_ANSWER_KEY.md, or model_answer/
    until claimcheck has adjudicated your registered claims.
  - Learners do NOT write dice simulators. Call only `roll_dice()` (at most 3 dice
    per call) and `get_dice_stats()`, and run every experiment through Snakemake
    and claimcheck so it enters `results/dashboard.html` and `results/graph.ttl`.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

DICE_IDS = tuple(f"die_{i:02d}" for i in range(1, 11))
SURFACES = ("felt", "glass")
MAX_DICE_PER_ROLL = 3

# Sealed experimental truth (DO NOT READ while solving T001).
_FAIR = (1 / 6,) * 6
_HIDDEN_WEIGHTS: dict[tuple[str, str], tuple[float, ...]] = {
    (d, s): _FAIR for d in DICE_IDS for s in SURFACES
}
# Hidden trap 1: die_04 is subtly loaded on every surface (P(6)=0.28, true mean 3.840).
_HIDDEN_WEIGHTS[("die_04", "felt")] = (0.144, 0.144, 0.144, 0.144, 0.144, 0.280)
_HIDDEN_WEIGHTS[("die_04", "glass")] = (0.144, 0.144, 0.144, 0.144, 0.144, 0.280)
# Hidden trap 2: die_07 is fair on felt, loaded ONLY on glass (P(6)=0.38, true mean 4.140).
_HIDDEN_WEIGHTS[("die_07", "glass")] = (0.124, 0.124, 0.124, 0.124, 0.124, 0.380)


def _session_tilt(session_idx: int, seed: int) -> float:
    """Small shared per-session table tilt (+/- 0.04 on high vs low faces)."""
    r = random.Random(seed * 1009 + session_idx)
    return 0.04 if r.random() >= 0.5 else -0.04


def _sample_face(rng: random.Random, weights: tuple[float, ...], tilt: float) -> int:
    adj = [max(0.01, w + (tilt / 3.0 if face >= 4 else -tilt / 3.0)) for face, w in enumerate(weights, start=1)]
    total = sum(adj)
    u = rng.random() * total
    acc = 0.0
    for face, w in enumerate(adj, start=1):
        acc += w
        if u <= acc:
            return face
    return 6


def roll_dice(
    die_ids: str | list[str] | tuple[str, ...],
    *,
    n_sessions: int = 60,
    rolls_per_session: int = 10,
    surface: str = "felt",
    seed: int = 20261202,
    out_csv: Path | str | None = None,
) -> list[dict]:
    """Roll 1 to 3 dice at once across `n_sessions` sessions on `surface` ('felt' or 'glass').

    Enforces the physical instrument limit: at most 3 dice may be rolled in a single call.
    """
    chosen = [die_ids] if isinstance(die_ids, str) else list(die_ids)
    if not chosen:
        raise ValueError("pass at least 1 die_id")
    if len(chosen) > MAX_DICE_PER_ROLL:
        raise ValueError(
            f"Instrument limit: at most {MAX_DICE_PER_ROLL} dice may be rolled in one call (got {len(chosen)}). "
            "Design batched or paired experiments instead of rolling all 10 dice at once."
        )
    if len(set(chosen)) != len(chosen):
        raise ValueError("die_ids in a single roll call must be distinct")
    for die in chosen:
        if die not in DICE_IDS:
            raise ValueError(f"unknown die_id {die!r}; choose from {', '.join(DICE_IDS)}")
    if surface not in SURFACES:
        raise ValueError(f"unknown surface {surface!r}; choose from {', '.join(SURFACES)}")

    rows: list[dict] = []
    for die in chosen:
        weights = _HIDDEN_WEIGHTS[(die, surface)]
        rng = random.Random(f"{seed}:{die}:{surface}")
        for sess in range(1, n_sessions + 1):
            tilt = _session_tilt(sess, seed)
            for r in range(1, rolls_per_session + 1):
                face = _sample_face(rng, weights, tilt)
                rows.append({
                    "die_id": die,
                    "surface": surface,
                    "session": f"S{sess:02d}",
                    "roll_id": f"{die}_{surface}_S{sess:02d}_R{r:02d}",
                    "face": face,
                    "face_copy": face,
                    "is_six": 1 if face == 6 else 0,
                })
    if out_csv is not None:
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def get_dice_statistics(csv_path: Path | str) -> dict[str, dict[str, float | int]]:
    """Basic descriptive summary per die in a roll CSV. Not a verdict: adjudicate with claimcheck."""
    p = Path(csv_path)
    by_die: dict[str, list[dict]] = {}
    with p.open(newline="") as fh:
        for row in csv.DictReader(fh):
            by_die.setdefault(row.get("die_id", "die"), []).append(row)
    summary: dict[str, dict[str, float | int]] = {}
    for die, rows in sorted(by_die.items()):
        faces = [int(r["face"]) for r in rows]
        sessions = {r["session"] for r in rows if r.get("session")}
        surfaces = {r["surface"] for r in rows if r.get("surface")}
        n = len(faces)
        summary[die] = {
            "n_rolls": n,
            "n_sessions": len(sessions),
            "n_surfaces": len(surfaces),
            "mean_face": round(sum(faces) / n, 4) if n else 0.0,
            "six_rate": round(sum(1 for f in faces if f == 6) / n, 4) if n else 0.0,
        }
    return summary


get_dice_stats = get_dice_statistics
