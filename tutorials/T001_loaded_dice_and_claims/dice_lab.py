"""The dice lab of tutorial 1: ten dice, two surfaces to roll them on, and at most three dice in one roll.

Find out which dice are unfair, and on which surface. The answer stands further down in this file, so do not read on
before claimcheck has judged your claims. SEALED_ANSWER_KEY.md and model_answer/ give it away too.

You need two functions, `roll_dice` and `get_dice_statistics`, and no simulation of your own. Call them from a rule in
the Snakefile and put your claims into context.toml, so that they show up in results/dashboard.html and
results/graph.ttl.
"""

from __future__ import annotations

import csv
import os
import random
import tempfile
from pathlib import Path

DICE_IDS = tuple(f"die_{i:02d}" for i in range(1, 11))
SURFACES = ("felt", "glass")
SURFACE_MODES = ("felt", "glass", "both")
MAX_DICE_PER_ROLL = 3

# The answer. Stop here if claimcheck has not judged your claims yet. For each die and surface, these are the chances
# of the faces 1 to 6.
_FAIR = (1 / 6,) * 6
_HIDDEN_WEIGHTS: dict[tuple[str, str], tuple[float, ...]] = {(d, s): _FAIR for d in DICE_IDS for s in SURFACES}
_HIDDEN_WEIGHTS[("die_04", "felt")] = (0.144, 0.144, 0.144, 0.144, 0.144, 0.280)
_HIDDEN_WEIGHTS[("die_04", "glass")] = (0.144, 0.144, 0.144, 0.144, 0.144, 0.280)
_HIDDEN_WEIGHTS[("die_07", "glass")] = (0.124, 0.124, 0.124, 0.124, 0.124, 0.380)

# In each session the table leans, to the high faces or to the low ones. This much of the chances moves between 1 and 2
# on one side and 5 and 6 on the other, and that moves the mean by 0.34.
_TILT_AMP = 0.085
# The chance that a die takes the random number that all dice share in a throw, and not one of its own. So two dice in
# the same sessions go up and down together, and that part drops out of their difference.
_SHARED_THROW_RHO = 0.65
_RNG_SALT = "s4"


def _session_tilt(session_idx: int, seed: int) -> float:
    """How the table leans in this session. Sessions 1 and 2 lean opposite ways, 3 and 4 too, and so on."""
    pair_idx = (session_idx - 1) // 2
    r = random.Random(f"{seed}:tilt:{pair_idx}")
    sign = 1.0 if r.random() >= 0.5 else -1.0
    if session_idx % 2 == 0:
        sign = -sign
    return sign * _TILT_AMP


def _sample_face(u: float, weights: tuple[float, ...], tilt: float) -> int:
    """The face that belongs to `u`, a random number from 0 to 1, when the table leans by `tilt`."""
    deltas = (-tilt / 2.0, -tilt / 2.0, 0.0, 0.0, tilt / 2.0, tilt / 2.0)
    acc = 0.0
    for face, (w, d) in enumerate(zip(weights, deltas, strict=True), start=1):
        acc += w + d
        if u <= acc:
            return face
    return 6


def _atomic_write_csv(path: Path, rows: list[dict[str, int | str]]) -> None:
    """Write the rows to a temporary file beside `path` and rename it, so nobody ever reads half a table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def roll_dice(
    die_ids: str | list[str] | tuple[str, ...],
    *,
    n_sessions: int = 10,
    rolls_per_session: int = 10,
    surface: str = "felt",
    seed: int = 20261202,
    out_csv: Path | str | None = None,
    per_die_dir: Path | str | None = None,
) -> list[dict[str, int | str]]:
    """Roll one to three dice in `n_sessions` sessions, on `'felt'`, on `'glass'` or on `'both'`.

    The rolls of one session belong together, so give your claims `resampling_unit = "session"`. The default of 100
    rolls per die is a quick look. A small effect takes more sessions, 60 for example, or a second die in the same
    sessions to compare with.

    With `'both'` each surface gets `n_sessions` sessions, called F_S01 and so on for felt and G_S01 for glass. The
    columns `is_glass` and `is_first_die` (the first one in `die_ids`) are 0 or 1, as `mean_diff` needs it. `out_csv`
    writes all rolls into one file, and `per_die_dir` one file per die. The same `seed` gives the same rolls again, so
    take another one for a second experiment.
    """
    chosen = [die_ids] if isinstance(die_ids, str) else list(die_ids)
    if not chosen:
        raise ValueError("pass at least 1 die_id")
    if len(chosen) > MAX_DICE_PER_ROLL:
        raise ValueError(
            f"Instrument limit: at most {MAX_DICE_PER_ROLL} dice may be rolled in one call "
            f"(got {len(chosen)}). Design batched or paired experiments instead of rolling "
            "all 10 dice at once."
        )
    if len(set(chosen)) != len(chosen):
        raise ValueError("die_ids in a single roll call must be distinct")
    if n_sessions < 1 or rolls_per_session < 1:
        raise ValueError("n_sessions and rolls_per_session must be >= 1")
    for die in chosen:
        if die not in DICE_IDS:
            raise ValueError(f"unknown die_id {die!r}; choose from {', '.join(DICE_IDS)}")
    if surface not in SURFACE_MODES:
        raise ValueError(f"unknown surface {surface!r}; choose from {', '.join(SURFACE_MODES)}")

    # The random numbers of a die do not depend on which other dice are in the call, so neither do its rolls.
    surfaces_to_run = SURFACES if surface == "both" else (surface,)
    rows: list[dict[str, int | str]] = []
    for surf in surfaces_to_run:
        sess_prefix = "" if surface != "both" else ("F_" if surf == "felt" else "G_")
        is_glass = 1 if surf == "glass" else 0
        for die in chosen:
            weights = _HIDDEN_WEIGHTS[(die, surf)]
            rng_die = random.Random(f"{seed}:{_RNG_SALT}:{die}:{surf}")
            is_first_die = 1 if die == chosen[0] else 0
            for sess in range(1, n_sessions + 1):
                tilt = _session_tilt(sess, seed)
                sess_id = f"{sess_prefix}S{sess:02d}"
                for r in range(1, rolls_per_session + 1):
                    u_throw = random.Random(f"{seed}:{_RNG_SALT}:throw:{surf}:{sess}:{r}").random()
                    b = rng_die.random()
                    u_die = rng_die.random()
                    u = u_throw if b < _SHARED_THROW_RHO else u_die
                    face = _sample_face(u, weights, tilt)
                    rows.append(
                        {
                            "die_id": die,
                            "surface": surf,
                            "session": sess_id,
                            "roll_id": f"{die}_{surf}_S{sess:02d}_R{r:02d}",
                            "face": face,
                            "face_copy": face,
                            "is_six": 1 if face == 6 else 0,
                            "is_glass": is_glass,
                            "is_first_die": is_first_die,
                        }
                    )

    if out_csv is not None:
        _atomic_write_csv(Path(out_csv), rows)
    if per_die_dir is not None:
        pdir = Path(per_die_dir)
        for die in chosen:
            drows = [row for row in rows if row["die_id"] == die]
            _atomic_write_csv(pdir / f"{die}_{surface}.csv", drows)
    return rows


def get_dice_statistics(csv_path: Path | str) -> dict[str, dict[str, float | int]]:
    """A first look at a table of rolls: the mean and the share of sixes of each die. The verdict is claimcheck's."""
    p = Path(csv_path)
    by_die: dict[str, list[dict[str, str]]] = {}
    with p.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_die.setdefault(row.get("die_id", "die"), []).append(row)
    summary: dict[str, dict[str, float | int]] = {}
    for die, rows in sorted(by_die.items()):
        faces = [int(r["face"]) for r in rows]
        sessions = {r["session"] for r in rows if r.get("session")}
        surfaces = {r["surface"] for r in rows if r.get("surface")}
        n = len(faces)
        entry: dict[str, float | int] = {
            "n_rolls": n,
            "n_sessions": len(sessions),
            "n_surfaces": len(surfaces),
            "mean_face": round(sum(faces) / n, 4) if n else 0.0,
            "six_rate": round(sum(1 for f in faces if f == 6) / n, 4) if n else 0.0,
        }
        if len(surfaces) > 1:
            for surf in sorted(surfaces):
                sfaces = [int(r["face"]) for r in rows if r.get("surface") == surf]
                if sfaces:
                    entry[f"mean_{surf}"] = round(sum(sfaces) / len(sfaces), 4)
        summary[die] = entry
    return summary


get_dice_stats = get_dice_statistics
