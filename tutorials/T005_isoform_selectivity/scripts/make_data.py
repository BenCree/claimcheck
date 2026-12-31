"""Make up the six tables of this tutorial.

The enzyme, the compounds and every number are invented. What is true about them stands at the top, so you can
hold each verdict against what was put in. The Snakefile runs this script before it checks the claims. To run it by
hand: python scripts/make_data.py

Compounds, structures and the rest are all called made-up-01 and so on, because a table or a figure can travel
without this folder.
"""

import csv
import io
import random
from pathlib import Path
from statistics import fmean

from claimcheck._io import atomic_write_text

# Which random numbers to draw. This seed was picked because chance refutes none of the true claims with it. Another
# one gives other tables with the same truth behind them.
SEED = 127

# The truth. Distances are in angstrom, angles in degrees, potencies in log units (pEC50).
POCKET_SHIFT = 0.8  # how far the backbone of the pocket moves between form 1 and form 2
LID_EXTRA_SHIFT = 1.8  # the lid moves this much further, although its sequence is the same in both forms
LID_EXTRA_SIDE_CHAIN_SHIFT = 4.0  # its side chains move this much further than those of the pocket
GATEKEEPER_IN, GATEKEEPER_OUT = 75.0, -70.0  # the two angles of the gatekeeper, a side chain at the pocket's door
MIRROR_GAIN = (0.1, 0.6)  # the right-handed form of a compound always wins, by something between these two
FLUORINE_GAIN = 0.0  # fluorine changes nothing
LOGP_GAIN = 0.2  # greasy compounds are a little better: this much per unit of logP
SPREADS = (0.2, 0.9)  # potency scatters by the first number in every other sub-series, by the second in the rest
CELL_GAIN = 1.8  # the cell assay reads this much higher than the assay on the protein alone
# One rule has no number: compounds for form 1 turn the gatekeeper out, and compounds for form 2 leave it in.


def sites(rng: random.Random) -> list[dict]:
    """How far 17 sites of the pocket and 8 of the lid move between the two forms."""
    rows = []
    for i in range(1, 26):
        is_lid = int(i > 17)
        # The side chains of the pocket move by about 1.5 angstrom. No two sites are alike, so a backbone moves up to
        # 0.6 more or less than planted, and a side chain up to 1.2.
        shift = round(POCKET_SHIFT + LID_EXTRA_SHIFT * is_lid + rng.uniform(-0.6, 0.6), 2)
        side_chain = round(1.5 + LID_EXTRA_SIDE_CHAIN_SHIFT * is_lid + rng.uniform(-1.2, 1.2), 2)
        row = dict(site_id=f"made-up-{i:02d}", is_lid=is_lid, ca_shift=shift, side_chain_shift=side_chain)
        rows.append(row | dict(ca_shift_plus_2=round(shift + 2, 2)))
    return rows


def chains(rng: random.Random) -> list[dict]:
    """The angle of the gatekeeper in 32 chains of 22 crystal structures. It points in for every other structure."""
    rows = []
    for i in range(1, 23):
        is_in = i % 2
        # Ten structures hold two copies of the enzyme, the others hold one. The angles scatter by some 10 degrees.
        for chain in "AB" if i <= 10 else "A":
            angle = round(rng.gauss(GATEKEEPER_IN if is_in else GATEKEEPER_OUT, 10), 1)
            rows.append(dict(structure_id=f"made-up-{i:02d}", chain=chain, is_gatekeeper_in=is_in, chi2_deg=angle))
    return rows


def selective_structures(all_chains: list[dict]) -> list[dict]:
    """The first nine structures. Their compound prefers form 2 if the gatekeeper is in, and form 1 if it is out."""
    rows = []
    for name in [f"made-up-{i:02d}" for i in range(1, 10)]:
        copies = [chain for chain in all_chains if chain["structure_id"] == name]
        prefers = 1 + copies[0]["is_gatekeeper_in"]
        # Whether a structure follows that rule is read back from the angle: above 0 is in, below 0 is out.
        angle = round(fmean(chain["chi2_deg"] for chain in copies), 1)
        follows = int((angle > 0) == (prefers == 2))
        rows.append(dict(structure_id=name, prefers_form=prefers, mean_chi2_deg=angle, follows_rule=follows))
    return rows


def compounds(rng: random.Random) -> list[dict]:
    """120 compounds in 12 sub-series of 10. Every other compound carries fluorine."""
    rows = []
    for series in range(12):
        # Each sub-series has a typical potency of its own, somewhere around 6.6.
        typical = rng.gauss(6.6, 0.3)
        for i in range(10):
            fluorine = i % 2
            logp = round(rng.gauss(3, 1), 2)
            scatter = rng.gauss(0, SPREADS[series % 2])
            pec50 = round(typical + LOGP_GAIN * (logp - 3) + FLUORINE_GAIN * fluorine + scatter, 2)
            # Greasy compounds are also bigger, by some 3 atoms per unit of logP.
            atoms = round(18 + 3 * logp + rng.gauss(0, 3))
            row = dict(compound_id=f"made-up-{len(rows) + 1:03d}", subseries_id=f"made-up-{series + 1:02d}")
            rows.append(row | dict(pec50=pec50, has_fluorine=fluorine, logp=logp, n_heavy_atoms=atoms))
    # What follows from these columns. A hit has a pEC50 of 6.7 (200 nM) or more. The copies are for the known answers,
    # and the controls get noise: the same potencies dealt out again at random, and a random score.
    shuffled = rng.sample([row["pec50"] for row in rows], len(rows))
    for row, other in zip(rows, shuffled, strict=True):
        row |= dict(is_hit=int(row["pec50"] >= 6.7), pec50_copy=row["pec50"], n_heavy_atoms_copy=row["n_heavy_atoms"])
        row |= dict(pec50_shuffled=other, random_score=round(rng.random(), 3))
    return rows


def mirror_pairs(rng: random.Random) -> list[dict]:
    """15 compounds, each with its mirror image. They stand on 13 scaffolds, so the last three share one."""
    rows = []
    for i in range(1, 16):
        left = round(rng.gauss(6.5, 0.5), 2)
        right = round(left + rng.uniform(*MIRROR_GAIN), 2)
        row = dict(pair_id=f"made-up-{i:02d}", scaffold_id=f"made-up-{min(i, 13):02d}", pec50_left=left)
        rows.append(row | dict(pec50_right=right, right_minus_left=round(right - left, 2)))
    return rows


def two_assays(rng: random.Random) -> list[dict]:
    """Nine more compounds, each measured on the protein alone, where the pEC50 is around 5, and in cells."""
    rows = []
    for i in range(121, 130):
        protein = round(rng.gauss(5, 0.4), 2)
        cell = round(protein + CELL_GAIN + rng.gauss(0, 0.4), 2)
        row = dict(compound_id=f"made-up-{i}", pec50_protein=protein, pec50_cell=cell)
        rows.append(row | dict(cell_minus_protein=round(cell - protein, 2)))
    return rows


def make_tables(seed: int) -> dict[str, list[dict]]:
    """All six tables, under the names of their files."""
    rng = random.Random(seed)
    tables = {"sites": sites(rng), "chains": chains(rng), "compounds": compounds(rng)}
    tables["mirror_pairs"] = mirror_pairs(rng)
    tables["two_assays"] = two_assays(rng)
    tables["selective_structures"] = selective_structures(tables["chains"])
    return tables


if __name__ == "__main__":
    # Into the folder of the tutorial, wherever the script is started from.
    data = Path(__file__).resolve().parents[1] / "data"
    for name, rows in make_tables(SEED).items():
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        atomic_write_text(data / f"{name}.csv", text.getvalue())
        print(f"{data / name}.csv: {len(rows)} made-up rows")
