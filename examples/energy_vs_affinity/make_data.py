"""Make up the two tables of this example. Nothing in them was computed or measured.

    python make_data.py      # only to change them: both tables are in the repository

If that changes the affinity table, every run stops until context.toml has its new sha256.

The energy goes with the affinity, which looks like a good result. It goes with the size of the ligand even
more, and that is what the example is about.
"""

import random
import statistics
from pathlib import Path

from claimcheck._io import atomic_write_text

SEED = 1  # any other number does as well
# How strongly the energy goes with each of the two, as a correlation. A lower energy is a stronger one.
WITH_AFFINITY = -0.45
WITH_SIZE = -0.60
# How many complexes there are of each compound. This makes 200 complexes of 160 compounds.
COMPLEXES = [3] * 10 + [2] * 20 + [1] * 130


def unrelated(values: list[float], *others: list[float]) -> list[float]:
    """The values with mean 0 and spread 1, without what they share with the others by chance."""
    # Because of this, another seed gives almost the same correlations, and the same two verdicts.
    for other in others:
        slope, _ = statistics.linear_regression(other, values)
        values = [v - slope * o for v, o in zip(values, other, strict=True)]
    mean, spread = statistics.fmean(values), statistics.pstdev(values)
    return [(v - mean) / spread for v in values]


def main() -> None:
    """Draw the two tables and write them into data/."""
    rng = random.Random(SEED)
    group, affinity, size, error = [], [], [], []
    for number, copies in enumerate(COMPLEXES, start=1):
        # The complexes of one compound share its affinity, its size and most of the error in the energy.
        group += [f"group-{number:03d}"] * copies
        affinity += [rng.gauss()] * copies
        size += [rng.gauss()] * copies
        error += [rng.gauss()] * copies
    affinity = unrelated(affinity)
    size = unrelated(size, affinity)
    # The rest of the error is different for each complex, and half as strong.
    error = unrelated([e + rng.gauss(0, 0.5) for e in error], affinity, size)

    # Ordinary values: energies of -50 kcal/mol, give or take 10, ligands of 28 heavy atoms, give or take 5, and a
    # pKD of 6, give or take 1. `rest` is how much of the error to add, so that the energies still spread by 10.
    rest = (1 - WITH_AFFINITY**2 - WITH_SIZE**2) ** 0.5
    energies = "complex_name,compound_group,e_int_kcal,n_lig_atoms\n"
    affinities = "complex_name,experimental_pKD\n"
    for i, (g, a, s, e) in enumerate(zip(group, affinity, size, error, strict=True), start=1):
        energy = -50 + 10 * (WITH_AFFINITY * a + WITH_SIZE * s + rest * e)
        # The names say that the rows are made up, because a table can travel without this folder.
        energies += f"made-up-{i:03d},{g},{energy:.3f},{28 + 5 * s:.0f}\n"
        affinities += f"made-up-{i:03d},{6 + a:.2f}\n"
    data = Path(__file__).parent / "data"
    atomic_write_text(data / "energies.csv", energies)
    atomic_write_text(data / "experimental_affinity.csv", affinities)


if __name__ == "__main__":
    main()
