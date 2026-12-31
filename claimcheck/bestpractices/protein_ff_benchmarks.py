"""The box of water around a protein.

From Cavender et al., "Structure-Based Experimental Datasets for Benchmarking Protein Simulation Force Fields",
version 1.0 (2025). The section is that of the paper.
"""

from __future__ import annotations

import math
from itertools import product

from claimcheck.bestpractices import Check, Context, Paper, Result, at_least
from claimcheck.bestpractices._files import Vector, structure

PAPER = Paper(
    slug="protein_ff_benchmarks",
    title="Structure-Based Experimental Datasets for Benchmarking Protein Simulation Force Fields",
    authors="Cavender, Case, Chen, Chong, Keedy, Lindorff-Larsen, Mobley, Ollila, Oostenbrink, Robustelli, "
    "Voelz, Wall, Wych, Gilson",
    url="https://livecomsjournal.org/index.php/livecoms/article/view/v6i1e3871",
    doi="10.33011/livecoms.6.1.3871",
    year="2025",
    scope="Setting up a protein in water.",
)

#: The names of amino acids in structure files, with those that force fields give to other protonation states.
_PROTEIN = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
    "ASH CYM CYX GLH HID HIE HIP HSD HSE HSP LYN ACE NME".split()
)


def _distance_to_copy(box: list[Vector], atoms: list[Vector]) -> float:
    """How far a molecule is from its copies in the neighbouring boxes.

    For each neighbour this takes the way from one box to the other, and subtracts how long the molecule is in
    that direction. The real distance can be a little larger, but never smaller. It works for boxes of any shape.
    """
    distances = []
    for steps in product((-1, 0, 1), repeat=3):
        # Every neighbour has a twin on the opposite side, so half of them are enough.
        if steps <= (0, 0, 0):
            continue
        x, y, z = (sum(n * vector[axis] for n, vector in zip(steps, box, strict=True)) for axis in range(3))
        way = math.hypot(x, y, z)
        along = [(atom[0] * x + atom[1] * y + atom[2] * z) / way for atom in atoms]
        distances.append(way - (max(along) - min(along)))
    return min(distances)


def box_is_wide_enough(project: Context) -> Result:
    """A protein needs at least 10 Å of water on every side, or it feels its own copy in the next box.

    That makes 20 Å from copy to copy. Mind the setting of your program: `gmx editconf -d` is the distance to the
    edge of the box, so 1 nm is right there. `padding` in OpenMM is the distance between two copies, so it takes
    2 nm. A protein that unfolds needs more room than this.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> protein = '''
    ... ATOM      1  CA  ALA A   1      10.000  10.000  10.000
    ... ATOM      2  CA  ALA A   2      30.000  10.000  10.000
    ... '''
    >>> box = "CRYST1   {0}   {0}   {0}  90.00  90.00  90.00"
    >>> try_out(box_is_wide_enough, {"solvated.pdb": box.format("40.000") + protein})
    'PASS'
    >>> try_out(box_is_wide_enough, {"solvated.pdb": box.format("35.000") + protein})
    'FAIL'
    """
    found = []
    for path in project.find(*(f"*{word}*.{kind}" for word in ("solv", "system", "ions") for kind in ("pdb", "gro"))):
        box, residues = structure(path)
        atoms = [position for residue, position in residues if residue in _PROTEIN]
        if not box or not atoms:
            continue
        distance = _distance_to_copy(box, atoms)
        # Copies that touch mean something else: a molecule that is cut at the edge of the box, or a crystal.
        if distance > 3:
            # Half of the distance is on each side. Coordinates are rounded in the file, so the last digit is noise.
            found.append((round(distance / 2, 1), project.name(path)))
    return at_least(
        10, found, "Å of water around the protein", "no solvated protein with its box (*solv*.pdb or .gro)"
    )


CHECKS = [
    Check(
        id="ffb-03",
        question="Is there at least 10 Å of water between the protein and the edge of its box?",
        severity="should",
        section="§5.1.2",
        fn=box_is_wide_enough,
        measures="*solv*, *system* or *ions*, .pdb or .gro, with the box and a whole protein",
    ),
]
