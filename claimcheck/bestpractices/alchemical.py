"""Relative binding free energies: do the windows overlap, and do the numbers agree with each other?

From Mey et al., "Best Practices for Alchemical Free Energy Calculations", version 1.0 (2020). The sections are
those of that paper.

The checks read tables that most tools can write. With OpenFE, two commands make them:

    openfe gather results/ --report ddg -o ddg_edges.tsv
    openfe gather results/ --report raw -o raw_edges.tsv
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator
from itertools import pairwise
from typing import NamedTuple

from claimcheck.bestpractices import (
    FAIL,
    PASS,
    UNTESTABLE,
    Check,
    Context,
    Paper,
    Result,
    at_least,
    at_most,
)
from claimcheck.bestpractices._files import column, matrix, number, table, text_of

PAPER = Paper(
    slug="alchemical",
    title="Best Practices for Alchemical Free Energy Calculations",
    authors="Mey, Allen, Bruce Macdonald, Chodera, Hahn, Kuhn, Michel, Mobley, Naden, Prasad, Rizzi, Scheen, "
    "Shirts, Tresadern, Xu",
    url="https://livecomsjournal.org/index.php/livecoms/article/view/v2i1e18378",
    doi="10.33011/livecoms.2.1.18378",
    year="2020",
    scope="Free energies of binding from alchemical transformations.",
)

#: Tables with one line for each transformation. An "edge" is one transformation between two ligands.
EDGE_TABLES = ("*edges*.csv", "*edges*.tsv", "*ddg*.csv", "*ddg*.tsv")

#: The columns with the two ligands: ligand_i and ligand_j from OpenFE, or ligand_a, lig_b, state_a and so on.
FIRST_LIGAND = r"^(ligand|lig|state)_?(i|a|1)$"
SECOND_LIGAND = r"^(ligand|lig|state)_?(j|b|2)$"

#: The calculated difference. A column such as ddg_exp holds the measurement, so it does not count.
DDG = r"^ddg(?!.*exp)"

#: Its standard error. The name has to start with it: abs_err is the distance to the experiment, another thing.
STANDARD_ERROR = r"^(ddg_?)?(sigma|unc|std|sem|err)"


class Edge(NamedTuple):
    """One transformation, with its result in kcal/mol."""

    name: str
    ligands: tuple[str, str] | None
    ddg: float
    error: float


class Cycle(NamedTuple):
    """A closed loop of transformations: what is left over after going round it once, and its standard error."""

    name: str
    left_over: float
    error: float


def _edge_tables(project: Context) -> dict[str, list[Edge]]:
    """The transformations in each table that has a calculated difference and its standard error."""
    tables = {}
    for path in project.find(*EDGE_TABLES):
        rows = table(path)
        ddg, error = column(rows, DDG), column(rows, STANDARD_ERROR)
        if ddg is None or error is None:
            continue
        first, second = column(rows, FIRST_LIGAND), column(rows, SECOND_LIGAND)
        # The limits are in kcal/mol. A table in kJ/mol says so in its header.
        unit = 1 / 4.184 if "kj" in ddg.lower() else 1.0
        edges = []
        for row in rows:
            size, spread = number(row[ddg]), number(row[error])
            if size is None or spread is None:
                continue
            ligands = (row[first], row[second]) if first and second else None
            name = " to ".join(ligands) if ligands else str(next(iter(row.values())))
            edges.append(Edge(name, ligands, size * unit, spread * unit))
        if edges:
            tables[project.name(path)] = edges
    return tables


def _way(links: dict[str, dict[str, tuple[float, float]]], start: str, end: str) -> list[str] | None:
    """The ligands on the shortest way from `start` to `end`, or None if the two are not connected."""
    ways = [[start]]
    seen = {start}
    # Go one step further from every place reached so far, until the end comes up.
    while ways:
        way = ways.pop(0)
        if way[-1] == end:
            return way
        for neighbour in links.get(way[-1], {}):
            if neighbour not in seen:
                seen.add(neighbour)
                ways.append([*way, neighbour])
    return None


def _cycles_in(edges: list[Edge]) -> Iterator[Cycle]:
    """The independent closed loops of one network.

    Examples
    --------
    >>> triangle = [Edge("", ("a", "b"), 1.0, 0.1), Edge("", ("b", "c"), 2.0, 0.1), Edge("", ("c", "a"), -2.5, 0.1)]
    >>> [(c.name, c.left_over) for c in _cycles_in(triangle)]
    [('c, a, b', 0.5)]
    """
    links: dict[str, dict[str, tuple[float, float]]] = {}
    for edge in edges:
        assert edge.ligands is not None
        first, second = edge.ligands
        way_back = _way(links, second, first)
        if way_back is None:
            # This edge reaches a new ligand, so it closes nothing yet. The way back has the opposite sign.
            links.setdefault(first, {})[second] = (edge.ddg, edge.error)
            links.setdefault(second, {})[first] = (-edge.ddg, edge.error)
            continue
        # The two ligands were connected already, so this edge closes a loop.
        steps = [(edge.ddg, edge.error), *(links[a][b] for a, b in pairwise(way_back))]
        yield Cycle(
            ", ".join([first, *way_back[:-1]]),
            sum(ddg for ddg, _ in steps),
            math.sqrt(sum(error**2 for _, error in steps)),
        )


def _cycles(project: Context) -> tuple[list[Cycle], bool]:
    """All closed loops, and whether the project has a network at all."""
    # Some tools write the loops themselves.
    found = []
    for path in project.find("*cycle*closure*.csv", "*cycle*closure*.tsv"):
        rows = table(path)
        total, error = column(rows, "^(sum|closure)"), column(rows, STANDARD_ERROR)
        if total is None:
            continue
        for row in rows:
            left_over = number(row[total])
            if left_over is not None:
                name = str(next(iter(row.values())))
                found.append(Cycle(name, left_over, number(row[error]) or 0.0 if error else 0.0))
    if found:
        return found, True
    # Otherwise the loops follow from the ligand pairs. A pair that comes twice means that the table holds
    # several runs or methods, and a loop through both would mean nothing, so such a table is left out.
    networks = [
        edges
        for edges in _edge_tables(project).values()
        if all(e.ligands for e in edges) and len({frozenset(e.ligands or ()) for e in edges}) == len(edges)
    ]
    return [cycle for edges in networks for cycle in _cycles_in(edges)], bool(networks)


def enough_repeats(project: Context) -> Result:
    """Run every transformation at least three times.

    One run can sit in the wrong place for its whole length and still report a small error. Only repeats show
    that. The number comes from a column `n_repeats`, or from the raw report of OpenFE, which has one line per
    repeat of each leg.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(enough_repeats, {"edges.csv": "ligand_a,ligand_b,n_repeats\\nA,B,3\\n"})
    'PASS'
    >>> try_out(enough_repeats, {"edges.csv": "ligand_a,ligand_b,n_repeats\\nA,B,1\\n"})
    'FAIL'
    """
    found: list[tuple[float, str]] = []
    for path in project.find(*EDGE_TABLES):
        rows = table(path)
        first, second = column(rows, FIRST_LIGAND), column(rows, SECOND_LIGAND)
        repeats, leg = column(rows, r"^n_?(repeats|replicates|replicas)"), column(rows, "^leg$")
        dg = column(rows, "^dg")
        if repeats:
            found += [
                (number(row[repeats]) or 0, f"{next(iter(row.values()))} in {project.name(path)}") for row in rows
            ]
        elif first and second and leg and dg:
            # A failed repeat has a word instead of a number, so it does not count.
            count = Counter({(row[first], row[second], row[leg]): 0 for row in rows})
            count.update((row[first], row[second], row[leg]) for row in rows if number(row[dg]) is not None)
            found += [(n, f"{a} to {b}, {name} leg in {project.name(path)}") for (a, b, name), n in count.items()]
    return at_least(
        3,
        found,
        "repeats of each transformation",
        "no table of transformations (*edges*.csv or .tsv) with a column n_repeats, and no raw report of OpenFE",
    )


#: A script that imports one of these estimates free energies. In a notebook the line stands in quotes.
_ESTIMATOR = re.compile(r'^\s*"?(import|from)\s+(pymbar|alchemlyb)\b', re.MULTILINE)

#: The names of the functions in pymbar and alchemlyb that deal with correlated samples.
_DECORRELATION = re.compile(
    r"statistical[_ ]?inefficiency|detect_?equilibration|equilibrium_detection|subsample_?correlated"
    r"|decorrelat|autocorrelation",
    re.IGNORECASE,
)


def samples_are_decorrelated(project: Context) -> Result:
    """Cut the equilibration and thin out correlated samples before MBAR, BAR or TI sees them.

    Snapshots that follow each other closely say almost the same thing. If all of them are counted, the error
    comes out too small. pymbar and alchemlyb have functions for both steps. If a script imports one of the two,
    some script has to name such a function.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(samples_are_decorrelated, {"fit.py": "import pymbar\\npymbar.timeseries.detect_equilibration(u)"})
    'PASS'
    >>> try_out(samples_are_decorrelated, {"fit.py": "import pymbar\\npymbar.MBAR(u, n)"})
    'FAIL'
    """
    uses, decorrelates = [], []
    for path in project.find("*.py", "*.ipynb"):
        text = text_of(path)
        if _ESTIMATOR.search(text):
            uses.append(project.name(path))
        if _DECORRELATION.search(text):
            decorrelates.append(project.name(path))
    if not uses:
        return Result(UNTESTABLE, "no script or notebook imports pymbar or alchemlyb")
    if not decorrelates:
        return Result(
            FAIL, f"{uses[0]} estimates free energies, but no script finds the equilibration or thins samples"
        )
    return Result(PASS, f"{uses[0]} estimates free energies, and {decorrelates[0]} deals with correlated samples")


def network_has_cycles(project: Context) -> Result:
    """Plan the network so that some transformations form closed loops.

    Going round a loop has to bring you back to zero. A network without loops gives you no such test. A star, with
    every ligand linked to one reference, has none. It is common for quick rankings, so this is only advice.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> head = "ligand_i,ligand_j,ddg,sigma\\nA,B,1.0,0.1\\nB,C,0.5,0.1\\n"
    >>> try_out(network_has_cycles, {"edges.csv": head + "C,A,-1.4,0.1\\n"})
    'PASS'
    >>> try_out(network_has_cycles, {"edges.csv": head})
    'FAIL'
    """
    cycles, has_network = _cycles(project)
    if not has_network:
        return Result(
            UNTESTABLE, "no table of transformations (*edges*.csv or .tsv) with both ligands, the result and its error"
        )
    if not cycles:
        return Result(FAIL, "no closed loop in the network, so its results cannot be checked against each other")
    return Result(PASS, f"{len(cycles)} independent closed loops, the first is {cycles[0].name}")


def windows_overlap(project: Context) -> Result:
    """Neighbouring lambda windows have to visit some of the same configurations.

    MBAR connects two windows through the samples that would fit into both. The overlap matrix holds that share,
    and the values next to the diagonal are the neighbours. pymbar gives it as `compute_overlap()["matrix"]`.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(windows_overlap, {"edge_1/overlap.csv": "0.7,0.3\\n0.3,0.7\\n"})
    'PASS'
    >>> try_out(windows_overlap, {"edge_1/overlap.csv": "0.98,0.02\\n0.02,0.98\\n"})
    'FAIL'
    """
    found = []
    for path in project.find("*overlap*.csv", "*overlap*.tsv", "*overlap*.dat", "*overlap*.txt"):
        values = matrix(path)
        found += [
            (min(values[i][i + 1], values[i + 1][i]), f"windows {i} and {i + 1} in {project.name(path)}")
            for i in range(len(values) - 1)
        ]
    return at_least(
        0.03, found, "overlap of neighbouring windows", "no overlap matrix (a square table of numbers, *overlap*.csv)"
    )


def results_are_reliable(project: Context) -> Result:
    """A standard error above 1 kcal/mol, or a difference above 15 kcal/mol, is a warning sign.

    Such an edge has not converged, or it changes more than one calculation can follow.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(results_are_reliable, {"edges.csv": "edge,ddg,sigma\\nA~B,-1.2,0.3\\n"})
    'PASS'
    >>> try_out(results_are_reliable, {"edges.csv": "edge,ddg,sigma\\nA~B,-1.2,1.8\\n"})
    'FAIL'
    """
    tables = _edge_tables(project)
    missing = "no table of transformations (*edges*.csv or .tsv) with a ddg and its standard error"
    errors = [(e.error, f"{e.name} in {file}") for file, edges in tables.items() for e in edges]
    sizes = [(abs(e.ddg), f"{e.name} in {file}") for file, edges in tables.items() for e in edges]
    error = at_most(1.0, errors, "standard error in kcal/mol", missing)
    size = at_most(15.0, sizes, "size of the difference in kcal/mol", missing)
    return size if error.status == PASS else error


def cycles_close(project: Context) -> Result:
    """The differences along a closed loop have to add up to zero, within the error.

    What is left over is error that the calculation did not notice itself. The paper names no limit, and says that
    longer loops leave more. Here 1 kcal/mol is accepted, or two standard errors of the loop if that is more.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(cycles_close, {"cycle_closure.csv": "cycle,sum_ddg,sigma\\nA-B-C,0.4,0.2\\n"})
    'PASS'
    >>> try_out(cycles_close, {"cycle_closure.csv": "cycle,sum_ddg,sigma\\nA-B-C,2.4,0.2\\n"})
    'FAIL'
    """
    cycles, _ = _cycles(project)
    if not cycles:
        return Result(UNTESTABLE, "no closed loop: no *cycle*closure*.csv, and no loop in a table of transformations")
    open_ones = [c for c in cycles if not abs(c.left_over) <= max(1.0, 2 * c.error)]
    if not open_ones:
        worst = max(cycles, key=lambda c: abs(c.left_over))
        return Result(PASS, f"all {len(cycles)} loops close, the largest rest is {worst.left_over:.2f} kcal/mol")
    worst = max(open_ones, key=lambda c: abs(c.left_over))
    return Result(
        FAIL,
        f"{len(open_ones)} of {len(cycles)} loops do not close. {worst.name} leaves {worst.left_over:.2f} kcal/mol, "
        f"and {max(1.0, 2 * worst.error):.2f} would be fine",
    )


CHECKS = [
    Check(
        id="alch-02",
        question="Was every transformation run at least 3 times?",
        severity="must",
        section="§8.7, §12",
        fn=enough_repeats,
        measures="*edges*.csv or .tsv with n_repeats, or the raw report of OpenFE",
    ),
    Check(
        id="alch-05",
        question="Are the equilibration and correlated samples removed before the free energy is estimated?",
        severity="must",
        section="§8.1, §8.2",
        fn=samples_are_decorrelated,
        measures="*.py and *.ipynb that import pymbar or alchemlyb",
    ),
    Check(
        id="alch-13",
        question="Does the network of transformations have closed loops?",
        severity="should",
        section="§7.1.1, §12",
        fn=network_has_cycles,
        measures="*edges*.csv or .tsv with both ligands, or *cycle*closure*.csv",
    ),
    Check(
        id="alch-15",
        question="Do neighbouring lambda windows overlap by at least 0.03?",
        severity="must",
        section="§8.5",
        fn=windows_overlap,
        measures="*overlap*.csv, one overlap matrix per leg",
    ),
    Check(
        id="alch-16",
        question="Is every standard error at most 1 kcal/mol, and every difference at most 15 kcal/mol?",
        severity="must",
        section="§12",
        fn=results_are_reliable,
        measures="*edges*.csv or .tsv with a ddg and its standard error",
    ),
    Check(
        id="alch-17",
        question="Does every closed loop add up to zero, within the larger of 1 kcal/mol and 2 standard errors?",
        severity="must",
        section="§8.5. The limit is our own rule of thumb",
        fn=cycles_close,
        measures="*cycle*closure*.csv, or *edges*.csv or .tsv with both ligands",
    ),
]
