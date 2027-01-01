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
from pathlib import Path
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
NO_TABLE = "no table (*edges* or *ddg*, .csv or .tsv) in kcal/mol, kJ/mol or kT"

#: The columns with the two ligands: ligand_i and ligand_j from OpenFE, or ligand_a, lig_b, state_a and so on.
FIRST_LIGAND = r"^(ligand|lig|state)_?(i|a|1)$"
SECOND_LIGAND = r"^(ligand|lig|state)_?(j|b|2)$"

#: What stands in the names of the columns that come from an experiment.
MEASURED = r"exp|meas|(?<![a-z])(obs|ref|lit)"

#: The words for a standard error. A column called std is none, because it holds the scatter of the repeats.
STANDARD_ERROR = {"err", "error", "se", "sem", "sigma", "stderr", "unc", "uncert", "uncertainty"}

#: The words that may stand beside ddg, also in the name of its error: ddg_calc_err. With any other word or number in
#: its name, as in ddg_exp, ddg_1 or err_abs, a column holds something else.
HARMLESS = {"ddg", "calc", "calculated", "fep", "mean", "avg", "average", "pred", "predicted"}

#: The protein, if a table holds several. Two of them can share the name of a ligand: CDK2 and MCL1 both have a 26.
TARGET = r"^(target|protein|receptor|system)(.?(name|id))?$"

#: What a line begins with if it sums up others. pandas writes some of these below a table.
SUMMARY = r"(count|sum|total|mean|average|avg|median|std|sd|sem|min|max)$"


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


#: How many kcal/mol there are in one of each unit. For kT, which pymbar and alchemlyb use, that is at 298 K.
IN_KCAL = {"kcal|kilocal": 1.0, "kj|kiloj": 1 / 4.184, r"(?<!\d)k_?b?\W?t(?![a-z])": 0.593}

#: What does not count as a word: a unit such as kcal/mol or kJ mol-1, the direction in DDG(i->j), and the "standard"
#: of a standard error.
NO_WORD = (
    rf"(?<![a-z])({'|'.join(IN_KCAL)})([\W_]*(per[\W_]*)?mole?)?([\W_]*-1)?"
    r"|\(\w+->\w+\)|(standard|std)(?=[\W_]*err)"
)


def _words(name: str | None) -> set[str]:
    """The words, numbers and signs in the name of a column, without its unit."""
    return set(re.findall(r"[^\W\d_]+|\d+|[%|]", re.sub(NO_WORD, " ", (name or "").lower())))


def _named(rows: list[dict[str, str]], words: set[str]) -> str | None:
    """The column with one of these words in its name, if there is just one and its whole name is understood.

    Examples
    --------
    >>> _named([{"ddg_1": "1.1", "ddg_exp": "1.3", "DDG(i->j) (kcal/mol)": "1.2"}], {"ddg"})
    'DDG(i->j) (kcal/mol)'
    """
    names = []
    for name in rows[0] if rows else ():
        found = _words(name)
        # The error of a mean is called ddg_mean_err. A mean_err can be the mean of several errors.
        known = words | HARMLESS if "ddg" in found else words
        # pandas calls the second of two columns with the name err err.1.
        if found & words and found <= known and f"{name}.1" not in rows[0]:
            names.append(name)
    return names[0] if len(names) == 1 else None


def _factor(text: str) -> float | None:
    """How many kcal/mol there are in one of the unit that a text names, or None if it names none of these."""
    for unit, factor in IN_KCAL.items():
        if re.search(rf"(?<![a-z])({unit})", text.lower()):
            return factor
    return None


def _to_kcal(project: Context, path: Path, name: str) -> tuple[float, str] | None:
    """What turns the numbers of a column into kcal/mol, and what to say about it if that is a guess.

    The unit stands in the header, or in `context.toml`, which has one for every column that a claim uses. If that
    is some other unit, there is no answer.
    """
    in_header = _factor(name)
    if in_header is not None:
        return in_header, ""
    said = [v for v in project.declared.get("variables", []) if v.get("name") == name and v.get("unit")]
    # Another table can have a column with the same name, so the unit of the dataset with this file comes first.
    datasets = [
        d.get("id")
        for d in project.declared.get("datasets", [])
        if path in [project.root / str(file) for file in d.get("files", [])]
    ]
    own = [str(v["unit"]) for v in said if v.get("dataset") in datasets]
    # A table that is in no dataset can be the original of one that is, and then it has the same unit.
    units = own or [str(v["unit"]) for v in said] or ["kcal/mol"]
    factor = _factor(units[0])
    if factor is None or any(_factor(unit) != factor for unit in units):
        return None
    return factor, "" if own else f", read as {units[0]}"


def _tables(project: Context) -> Iterator[tuple[Path, list[dict[str, str]]]]:
    """The tables in which every line names its transformation.

    A line without a name holds a mean, a second header, or what is left of merged cells. Nobody can tell which, so a
    table with such a line is left out.
    """
    for path in project.find(*EDGE_TABLES):
        rows = table(path)
        names = [name for name in (column(rows, c) for c in (TARGET, FIRST_LIGAND, SECOND_LIGAND)) if name]
        # Some tables have neither a target nor ligands, but the first column always names the line.
        names += [*rows[0]][:1] if rows else []
        if all(row[name] and not re.match(SUMMARY, row[name], re.IGNORECASE) for row in rows for name in names):
            yield path, rows


def _edge_tables(project: Context) -> dict[str, list[Edge]]:
    """The transformations in each table that has a calculated difference and its standard error.

    A table with several targets counts as one table for each of them.
    """
    tables: dict[str, list[Edge]] = {}
    for path, rows in _tables(project):
        # Beside a measurement, a column called error is the distance to it.
        distance = {"error"} if column(rows, MEASURED) else set()
        ddg, error = _named(rows, {"ddg"}), _named(rows, STANDARD_ERROR - distance)
        if ddg is None or error is None or (known := _to_kcal(project, path, ddg)) is None:
            continue
        unit, remark = known
        # If another column has a different unit, nobody can tell which one the standard error has.
        others = [_to_kcal(project, path, name) for name in rows[0] if name]
        if any(other and not other[1] and other[0] != unit for other in others):
            continue
        first, second, target = (column(rows, name) for name in (FIRST_LIGAND, SECOND_LIGAND, TARGET))
        for row in rows:
            size, spread = number(row[ddg]), number(row[error])
            # An edge that failed has no number.
            if size is None or spread is None:
                continue
            ligands = (row[first], row[second]) if first and second else None
            name = " to ".join(ligands) if ligands else next(iter(row.values()))
            place = project.name(path) + (f" ({row[target]})" if target else "") + remark
            tables.setdefault(place, []).append(Edge(name, ligands, size * unit, spread * unit))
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
        # Nothing leads to a ligand that is new, and a reference against itself is no loop.
        way_back = _way(links, second, first) if first in links and first != second else None
        if way_back is None:
            # This edge closes nothing yet. The way back has the opposite sign.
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
        total, error = column(rows, "^(sum|closure)"), _named(rows, STANDARD_ERROR)
        if total is None or (known := _to_kcal(project, path, total)) is None:
            continue
        # Without a standard error the limit is 1 kcal/mol. One whose name is not understood can allow more.
        if error is None and any(_words(name) & STANDARD_ERROR for name in rows[0] if name != total):
            continue
        unit, remark = known
        for row in rows:
            left_over = number(row[total])
            if left_over is not None:
                name = f"{next(iter(row.values()))} in {project.name(path)}{remark}"
                spread = number(row[error]) if error else None
                found.append(Cycle(name, left_over * unit, (spread or 0.0) * unit))
    if found:
        return found, True
    # Otherwise the loops follow from the ligand pairs. A pair that comes twice means that the table holds
    # several runs or methods, and a loop through both would mean nothing, so such a table is left out.
    networks = {
        file: edges
        for file, edges in _edge_tables(project).items()
        if all(e.ligands for e in edges) and len({frozenset(e.ligands or ()) for e in edges}) == len(edges)
    }
    found = [c._replace(name=f"{c.name} in {file}") for file, edges in networks.items() for c in _cycles_in(edges)]
    return found, bool(networks)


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
    for path, rows in _tables(project):
        first, second = column(rows, FIRST_LIGAND), column(rows, SECOND_LIGAND)
        repeats, leg = column(rows, r"^n_?(repeats|replicates)"), column(rows, "^leg$")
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
_ESTIMATOR = re.compile(r'^[ \t]*"?(import|from)\s+(pymbar|alchemlyb)\b', re.MULTILINE)

#: The names of the functions in pymbar and alchemlyb that deal with correlated samples. The workflows of alchemlyb do
#: that by themselves.
_DECORRELATION = re.compile(
    r"statistical[_ ]?inefficiency|detect_?equilibration|equilibrium_detection|subsample_?correlated"
    r"|decorrelat|autocorrelation|alchemlyb(\.| import )workflows",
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
        return Result(UNTESTABLE, f"{NO_TABLE} with both ligands, a ddg and its standard error, and no pair twice")
    if cycles:
        return Result(PASS, f"{len(cycles)} independent closed loops, the first is {cycles[0].name}")
    # Before this warns, it looks at the pairs of all tables together, whatever else stands there. A loop that only
    # shows up now is no answer: a number or its unit can be missing, or it leads through two networks.
    pairs: dict[frozenset[str], Edge] = {}
    for path in project.find(*EDGE_TABLES):
        rows = table(path)
        first, second = column(rows, FIRST_LIGAND), column(rows, SECOND_LIGAND)
        if first and second:
            found = [(row[first], row[second]) for row in rows if row[first] and row[second]]
            pairs |= {frozenset(pair): Edge("", pair, 0, 0) for pair in found}
    if any(_cycles_in(list(pairs.values()))):
        return Result(UNTESTABLE, "all pairs of ligands together form a closed loop, but it cannot be added up")
    return Result(FAIL, "no closed loop in the network, so its results cannot be checked against each other")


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
        # Each row of this matrix adds up to 1. Another table with such a name, say of orbitals, does not count.
        if any(abs(sum(row) - 1) > 0.1 for row in values):
            continue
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
    missing = f"{NO_TABLE} with a ddg and its standard error"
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
        return Result(
            UNTESTABLE,
            "no closed loop that can be added up, neither in a *cycle*closure*.csv nor in a table of transformations",
        )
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
        measures="*edges* or *ddg*, .csv or .tsv, with n_repeats, or the raw report of OpenFE",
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
        measures="*edges* or *ddg*, .csv or .tsv, with both ligands, or *cycle*closure*.csv",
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
        measures="*edges* or *ddg*, .csv or .tsv, with a ddg and its standard error",
    ),
    Check(
        id="alch-17",
        question="Does every closed loop add up to zero, within the larger of 1 kcal/mol and 2 standard errors?",
        severity="must",
        section="§8.5. The limit is our own rule of thumb",
        fn=cycles_close,
        measures="*cycle*closure*.csv, or *edges* or *ddg*, .csv or .tsv, with both ligands",
    ),
]
