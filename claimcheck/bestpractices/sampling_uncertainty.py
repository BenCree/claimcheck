"""Averages from a simulation: has it settled, and how much do the numbers really say?

From Grossfield et al., "Best Practices for Quantification of Uncertainty and Sampling Quality in Molecular
Simulations", version 1.0 (2018). The sections are those of that paper.

The checks read the log that a simulation writes while it runs. OpenMM writes it with its `StateDataReporter`,
saved as `state.csv` or `md_log.txt`. For GROMACS, `gmx energy -f ener.edr -o energy.xvg` makes one.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from pathlib import Path

from claimcheck.bestpractices import FAIL, PASS, UNTESTABLE, Check, Context, Paper, Result, at_most
from claimcheck.bestpractices._files import column, json_object, number, numbers, table, text_of, xvg

PAPER = Paper(
    slug="sampling_uncertainty",
    title="Best Practices for Quantification of Uncertainty and Sampling Quality in Molecular Simulations",
    authors="Grossfield, Patrone, Roe, Schultz, Siderius, Zuckerman",
    url="https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5067",
    doi="10.33011/livecoms.1.1.5067",
    year="2018",
    scope="Averages and their uncertainty from molecular dynamics and Monte Carlo runs.",
)

#: What to look at in a log: OpenMM and GROMACS both start these names in the same way.
QUANTITIES = ("^potential", "^(kinetic )?temperature", "^(box )?volume", "^density")

#: The time in a log. A table without it, or without the number of the step, is no log.
TIME = r"^time.*[ (_[]ps"

#: The names of logs that are meant to change, and of their folders: a minimisation, heating, equilibration.
SETTLING = re.compile(r"(?<![a-z])(em(?![a-z])|minim|heat|anneal|equil)", re.IGNORECASE)

#: Shorter logs say nothing about a drift. Rows that are saved shortly after each other are nearly the same, and then
#: the halves of a steady run can lie far apart by pure chance. If neighbours have a correlation of 0.8, that
#: happens to every fifth log with 50 rows, and to one in a hundred with 200.
FEWEST_POINTS = 200

NO_LOG = (
    f"no log of a production run with {FEWEST_POINTS} rows or more "
    "(*state*.csv or md_log* from OpenMM, energy*.xvg from GROMACS)"
)


def _logs(project: Context) -> Iterator[tuple[Path, list[dict[str, str]]]]:
    """The log of each simulation, as a table with one row per saved time.

    They come one by one, because all logs of a large project together can need more memory than there is.
    """
    files = [(path, table) for path in project.find("*state*.csv", "md_log*")]
    files += [(path, xvg) for path in project.find("energy*.xvg")]
    for path, reader in files:
        if SETTLING.search(project.name(path)):
            continue
        rows = reader(path)
        if column(rows, TIME, "^step") and any(column(rows, quantity) for quantity in QUANTITIES):
            yield path, rows


def independent_samples_recorded(project: Context) -> Result:
    """Say how many independent samples an average rests on, not how many frames were saved.

    Frames that follow each other closely are nearly the same, so a thousand frames can be worth twenty samples.
    The number belongs next to the results, in a `readouts.json`, under a name such as `n_eff`. It can stand there
    once, or beside each average.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(independent_samples_recorded, {"run_1/readouts.json": '{"rmsd": 1.2, "n_eff": 45}'})
    'PASS'
    >>> try_out(independent_samples_recorded, {"run_1/readouts.json": '{"rmsd": 1.2, "n_frames": 1000}'})
    'FAIL'
    """
    # The name of a value, at any depth: a text in quotes, and then a colon. The short words have to stand alone,
    # because `run_index` has an n_ind in it, and `mutation_effect` an n_eff.
    words = r"(?<![a-z])(n_ind|n_?eff|tau(?!to))|corr(elation)?_time|stat(istical)?_ineff"
    names = re.compile(rf'"[^"\n]*({words})[^"\n]*"\s*:', re.IGNORECASE)
    paths = [path for path in project.find("readouts.json") if json_object(path)]
    if not paths:
        return Result(UNTESTABLE, "no readouts.json with the averages of a simulation")
    without = [path for path in paths if not names.search(text_of(path))]
    if without:
        return Result(
            FAIL,
            f"{len(without)} of {len(paths)} do not say how many independent samples they have "
            f"({project.name(without[0])}). Add n_eff",
        )
    return Result(PASS, f"all {len(paths)} say how many independent samples their averages have")


def _drift(values: list[float]) -> float:
    """How far the second half of a series lies from the first, compared with how much the series jumps around.

    Noise around a fixed value gives about 0, and a straight line gives 1.7.

    Examples
    --------
    >>> round(_drift([1, 2, 1, 2, 1, 2, 1, 2]), 2), round(_drift(list(range(1000))), 2)
    (0.0, 1.73)
    """
    # Not with the module `statistics`. A script of the project can have that name, and Python would run it instead.
    half = len(values) // 2
    first, second, average = (sum(part) / len(part) for part in (values[:half], values[half:], values))
    return abs(second - first) / math.sqrt(sum((x - average) ** 2 for x in values) / (len(values) - 1))


def nothing_drifts(project: Context) -> Result:
    """Energy, temperature, volume and density have to jump around a fixed value, not run away.

    The run is cut in two, and the averages of the halves are compared. They may differ by one standard
    deviation of the series at most. That limit is a rule of thumb of this package.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> head = "Time (ps),Density (g/mL)\\n"
    >>> steady = "".join(f"{t},{1.01 + 0.01 * (t % 2)}\\n" for t in range(200))
    >>> rising = "".join(f"{t},{0.90 + 0.01 * t}\\n" for t in range(200))
    >>> try_out(nothing_drifts, {"run_1/state.csv": head + steady})
    'PASS'
    >>> try_out(nothing_drifts, {"run_1/state.csv": head + rising})
    'FAIL'
    """
    found = []
    for path, rows in _logs(project):
        for quantity in QUANTITIES:
            name = column(rows, quantity)
            values = numbers(rows, name)
            # A value that never changes, such as the volume of a run in a fixed box, cannot drift.
            if len(values) >= FEWEST_POINTS and max(values) > min(values):
                found.append((_drift(values), f"{name} in {project.name(path)}"))
    return at_most(1.0, found, "drift between the halves of a run, in standard deviations", NO_LOG)


def equilibration_is_cut(project: Context) -> Result:
    """The part of a run in which it still settles does not belong in an average.

    A JSON file next to the log says how long that part was, as `equil_ps`, counted from the start of the
    simulation. The first time in the log has to come after it. A log that starts at zero gets no answer: its
    clock may have been set back, or a script cuts the equilibration out of it later.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> log = "Time (ps),Density (g/mL)\\n1100,1.01\\n1200,1.02\\n"
    >>> try_out(equilibration_is_cut, {"run/state.csv": log, "run/receipt.json": '{"equil_ps": 1000}'})
    'PASS'
    >>> try_out(equilibration_is_cut, {"run/state.csv": log, "run/receipt.json": '{"equil_ps": 2000}'})
    'FAIL'
    """
    good, bad = 0, []
    for path, rows in _logs(project):
        times = numbers(rows, column(rows, TIME))
        notes = [project.readable(note) for note in sorted(path.parent.glob("*.json")) if note.is_file()]
        said = [json_object(note).get("equil_ps") for note in notes]
        # A length of 0 says nothing, because the equilibration can have been a simulation of its own.
        lengths = [length for length in map(number, said) if length and length > 0]
        # The first row can come one interval after the zero. Times are rounded, so allow half an interval more.
        if not lengths or len(times) < 2 or times[0] <= 1.5 * (times[1] - times[0]):
            continue
        if lengths[0] <= times[0]:
            good += 1
        else:
            bad.append(f"{project.name(path)} starts at {times[0]:g} ps, equilibration {lengths[0]:g} ps")
    if bad:
        return Result(FAIL, f"{len(bad)} of {good + len(bad)} logs still hold the equilibration: {bad[0]}")
    if not good:
        return Result(
            UNTESTABLE, "no log that starts later than at zero and has a JSON file next to it that gives equil_ps"
        )
    return Result(PASS, f"all {good} logs start after the equilibration")


CHECKS = [
    Check(
        id="unc-02",
        question="Is the number of independent samples recorded with every average?",
        severity="must",
        section="§7.3.1",
        fn=independent_samples_recorded,
        measures="readouts.json with n_eff",
    ),
    Check(
        id="unc-10",
        question="Do energy, temperature, volume and density stay put, "
        "with halves at most 1 standard deviation apart?",
        severity="must",
        section="§2, §4.1. The limit is our own rule of thumb",
        fn=nothing_drifts,
        measures=f"*state*.csv or md_log* (OpenMM), energy*.xvg (GROMACS), with {FEWEST_POINTS} rows or more",
    ),
    Check(
        id="unc-11",
        question="Is the equilibration left out of the averages?",
        severity="must",
        section="§2, §5",
        fn=equilibration_is_cut,
        measures="the same logs, and equil_ps, counted from the start of the simulation, in a JSON file beside them",
    ),
]
