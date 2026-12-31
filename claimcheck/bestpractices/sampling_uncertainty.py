"""Averages from a simulation: has it settled, and how much do the numbers really say?

From Grossfield et al., "Best Practices for Quantification of Uncertainty and Sampling Quality in Molecular
Simulations", version 1.0 (2018). The sections are those of that paper.

The checks read the log that a simulation writes while it runs. OpenMM writes it with its `StateDataReporter`,
saved as `state.csv` or `md_log.txt`. For GROMACS, `gmx energy -f ener.edr -o energy.xvg` makes one.
"""

from __future__ import annotations

import re
from pathlib import Path
from statistics import fmean, stdev

from claimcheck.bestpractices import FAIL, PASS, UNTESTABLE, Check, Context, Paper, Result, at_most
from claimcheck.bestpractices._files import column, json_object, number, numbers, table, xvg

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

#: Shorter logs say nothing about a drift.
FEWEST_POINTS = 8

NO_LOG = "no log of a simulation (*state*.csv or md_log* from OpenMM, energy*.xvg from GROMACS)"


def _logs(project: Context) -> list[tuple[Path, list[dict[str, str]]]]:
    """The log of each simulation, as a table with one row per saved time."""
    logs = [(path, table(path)) for path in project.find("*state*.csv", "md_log*")]
    logs += [(path, xvg(path)) for path in project.find("energy*.xvg")]
    return [(path, rows) for path, rows in logs if any(column(rows, quantity) for quantity in QUANTITIES)]


def independent_samples_recorded(project: Context) -> Result:
    """Say how many independent samples an average rests on, not how many frames were saved.

    Frames that follow each other closely are nearly the same, so a thousand frames can be worth twenty samples.
    The number belongs next to the results, in a `readouts.json`, under a name such as `n_eff`.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(independent_samples_recorded, {"run_1/readouts.json": '{"rmsd": 1.2, "n_eff": 45}'})
    'PASS'
    >>> try_out(independent_samples_recorded, {"run_1/readouts.json": '{"rmsd": 1.2, "n_frames": 1000}'})
    'FAIL'
    """
    names = re.compile(r"n_ind|n_?eff|tau|corr(elation)?_time|stat(istical)?_ineff", re.IGNORECASE)
    paths = project.find("*readouts*.json")
    if not paths:
        return Result(UNTESTABLE, "no *readouts*.json with the averages of a simulation")
    without = [path for path in paths if not any(names.search(key) for key in json_object(path))]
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
    half = len(values) // 2
    return abs(fmean(values[half:]) - fmean(values[:half])) / stdev(values)


def nothing_drifts(project: Context) -> Result:
    """Energy, temperature, volume and density have to jump around a fixed value, not run away.

    The run is cut in two, and the averages of the halves are compared. They may differ by one standard
    deviation of the series at most. That limit is a rule of thumb of this package.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> head = "Time (ps),Density (g/mL)\\n"
    >>> steady = "".join(f"{t},{1.01 + 0.01 * (t % 2)}\\n" for t in range(20))
    >>> rising = "".join(f"{t},{0.90 + 0.01 * t}\\n" for t in range(20))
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
    simulation. The first time in the log has to come after it.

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
        times = numbers(rows, column(rows, r"^time"))
        said = [json_object(note).get("equil_ps") for note in sorted(path.parent.glob("*.json"))]
        lengths = [length for length in map(number, said) if length is not None]
        if not times or not lengths:
            continue
        if 0 < lengths[0] <= times[0]:
            good += 1
        else:
            bad.append(f"{project.name(path)} starts at {times[0]:g} ps, equilibration {lengths[0]:g} ps")
    if bad:
        return Result(
            FAIL, f"{len(bad)} of {good + len(bad)} logs still hold the equilibration, or had none: {bad[0]}"
        )
    if not good:
        return Result(UNTESTABLE, "no log of a simulation with a JSON file next to it that gives equil_ps")
    return Result(PASS, f"all {good} logs start after the equilibration")


CHECKS = [
    Check(
        id="unc-02",
        question="Is the number of independent samples recorded with every average?",
        severity="must",
        section="§7.3.1",
        fn=independent_samples_recorded,
        measures="*readouts*.json with n_eff",
    ),
    Check(
        id="unc-10",
        question="Do energy, temperature, volume and density stay put, "
        "with halves at most 1 standard deviation apart?",
        severity="must",
        section="§2, §4.1. The limit is our own rule of thumb",
        fn=nothing_drifts,
        measures="*state*.csv or md_log* (OpenMM), energy*.xvg (GROMACS)",
    ),
    Check(
        id="unc-11",
        question="Is the equilibration left out of the averages?",
        severity="must",
        section="§2, §5",
        fn=equilibration_is_cut,
        measures="the same logs, and equil_ps in a JSON file next to them",
    ),
]
