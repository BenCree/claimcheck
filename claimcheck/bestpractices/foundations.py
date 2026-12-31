"""The basic settings of a molecular dynamics run.

From Braun et al., "Best Practices for Foundations in Molecular Simulations", version 1.0 (2018). The sections
are those of that paper.

The checks read settings files of GROMACS (`.mdp`) and systems saved by OpenMM (`system.xml`).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from claimcheck.bestpractices import FAIL, PASS, UNTESTABLE, Check, Context, Paper, Result
from claimcheck.bestpractices._files import mdp, number, text_of

PAPER = Paper(
    slug="foundations",
    title="Best Practices for Foundations in Molecular Simulations",
    authors="Braun, Gilmer, Mayes, Mobley, Monroe, Prasad, Zuckerman",
    url="https://livecomsjournal.org/index.php/livecoms/article/view/v1i1e5957",
    doi="10.33011/livecoms.1.1.5957",
    year="2018",
    scope="Settings of all-atom molecular dynamics.",
)

NO_SETTINGS = "no settings of a GROMACS run (.mdp)"


def _gromacs_runs(project: Context) -> list[tuple[Path, dict[str, str], float, float]]:
    """The settings file, the settings, the step in fs and the length in ps of each all-atom run in GROMACS."""
    runs = []
    for path in project.find("*.mdp"):
        settings = mdp(path)
        # Without these lines GROMACS takes the leap-frog integrator, steps of 1 fs, and no steps at all.
        step = (number(settings.get("dt", "0.001")) or 0) * 1000
        steps = number(settings.get("nsteps", "0")) or 0
        moves_in_time = settings.get("integrator", "md").startswith(("md", "sd", "bd"))
        # A step of 10 fs or more is only possible with coarse-grained beads. They follow other rules.
        if moves_in_time and steps and 0 < step < 10:
            # A run with -1 steps goes on until somebody stops it.
            runs.append((path, settings, step, math.inf if steps < 0 else steps * step / 1000))
    return runs


def _verdict(good: list[str], bad: list[str], missing: str, all_good: str) -> Result:
    """`FAIL` with the first bad case, `PASS` if there are only good ones, and `UNTESTABLE` if there are none."""
    if bad:
        return Result(FAIL, f"{len(bad)} of {len(good) + len(bad)}: {bad[0]}")
    return Result(PASS, f"{all_good} ({len(good)} files)") if good else Result(UNTESTABLE, missing)


def charges_are_summed(project: Context) -> Result:
    """Charges act over long distances, so in a periodic box they need an Ewald sum such as PME.

    A plain cutoff leaves out most of the interaction. In GROMACS it is what you get if `coulombtype` is missing.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(charges_are_summed, {"md.mdp": "integrator = md\\nnsteps = 5000\\ncoulombtype = PME\\n"})
    'PASS'
    >>> try_out(charges_are_summed, {"md.mdp": "integrator = md\\nnsteps = 5000\\n"})
    'FAIL'
    """
    good: list[str] = []
    bad: list[str] = []
    for path, settings, _, _ in _gromacs_runs(project):
        if settings.get("pbc") == "no":
            continue
        kind = settings.get("coulombtype", "cut-off")
        # Other choices, such as a reaction field, are left alone. The paper does not mention them.
        if kind.startswith(("pme", "p3m", "ewald")):
            good.append(project.name(path))
        elif kind.startswith("cut"):
            bad.append(f"{project.name(path)} has coulombtype = {kind}")
    for path in project.find("*system*.xml"):
        force = re.search(r'<Force [^>]*type="NonbondedForce"[^>]*>', text_of(path))
        method = re.search(r'\bmethod="(\d)"', force[0]) if force else None
        # OpenMM numbers the methods. 0 and 1 are for a molecule without a box, 2 is a plain cutoff, and 3 to 5
        # are Ewald sums.
        if method and method[1] in "345":
            good.append(project.name(path))
        elif method and method[1] == "2":
            bad.append(f"{project.name(path)} has a plain cutoff")
    return _verdict(good, bad, f"{NO_SETTINGS}, and no system.xml from OpenMM", "an Ewald sum in every periodic run")


def production_has_right_ensemble(project: Context) -> Result:
    """Berendsen coupling is fine to settle a system, but the numbers have to come from a run without it.

    It pulls the temperature or the pressure towards the target and squeezes out the natural fluctuations. Take
    `v-rescale` and `C-rescale` or `Parrinello-Rahman` for the production run. The longest run in the project
    counts as the production run.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> settle = "nsteps = 1000\\ntcoupl = berendsen\\n"
    >>> try_out(production_has_right_ensemble, {"nvt.mdp": settle, "md.mdp": "nsteps = 90000\\ntcoupl = v-rescale\\n"})
    'PASS'
    >>> try_out(production_has_right_ensemble, {"nvt.mdp": settle, "md.mdp": "nsteps = 90000\\ntcoupl = Berendsen\\n"})
    'FAIL'
    """
    runs = _gromacs_runs(project)
    longest = max((length for *_, length in runs), default=0)
    good: list[str] = []
    bad: list[str] = []
    for path, settings, _, length in runs:
        if length < longest:
            continue
        # The stochastic integrators keep the temperature themselves, and GROMACS then ignores tcoupl.
        keys = ["pcoupl"] if settings.get("integrator", "md").startswith(("sd", "bd")) else ["tcoupl", "pcoupl"]
        wrong = [key for key in keys if settings.get(key) == "berendsen"]
        (bad if wrong else good).append(f"{project.name(path)} has {' and '.join(wrong)} = Berendsen")
    return _verdict(good, bad, NO_SETTINGS, "no Berendsen coupling in the longest runs")


def step_is_short_enough(project: Context) -> Result:
    """The time step has to follow the fastest motion, with about ten steps for one swing.

    A bond between carbon and hydrogen swings once in 11 fs, so with free bonds 1 fs is the limit. With those
    bonds held fixed, 2 fs is common, and heavier hydrogens allow 4 fs. A settings file does not say how heavy
    they are, so with fixed bonds everything up to 4 fs passes. GROMACS leaves the bonds free unless
    `constraints` says otherwise.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(step_is_short_enough, {"md.mdp": "dt = 0.002\\nnsteps = 5000\\nconstraints = h-bonds\\n"})
    'PASS'
    >>> try_out(step_is_short_enough, {"md.mdp": "dt = 0.002\\nnsteps = 5000\\n"})
    'FAIL'
    """
    good: list[str] = []
    bad: list[str] = []
    for path, settings, step, _ in _gromacs_runs(project):
        bonds_are_free = settings.get("constraints", "none") == "none"
        limit = 1 if bonds_are_free else 4
        bonds = "free" if bonds_are_free else "fixed"
        # The tiny extra is for rounding: 0.001 ps times 1000 is not exactly 1.
        (good if step <= limit + 1e-9 else bad).append(
            f"{project.name(path)} has steps of {step:g} fs with {bonds} bonds to hydrogen, "
            f"and {limit} fs is the limit"
        )
    return _verdict(good, bad, NO_SETTINGS, "the step fits the bonds in every run")


CHECKS = [
    Check(
        id="found-01",
        question="Are charges in a periodic box treated with an Ewald sum (PME), not with a plain cutoff?",
        severity="must",
        section="§3.4.1, §4.7",
        fn=charges_are_summed,
        measures="*.mdp (GROMACS), *system*.xml (OpenMM)",
    ),
    Check(
        id="found-08",
        question="Is the production run free of Berendsen temperature and pressure coupling?",
        severity="must",
        section="§4.4.3, §4.5.3",
        fn=production_has_right_ensemble,
        measures="*.mdp (GROMACS)",
    ),
    Check(
        id="found-19",
        question="Is the time step at most 1 fs with free bonds to hydrogen, and at most 4 fs with fixed ones?",
        severity="must",
        section="§4.6.4",
        fn=step_is_short_enough,
        measures="*.mdp (GROMACS)",
    ),
]
