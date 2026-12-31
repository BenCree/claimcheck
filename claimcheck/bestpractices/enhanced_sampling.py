"""Replica exchange: do the replicas really move between the states?

From Hénin et al., "Enhanced Sampling Methods for Molecular Dynamics Simulations", version 1.0 (2022). The
sections are those of that paper.
"""

from __future__ import annotations

from claimcheck.bestpractices import Check, Context, Paper, Result, at_least
from claimcheck.bestpractices._files import matrix

PAPER = Paper(
    slug="enhanced_sampling",
    title="Enhanced Sampling Methods for Molecular Dynamics Simulations",
    authors="Hénin, Lelièvre, Shirts, Valsson, Delemotte",
    url="https://livecomsjournal.org/index.php/livecoms/article/view/v4i1e1583",
    doi="10.33011/livecoms.4.1.1583",
    year="2022",
    scope="Simulations that visit several temperatures or lambda states.",
)


def replicas_move(project: Context) -> Result:
    """Replicas that stay in their state gain nothing from the exchange.

    The transition matrix says how often an exchange led from one state to another. Its diagonal is the share of
    attempts that led nowhere. openmmtools gives the matrix as `generate_mixing_statistics().transition_matrix`.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(replicas_move, {"run_1/mixing.csv": "0.6,0.4,0\\n0.4,0.2,0.4\\n0,0.4,0.6\\n"})
    'PASS'
    >>> try_out(replicas_move, {"run_1/mixing.csv": "0.9,0.1,0\\n0.1,0.8,0.1\\n0,0.1,0.9\\n"})
    'FAIL'
    """
    found = []
    # Not *transition*.csv: a Markov model has such a table too, and there a high diagonal is fine.
    for path in project.find("*mixing*.csv", "*exchange*.csv"):
        rows = matrix(path)
        # The file may hold shares or counts, so every row is compared with its own sum.
        moved = [1 - row[i] / sum(row) for i, row in enumerate(rows) if sum(row) > 0]
        if moved:
            # The first and the last state have only one neighbour and move less, so the average counts.
            found.append((sum(moved) / len(moved), project.name(path)))
    return at_least(
        0.3,
        found,
        "share of the exchange attempts that move a replica",
        "no transition matrix of a replica exchange (a square table of numbers, *mixing*.csv)",
    )


CHECKS = [
    Check(
        id="es-07",
        question="Do the replicas move to another state in at least 30 % of the attempts?",
        severity="should",
        section="§8.1.1",
        fn=replicas_move,
        measures="*mixing*.csv or *exchange*.csv, one transition matrix per run",
    ),
]
