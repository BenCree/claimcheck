"""Monte Carlo: were enough moves accepted?

From Hatch et al., "Best Practices for Developing Monte Carlo Methodologies in Molecular Simulations", version 1.0
(2025). The sections are those of that paper.
"""

from __future__ import annotations

from claimcheck.bestpractices import Check, Context, Paper, Result, at_least
from claimcheck.bestpractices._files import json_object, number

PAPER = Paper(
    slug="monte_carlo",
    title="Best Practices for Developing Monte Carlo Methodologies in Molecular Simulations",
    authors="Hatch, Corti, Kofke, Shen",
    url="https://livecomsjournal.org/index.php/livecoms/article/view/v6i1e3289",
    doi="10.33011/livecoms.6.1.3289",
    year="2025",
    scope="Monte Carlo runs, such as the insertion and deletion of water.",
)


def enough_accepted_moves(project: Context) -> Result:
    """A Monte Carlo run only changes when a move is accepted.

    The example in the paper splits the number of particles into 100 blocks to get its error. A run with fewer
    than 100 accepted moves cannot fill them: most blocks would repeat the one before.

    Examples
    --------
    >>> from claimcheck.bestpractices import try_out
    >>> try_out(enough_accepted_moves, {"run_1/timing.json": '{"moves_attempted": 50000, "moves_accepted": 2500}'})
    'PASS'
    >>> try_out(enough_accepted_moves, {"run_1/timing.json": '{"moves_attempted": 50000, "moves_accepted": 12}'})
    'FAIL'
    """
    found = []
    for path in project.find("*timing*.json", "*moves*.json", "*gcmc*.json"):
        for name, value in json_object(path).items():
            accepted = number(value)
            if name.lower().endswith("moves_accepted") and accepted is not None:
                found.append((accepted, project.name(path)))
    return at_least(
        100, found, "accepted moves of each run", "no JSON file of a run (*timing*.json) that gives moves_accepted"
    )


CHECKS = [
    Check(
        id="mc-03",
        question="Did every Monte Carlo run accept at least 100 moves?",
        severity="must",
        section="§12.2.1. The limit is our own rule of thumb",
        fn=enough_accepted_moves,
        measures="*timing*.json, *moves*.json or *gcmc*.json with moves_accepted",
    ),
]
