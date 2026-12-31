"""A small made-up project for the tests of the figures: data, a context.toml and verdicts written by hand.

The verdicts are not computed, so a change in the statistics cannot break a test of a figure. The points come from
whole numbers and one division each, so every computer draws the same ones.
"""

from __future__ import annotations

import json
from pathlib import Path


def pairs(n: int) -> list[tuple[float, float]]:
    """n points that are the same in every run."""
    return [(((i * 37) % 101) / 10.0, ((i * i * 13) % 97) / 9.0 + (i % 5)) for i in range(n)]


#: A verdict as `claimcheck.relate` writes it, for a claim about the columns `a` and `b` of the dataset `d`. Rows with
#: the same `target` belong together.
BASE = {
    "id": "X",
    "x": "d.a",
    "y": "d.b",
    "kind": "correlation",
    "method": "spearman",
    "estimate": 0.42,
    "ci_lo": 0.10,
    "ci_hi": 0.66,
    "n_units": 5,
    "resampling_unit": "target",
    "p_value": 0.0123,
    "r_squared": 0.18,
    "claimed": 0.5,
    "verdict": "agrees",
    "ci_level": 0.95,
    "evidence": {
        "source": "The method ranks the ligands within a target. A second sentence follows. A third one is left out of the caption."
    },
    "n_rows": 60,
    "x_dataset": "d",
    "y_dataset": "d",
    "level": "reference",
    "why": "claimed 0.5 lies inside the 95% CI",
    "x_unit": "kcal/mol",
    "y_unit": "kcal/mol",
}


#: A verdict about one column, which is named twice, as `x` and as `y`. A line y = x would go through every point, so
#: the figure has none.
VALUE = {
    "id": "V",
    "x": "d.a",
    "y": "d.a",
    "kind": "value",
    "method": "mean",
    "estimate": 4.9,
    "ci_lo": 4.1,
    "ci_hi": 5.7,
    "n_units": 5,
    "resampling_unit": "target",
    "claimed_range": [4.0, 6.0],
    "verdict": "agrees",
    "ci_level": 0.95,
    "evidence": {"source": "The mean of a is between 4 and 6 kcal/mol."},
    "n_rows": 60,
    "x_dataset": "d",
    "y_dataset": "d",
    "level": "reference",
    "why": "the 95% CI lies inside the claimed range",
    "x_unit": "kcal/mol",
    "y_unit": "kcal/mol",
}


def text_artists(fig) -> dict[str, list[str]]:
    """All visible text on a figure, as the text that is allowed there and the rest.

    Allowed are the labels and tick labels of the two axes (with the power of ten that matplotlib may write beside an
    axis) and the key with its title. Anything else, such as a title or a note beside a point, does not belong on the
    figure.

    `fig.canvas.draw()` has to run first, because the tick labels do not exist before.
    """
    import matplotlib.text

    allowed: set[int] = set()
    for ax in fig.axes:
        allowed.update(
            id(t) for t in (ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text())
        )
        allowed.update(id(t) for t in [*ax.get_xticklabels(), *ax.get_yticklabels()])
        legend = ax.get_legend()
        if legend is not None:
            allowed.update(id(t) for t in legend.get_texts())
            allowed.add(id(legend.get_title()))
    out: dict[str, list[str]] = {"allowed": [], "extra": []}
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            out["allowed" if id(t) in allowed else "extra"].append(t.get_text())
    return out


def write_context(proj: Path, project_lines: tuple[str, ...] = ()) -> None:
    """Write a context.toml with one dataset. `project_lines` go under [project] as they are."""
    (proj / "context.toml").write_text(
        '[project]\nname = "figure_tests"\ntitle = "A synthetic project for the figure tests"\n'
        + "".join(f"{line}\n" for line in project_lines)
        + '\n[[datasets]]\nid = "d"\norigin = "computed"\nlevel = "reference"\nfiles = ["data/d.csv"]\n'
    )


def write_project(proj: Path, project_lines: tuple[str, ...] = (), n_claims: int = 3) -> None:
    """Write the project with up to three claims: one coloured by resampling unit, one about the same columns without a
    resampling unit, and one whose column is not in the data."""
    (proj / "data").mkdir(parents=True)
    (proj / "results").mkdir()
    (proj / "data" / "d.csv").write_text(
        "a,b,target\n" + "".join(f"{a!r},{b!r},t{i % 5}\n" for i, (a, b) in enumerate(pairs(60)))
    )
    write_context(proj, project_lines)
    claims = [
        {**BASE, "id": "P1_by_unit"},
        {
            **BASE,
            "id": "P2_by_row",
            "resampling_unit": None,
            "verdict": "refuted",
            "why": "claimed 0.5 lies outside the 95% CI",
        },
        {
            **BASE,
            "id": "P3_missing_column",
            "y": "d.nope",
            "verdict": "unverifiable",
            "estimate": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_rows": None,
            "why": "the data has no column nope",
        },
    ][:n_claims]
    (proj / "results" / "claims.json").write_text(json.dumps({"project": "figure_tests", "relationships": claims}))
