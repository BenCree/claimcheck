"""Draw one figure for each claim, from the rows that decided it, and write a text to go with it.

    python -m claimcheck.figures <project-dir> [<out-dir>]

Each claim gets two files in `<out-dir>`, which is `figures/claims` in the project if you name none, and `index.json`
lists them all:

- `<claim id>.png` shows the data: points, bars or curves, two axes with their units, and a key if there is more
  than one kind of mark. It has no sentences, and it does not say the verdict.
- `<claim id>.commentary.md` has the words: the claim, the result and the verdict, the files that the points come from,
  and what every mark means.

The points are the rows that `claimcheck.relate` used for the verdict: the same join, and without the rows that it left
out. If there are none, for example because the file is missing, the axes stay empty and the text says why. A missing
picture would look like a mistake.

This is the only module that needs matplotlib.

The look follows the research figure guide of Nature. These are its words:

- "Axis lines and tick marks to be included", and "All axes to be labelled with units in parentheses".
- "We avoid Background gridlines", and it goes on with decoration and coloured text.
- "Keys or keylines should be used in the figure wherever possible, rather than having colour descriptions in the
  figure caption".
- "The widths of printed figures are: 89 mm (single column) 183 mm (double column)", and "The maximum height for a
  Nature figure is 170 mm, to allow space for the figure legend to fit underneath". We take 183 mm by 120 mm.
- "please use 7-pt text", and "Lines and strokes should be set between 0.25 and 1 pt".
- "Separate panels in multi-panelled figures should be labelled with 8-pt bold, upright (not italic) and lowercase a,
  b, c, etc."
- "high-resolution images supplied at 300 dpi or above". It would rather have vector files where there are lines and
  text, and a PNG is not one.

They are on three pages of https://research-figure-guide.nature.com/figures/: preparing-figures-our-specifications,
building-and-exporting-figure-panels and extended-data-formatting-guidelines.

The rest is our own choice: no line at the top and on the right, no small ticks, no frame around the key, the size of
the points, and the colours. The guide asks for colours that everybody can tell apart, and names the palette of Wong,
which has eight. The colours of the resampling units are matplotlib's tab20, which has twenty and is not such a
palette.

To give the figures of several projects one look, name a matplotlib style file as `figstyle` in `[project]` of
`context.toml`, or in the environment variable `CLAIMCHECK_FIGSTYLE`. `docs/REFERENCE.md` says under `figures` what a
style can change and what it cannot.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from claimcheck._io import atomic_write_bytes, atomic_write_text, command, read_context
from claimcheck.datasets import join
from claimcheck.datasets import load as load_dataset
from claimcheck.exceptions import DatasetError
from claimcheck.relate import (
    ALL_PAIRED_DIFFERENCE_METHODS,
    METHODS,
    PAIRED_METRIC_DIFFERENCE_METHODS,
    POOLED_METHODS,
    _bedroc_bounds,
    _bedroc_weights,
    _paired,
    _ref,
    columns_of,
    join_collision,
    joined_rows,
    read_verdicts,
)

# These are only for the type hints. matplotlib itself is loaded when something is drawn.
if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "bedroc_curve",
    "build",
    "commentary",
    "draw",
    "figure",
    "load_style",
    "marks",
    "pairs_for",
    "plot_mode",
    "roc_points",
]

MM = 1.0 / 25.4  # one millimetre in inches, because matplotlib measures in inches
POINT_COLOUR = "#333333"  # dark grey, whatever the verdict is: the canvas does not say it
FIG_W_IN = 183 * MM  # the width of two columns
FIG_H_IN = 120 * MM  # our choice, below the 170 mm that the guide allows
DPI = 300
TEXT_PT = 7.0  # the guide allows 5 to 7 pt
LINE_PT = 0.6  # for most curves and reference lines, between the 0.25 and 1 pt of the guide
PAD_IN = 0.4  # the margin around the figure, in font sizes and not in inches. Our choice
#: The size of all text, unless a style sets one. Labels, ticks and the key take their size from this one setting.
TEXT_RC = {"font.size": TEXT_PT}
#: Points are coloured by resampling unit, which is whatever counts as one independent measurement, such as a compound
#: or a batch. The colours show whether a trend comes from all units or from a few. tab20 has twenty colours, so with
#: more units than that all points are grey.
MAX_UNIT_COLOURS = 20

#: The most names of units along the x axis. More would overlap, so then the names are left out and the points stay.
#: Our choice.
MAX_UNIT_TICKS = 24
#: The alpha of a BEDROC curve that an author asks for with `plot` for a claim of another method, which has none. Our
#: choice.
DEFAULT_ALPHA = 20.0
STYLE_KEY = "figstyle"  # in [project] of context.toml
STYLE_ENV = "CLAIMCHECK_FIGSTYLE"  # the same, from the environment. The key wins


def statement(claim: dict, max_sentences: int = 2) -> str:
    """The claim in words: the first sentences of its evidence, or the names of its columns if there is no source."""
    src = " ".join(str((claim.get("evidence") or {}).get("source", "")).split())
    if not src:
        return f"{claim.get('y')} against {claim.get('x')}"
    parts = re.split(r"(?<=[.:;])\s+(?=[A-Z(])", src)
    return " ".join(parts[:max_sentences])


def _num(v: object, fmt: str = "{:+.3f}") -> str:
    """A number as text, or "n/a" if there is none."""
    return fmt.format(v) if isinstance(v, (int, float)) and math.isfinite(v) else "n/a"


def _bound(v: object) -> str:
    """One end of a claimed range as text. An open end is "-inf" or "inf".

    Something that is not a number is printed as it is. The claim is wrong then, but it must not stop the figures of
    all the claims after it.
    """
    if isinstance(v, (int, float)):
        if math.isinf(v):
            return "-inf" if v < 0 else "inf"
        return f"{v:g}"
    return str(v)


def _claimed_range(rng: object) -> str:
    """The claimed range in words, also if somebody wrote something else than a list."""
    return f"claimed range [{', '.join(map(_bound, rng))}]" if isinstance(rng, list) else f"claimed range {rng!r}"


def result_line(claim: dict) -> str:
    """The result in one line: the estimate and its interval, the claimed value, the verdict and the reason for it."""
    verdict = str(claim.get("verdict", "unverifiable"))
    if claim.get("estimate") is None:
        return f"{verdict.upper()}: {claim.get('why', 'not measured')}"
    unit = claim.get("resampling_unit") or "row"
    # A claim about one number, such as a mean or a share.
    if claim.get("kind") == "value":
        rng = claim.get("claimed_range")
        what = _claimed_range(rng) if rng else f"claimed {_num(claim.get('claimed'), '{:.4g}')}"
        if claim.get("ci_lo") is None:
            return (
                f"{claim['method']} = {_num(claim.get('estimate'), '{:.4g}')}, no interval; {what}: "
                f"{verdict.upper()}. {claim.get('why', '')}"
            )
        return (
            f"{claim['method']} = {_num(claim.get('estimate'), '{:.4g}')}, "
            f"95% CI [{_num(claim.get('ci_lo'), '{:.4g}')}, {_num(claim.get('ci_hi'), '{:.4g}')}] "
            f"over {claim.get('n_units', '?')} {unit}(s); {what}: {verdict.upper()}. {claim.get('why', '')}"
        )
    # A claim about how two columns go together. For some methods R squared has no meaning, such as the area under a
    # ROC curve, so it is left out if `relate` gave none.
    p = claim.get("p_value")
    method = str(claim.get("method", "r"))
    m = METHODS.get(method)
    is_screen = m is not None and m.kind == "correlation" and m.r_squared_is_on is None
    # A p from random shuffles has a smallest possible value. A p that sits there says only that it is below that.
    p_txt = (
        f"p < {claim['p_floor']:.1g}"
        if claim.get("p_at_floor") and claim.get("p_floor")
        else f"p = {_num(p, '{:.2g}')}"
    )
    p_part = "" if (is_screen and p is None) else f", {p_txt}"
    r2_on = claim.get("r_squared_is_on")
    r2_part = (
        ""
        if (is_screen and claim.get("r_squared") is None)
        else (f", R² = {_num(claim.get('r_squared'), '{:.3f}')}" + (f" (on {r2_on})" if r2_on else ""))
    )
    stat_head = f"{method} =" if is_screen else f"{method} r ="
    lvl = round(100 * float(claim.get("ci_level", 0.95)))
    rng = claim.get("claimed_range")
    claimed = claim.get("claimed")
    what = _claimed_range(rng) if rng else f"claimed {_num(claimed, '{:+.2f}')}"
    if claim.get("ci_lo") is None or claim.get("ci_hi") is None:
        return (
            f"{stat_head} {_num(claim.get('estimate'))}, no interval; {what}: "
            f"{verdict.upper()}: {claim.get('why', '')}"
        )
    est = claim.get("estimate")
    # The estimate and the claimed value can look the same in three decimals. Then the difference is printed as well,
    # or nobody would understand the verdict.
    near = ""
    if isinstance(est, (int, float)) and isinstance(claimed, (int, float)) and 0 < abs(est - claimed) < 5e-4:
        near = f" (r - claimed = {est - claimed:+.2e})"
    return (
        f"{stat_head} {_num(est)}{near}, {lvl}% CI [{_num(claim.get('ci_lo'))}, {_num(claim.get('ci_hi'))}] "
        f"over {claim.get('n_units', '?')} {unit}(s){p_part}{r2_part}; {what}: {verdict.upper()}. "
        f"{claim.get('why', '')}"
    )


def data_line(claim: dict, files: dict[str, list[str]], project: str = "") -> str:
    """Where the points come from: the project, the rows used and left out, the level of the data, and the files."""
    ds = sorted({str(d) for d in (claim.get("x_dataset"), claim.get("y_dataset")) if d is not None})
    where = "; ".join(f"{d}: {', '.join(files.get(d, []))}" for d in ds)
    rows = claim.get("n_rows")
    drop = claim.get("dropped")
    lvl = claim.get("level")
    head = f"{rows} rows" + (f" ({drop} dropped)" if drop else "") if rows is not None else "no rows"
    line = f"{head}, level {lvl}; data {where}" if lvl else f"{head}; data {where}"
    return f"System {project}; {line}" if project else line


def axis_label(claim: dict, side: str, fallback: str) -> str:
    """The words along one axis: the column, and its unit in parentheses.

    If no unit is declared, the label says so. The claim cannot be checked then, and the figure should not hide it.
    """
    return f"{claim.get(side, fallback)} ({claim.get(f'{side}_unit') or 'unit not declared'})"


def two_curves(claim: dict, pairs: list) -> bool:
    """Whether this claim is drawn as two ROC curves: a `roc_auc_difference`, with pairs `(label, (score, baseline))`.

    A figure has to show what is claimed. Points would put a 0/1 label on one axis and leave the baseline out. The area
    between the two curves is the estimate itself.
    """
    return bool(pairs) and str(claim.get("method", "")) == "roc_auc_difference" and isinstance(pairs[0][1], tuple)


def two_weighted_curves(claim: dict, pairs: list) -> bool:
    """Whether this claim is drawn as two curves of `bedroc_curve`: a `bedroc_difference`.

    BEDROC says how early in a ranked list the actives come. Two ROC curves can lie almost on top of each other while
    the BEDROCs are far apart, so they would not explain the estimate. These curves end at the BEDROC of each column,
    and the gap at the right edge is the estimate.
    """
    return bool(pairs) and str(claim.get("method", "")) == "bedroc_difference" and isinstance(pairs[0][1], tuple)


def two_series_scatter(claim: dict, pairs: list) -> bool:
    """Whether this claim is drawn as two sets of points, `y` and `baseline`, against the same `x`.

    These are the differences between two correlations and between two mean errors.
    """
    return (
        bool(pairs)
        and str(claim.get("method", "")) in PAIRED_METRIC_DIFFERENCE_METHODS
        and isinstance(pairs[0][1], tuple)
    )


def bedroc_curve(
    labels: list[float], scores: list[float], alpha: float, expected: bool = False
) -> tuple[list[float], list[float]]:
    """The curve that ends at the BEDROC of a ranked list.

    BEDROC (Truchon and Bayly, J. Chem. Inf. Model. 2007, 47, 488) says how early in a ranked list the actives come. An
    active at place k of N counts exp(-alpha * k / N), so one near the top counts more. The curve goes down the list
    and adds up what it finds. It is scaled so that the best ranking ends at 1 and the worst at 0. It starts a little
    below 0, because even the worst ranking collects some weight.

    Rows with the same score have no order among them. They are one step, and each active in it gets the mean weight of
    the places that they take up together.

    Parameters
    ----------
    labels
        1 for an active and 0 for the others. From 0.5 on, a number counts as 1.
    scores
        One score for each row. The highest is the top of the list.
    alpha
        How much the top of the list counts. With 20, the first 8 % of the list carries 80 % of the weight.
    expected
        Draw what a random ranking gives on average, and ignore the scores. This is a curve too, and no straight line.

    Returns
    -------
    tuple of two lists
        How much of the list has been seen, from 0 to 1, and the scaled sum so far. Both are empty if there are no
        actives or nothing else, or if alpha is not a positive number that leaves some weight.
    """
    n_total = len(labels)
    n_pos = sum(1 for v in labels if v >= 0.5)
    if not n_total or not n_pos or n_pos == n_total or not isinstance(alpha, (int, float)) or not alpha > 0:
        return [], []
    bounds = _bedroc_bounds(n_pos, n_total, float(alpha))
    if bounds is None:
        return [], []
    s_min, s_max, _ = bounds
    w = _bedroc_weights(n_total, float(alpha))
    span = s_max - s_min
    xs, ys, acc = [0.0], [-s_min / span], 0.0
    # The chance curve: at every place an active is as likely as anywhere else.
    if expected:
        share = n_pos / n_total
        for k in range(n_total):
            acc += share * w[k]
            xs.append((k + 1) / n_total)
            ys.append((acc - s_min) / span)
        return xs, ys
    # The real curve: from the highest score down, one group of equal scores at a time.
    order = sorted(range(n_total), key=lambda i: -scores[i])
    i = 0
    while i < n_total:
        j = i
        while j + 1 < n_total and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        in_block = sum(1 for k in range(i, j + 1) if labels[order[k]] >= 0.5)
        if in_block:
            acc += in_block * math.fsum(w[i : j + 1]) / (j - i + 1)
        xs.append((j + 1) / n_total)
        ys.append((acc - s_min) / span)
        i = j + 1
    return xs, ys


def roc_points(labels: list[float], scores: list[float]) -> tuple[list[float], list[float]]:
    """The ROC curve of one score: the share of the actives found against the share of the others found.

    It goes down the list from the highest score. Rows with the same score are one step, so the area under the curve is
    the AUROC that `relate` reports.

    Parameters
    ----------
    labels
        1 for an active and 0 for the others. From 0.5 on, a number counts as 1.
    scores
        One score for each row. The highest is the top of the list.

    Returns
    -------
    tuple of two lists
        The false positive rates and the true positive rates, both from 0 to 1. Both are empty if there are no actives
        or nothing else.

    Examples
    --------
    >>> roc_points([1, 0, 1, 0], [4.0, 3.0, 2.0, 1.0])
    ([0.0, 0.0, 0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0, 1.0])
    """
    pos = sum(1 for v in labels if v >= 0.5)
    neg = len(labels) - pos
    if not pos or not neg:
        return [], []
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    fpr, tpr, tp, fp, i = [0.0], [0.0], 0, 0, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            if labels[order[k]] >= 0.5:
                tp += 1
            else:
                fp += 1
        fpr.append(fp / neg)
        tpr.append(tp / pos)
        i = j + 1
    return fpr, tpr


def curve_names(claim: dict, y: str = "") -> tuple[str, str]:
    """The names of the score and of the baseline for the key, without the dataset in front."""
    return (
        str(claim.get("y") or y).rpartition(".")[2] or "score",
        str(claim.get("baseline") or "baseline").rpartition(".")[2] or "baseline",
    )


def identity_drawn(claim: dict, pairs: list) -> bool:
    """Whether the line y = x is drawn, where a perfect prediction would lie.

    Both columns need the same declared unit, and the baseline too if there is one. The axes of the curves are shares,
    so the line would mean something else there. In a claim about one column x and y are the same, and every point
    would be on it. Only the plots that set points against x draw the line. For a histogram, for example, the answer
    can be yes and has no meaning.
    """
    if not pairs or two_curves(claim, pairs) or two_weighted_curves(claim, pairs):
        return False
    if str(claim.get("method", "")) in ("roc_auc", "bedroc", "topn_recovery"):
        return False
    if two_series_scatter(claim, pairs):
        ux = claim.get("x_unit")
        return (
            bool(ux)
            and ux == claim.get("y_unit")
            and ux == claim.get("baseline_unit")
            and str(claim.get("x")) != str(claim.get("y"))
        )
    return (
        bool(claim.get("x_unit"))
        and claim.get("x_unit") == claim.get("y_unit")
        and str(claim.get("x")) != str(claim.get("y"))
    )


def value_scatter(claim: dict, pairs: list) -> bool:
    """Whether this claim is about one column, such as its mean. `x` and `y` name the same column then.

    Against itself, a column puts every point on the diagonal and shows nothing. So the value goes up the y axis, and
    the resampling units stand side by side along the x axis. One can see the spread, an outlier, or a single unit that
    carries the result.
    """
    return bool(pairs) and str(claim.get("x")) == str(claim.get("y"))


def _unit_on_axis(claim: dict, clusters: list[str] | None) -> str | None:
    """The unit that `value_points` puts side by side, or None if the points follow the order of the rows."""
    return claim.get("resampling_unit") if len(set(clusters or [])) > 1 else None


def value_points(pairs: list, clusters: list[str] | None) -> tuple[list[int], list[float], list[int], list[str]]:
    """Where the points of a claim about one column go: (xs, ys, tick positions, tick labels).

    The units stand side by side, sorted by name. Without units, or with only one, the points follow the order of
    the rows. With more than `MAX_UNIT_TICKS` units the names are left out, because they would overlap.
    """
    ys = [b for _, b in pairs]
    if not clusters or len(set(clusters)) < 2:
        return list(range(len(ys))), ys, [], []
    order = sorted(set(clusters))
    index = {lab: i for i, lab in enumerate(order)}
    xs = [index[c] for c in clusters]
    if len(order) <= MAX_UNIT_TICKS:
        return xs, ys, list(range(len(order))), [str(o) for o in order]
    return xs, ys, [], []


def value_lines(claim: dict) -> list[tuple[float, str]]:
    """The lines in a figure about one column, each with its name: the claimed value or range, and the estimate.

    An open end of a range is infinite, so it has no line.
    """
    out: list[tuple[float, str]] = []
    claimed = claim.get("claimed")
    if isinstance(claimed, (int, float)):
        out.append((float(claimed), "claimed"))
    rng = claim.get("claimed_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        for v, name in zip(rng, ("claimed lower bound", "claimed upper bound"), strict=True):
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                out.append((float(v), name))
    est = claim.get("estimate")
    if isinstance(est, (int, float)) and math.isfinite(float(est)):
        out.append((float(est), "estimate"))
    return out


#: The plots that an author can ask for with `plot` in `[[relationships]]`. Any other word is ignored, and so is a plot
#: that the claim has no data for, see `plot_mode`.
_EXPLICIT_PLOTS = frozenset(
    {
        "histogram",
        "running_mean",
        "cumulative_sum",
        "value_summary",
        "difference_summary",
        "group_summary",
        "roc_single",
        "bedroc_single",
    }
)
#: The methods that compare two groups. Of these, `relate` computes only `mean_diff`.
_GROUP_METHODS = frozenset({"mean_diff", "cohen_d", "mann_whitney", "welch_t"})


def _fmt_est(val: float) -> str:
    """An estimate for the key. One between -0.001 and 0.001 gets four digits, or three decimals would hide it."""
    return f"{val:.4g}" if abs(val) < 1e-3 and val != 0 else f"{val:.3f}"


def _is_discrete_series(values: list[float]) -> bool:
    """Whether a few values come up again and again, like the faces of a die. Then counting them says more than points.

    That means at least 20 values, 2 to 12 different ones, and each of them three times on average. Our choice.
    """
    if len(values) < 20:
        return False
    distinct = set(values)
    return 1 < len(distinct) <= 12 and len(values) >= 3 * len(distinct)


def plot_mode(claim: dict, pairs: list) -> str:
    """The kind of plot that shows this claim best.

    Returns
    -------
    str
        "empty" without points. "bedroc", "roc" or "paired_scatter" for a claim that compares two predictions.
        Otherwise what the author asked for with `plot`, or what suits the method. If nothing special does,
        "value_scatter" for a claim about one column and "scatter" for two. "group_summary" needs exactly two values
        of x, and the plots of a screening metric need an estimate.
    """
    if not pairs:
        return "empty"
    # A comparison of two predictions has a third column, and only these plots can show it.
    if two_weighted_curves(claim, pairs):
        return "bedroc"
    if two_curves(claim, pairs):
        return "roc"
    if two_series_scatter(claim, pairs):
        return "paired_scatter"
    # What the author asked for comes next, if the claim has what it shows: two groups, or an estimate.
    explicit = str(claim.get("plot") or "").strip().lower()
    two_groups = len({a for a, _ in pairs}) == 2
    measured = claim.get("estimate") is not None
    possible = {
        "group_summary": two_groups,
        "roc_single": measured,
        "bedroc_single": measured,
    }
    if explicit in _EXPLICIT_PLOTS and possible.get(explicit, True):
        return explicit
    # Then a plot that suits the method, if its numbers are there.
    method = str(claim.get("method", ""))
    if method == "roc_auc" and measured and not isinstance(pairs[0][1], tuple):
        fx, _ = roc_points([p[0] for p in pairs], [p[1] for p in pairs])
        if fx:
            return "roc_single"
    if (
        method == "bedroc"
        and measured
        and not isinstance(pairs[0][1], tuple)
        and isinstance(claim.get("alpha"), (int, float))
        and float(claim["alpha"]) > 0
    ):
        fx, _ = bedroc_curve([p[0] for p in pairs], [p[1] for p in pairs], float(claim["alpha"]))
        if fx:
            return "bedroc_single"
    if method == "topn_recovery" and measured:
        return "topn_recovery"
    if method in _GROUP_METHODS and str(claim.get("x")) != str(claim.get("y")) and two_groups:
        return "group_summary"
    if method in ("mean_difference", "median_difference") and str(claim.get("x")) != str(claim.get("y")):
        return "difference_summary"
    # One column. If a few values come up again and again, count them. Not for the pooled methods: their statistic is
    # no mean, so a running mean would show something else.
    if value_scatter(claim, pairs):
        ys = [b for _, b in pairs]
        if method not in POOLED_METHODS and _is_discrete_series(ys):
            return "value_summary"
        return "value_scatter"
    return "scatter"


def _series_values(claim: dict, pairs: list) -> tuple[list[float], str]:
    """The numbers of a plot with one series, and the words for their axis. For a paired difference that is y - x."""
    method = str(claim.get("method", ""))
    if method in ("mean_difference", "median_difference") and str(claim.get("x")) != str(claim.get("y")):
        vals = [b - a for a, b in pairs]
        unit = claim.get("y_unit") or claim.get("x_unit") or "unit not declared"
        x_name = str(claim.get("x", "x")).rpartition(".")[2]
        y_name = str(claim.get("y", "y")).rpartition(".")[2]
        return vals, f"{y_name} - {x_name} ({unit})"
    return [b for _, b in pairs], axis_label(claim, "y", str(claim.get("y", "y")))


def _finite_interval(claim: dict) -> tuple[float, float] | None:
    """Both ends of the interval, or None if there is no interval or if one end is infinite."""
    lo, hi = claim.get("ci_lo"), claim.get("ci_hi")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and math.isfinite(lo) and math.isfinite(hi):
        return float(lo), float(hi)
    return None


def _running_mean(values: list[float]) -> list[float]:
    """The mean of the first value, of the first two, of the first three, and so on."""
    total = 0.0
    means: list[float] = []
    for n, value in enumerate(values, start=1):
        total += value
        means.append(total / n)
    return means


def _draw_claimed_and_estimate(draw_line: Callable[..., Any], claim: dict, estimate_width: float) -> None:
    """Draw a line for the claimed value or for each end of its range, and one for the estimate.

    They differ in colour and in their dashes. `draw_line` is `ax.axvline` or `ax.axhline`.
    """
    for value, name in value_lines(claim):
        if name == "estimate":
            draw_line(value, color="#1a1a1a", ls="-", lw=estimate_width, label=f"estimate ({_fmt_est(value)})")
        elif name == "claimed":
            draw_line(value, color="#D55E00", ls="--", lw=0.9, label=f"claimed ({value:g})")
        else:
            draw_line(value, color="#D55E00", ls=":", lw=0.8, label=f"{name} ({value:g})")


def _draw_histogram_panel(
    ax: Axes, values: list[float], ylabel: str, claim: dict, *, show_ref_lines: bool = True
) -> None:
    """Draw how often each value comes up. Up to 12 different values get a bar each, more are sorted into bins.

    With `show_ref_lines`, the interval, the claimed value and the estimate are drawn too.
    """
    n = len(values)
    distinct = sorted(set(values))
    if len(distinct) <= 12:
        counts = [sum(1 for v in values if v == d) for d in distinct]
        props = [c / n for c in counts]
        width = 0.72 * min((distinct[i + 1] - distinct[i] for i in range(len(distinct) - 1)), default=1.0)
        ax.bar(
            distinct,
            props,
            width=width,
            color="#0072B2",
            alpha=0.82,
            edgecolor="#1a1a1a",
            linewidth=0.5,
            label="observed",
        )
        ax.set_xticks(distinct)
        ax.set_xticklabels([f"{d:g}" for d in distinct])
        # Where all bars would end if every value were equally likely. That says nothing about a difference.
        if len(distinct) > 1 and str(claim.get("method", "")) not in ("mean_difference", "median_difference"):
            ax.axhline(1.0 / len(distinct), color="#D55E00", ls="--", lw=LINE_PT, label=f"uniform (1/{len(distinct)})")
        ax.set_ylabel("proportion of observations (1)")
    else:
        # As many bins as the square root of the number of values, but at least 10 and at most 30. Our choice.
        n_bins = min(30, max(10, round(math.sqrt(n))))
        ax.hist(values, bins=n_bins, color="#0072B2", alpha=0.78, edgecolor="#1a1a1a", linewidth=0.4, label="observed")
        ax.set_ylabel("count (observations)")
    ax.set_xlabel(ylabel)
    if show_ref_lines:
        interval = _finite_interval(claim)
        if interval:
            ax.axvspan(*interval, color="#E69F00", alpha=0.22, label="95% CI")
        _draw_claimed_and_estimate(ax.axvline, claim, estimate_width=0.9)
    # A single mark needs no key.
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(loc="best", frameon=False)


def _draw_running_mean_panel(ax: Axes, values: list[float], ylabel: str, claim: dict) -> None:
    """Draw the mean of the first 1, 2, 3 and so on values. It shows whether the mean has settled, and where."""
    interval = _finite_interval(claim)
    if interval:
        ax.axhspan(*interval, color="#E69F00", alpha=0.22, label="95% CI")
    ns = list(range(1, len(values) + 1))
    ax.plot(ns, _running_mean(values), color="#0072B2", lw=0.95, label="running mean")
    _draw_claimed_and_estimate(ax.axhline, claim, estimate_width=LINE_PT)
    ax.set_xlabel("number of observations (rolls / rows)")
    ax.set_ylabel(f"running mean of {ylabel}")
    ax.set_xlim(1, max(2, len(values)))
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(loc="best", frameon=False)


def _draw_cumulative_sum_panel(ax: Axes, values: list[float], ylabel: str, claim: dict) -> None:
    """Draw the sum of the first 1, 2, 3 and so on values, and the line it would follow if the claim were right."""
    ns = list(range(1, len(values) + 1))
    csum: list[float] = []
    acc = 0.0
    for v in values:
        acc += v
        csum.append(acc)
    ax.plot(ns, csum, color="#0072B2", lw=0.95, label="observed total sum")
    claimed = claim.get("claimed")
    if isinstance(claimed, (int, float)) and math.isfinite(float(claimed)):
        ax.plot(
            ns,
            [float(claimed) * n for n in ns],
            color="#D55E00",
            ls="--",
            lw=0.9,
            label=f"expected ({float(claimed):g} x n)",
        )
    ax.set_xlabel("number of observations (rolls / rows)")
    ax.set_ylabel(f"cumulative sum of {ylabel}")
    ax.set_xlim(1, max(2, len(values)))
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(loc="best", frameon=False)


def _draw_group_summary(ax_l: Axes, ax_r: Axes, pairs: list, claim: dict, x: str, y: str) -> None:
    """Compare two groups: on the left how often each value comes up in them, on the right their running means.

    The group is the value of x, and `plot_mode` makes sure that there are two.
    """
    g0, g1 = sorted({a for a, _ in pairs})
    y0 = [b for a, b in pairs if a == g0]
    y1 = [b for a, b in pairs if a == g1]
    ylabel = axis_label(claim, "y", y)
    xname = str(claim.get("x") or x).rpartition(".")[2]
    # What to call the two groups: the names that the author gave, a fixed pair for two known columns, or the value.
    custom_labels = claim.get("group_labels")
    if isinstance(custom_labels, (list, tuple)) and len(custom_labels) == 2:
        base0, base1 = str(custom_labels[0]), str(custom_labels[1])
    elif xname == "is_covalent" and (g0, g1) == (0, 1):
        base0, base1 = "non-covalent", "covalent"
    elif xname == "is_glass" and (g0, g1) == (0, 1):
        base0, base1 = "felt", "glass"
    else:
        base0, base1 = f"{xname}={g0:g}", f"{xname}={g1:g}"
    lab0, lab1 = f"{base0} (n={len(y0)})", f"{base1} (n={len(y1)})"

    # Up to 12 different values: a bar for each group, side by side, as a share of the group. More than that: two
    # histograms with the same area, so that a small group can be compared with a large one.
    distinct = sorted(set(y0) | set(y1))
    if len(distinct) <= 12:
        step = min((distinct[i + 1] - distinct[i] for i in range(len(distinct) - 1)), default=1.0)
        w = 0.36 * step
        p0 = [sum(1 for v in y0 if v == d) / max(1, len(y0)) for d in distinct]
        p1 = [sum(1 for v in y1 if v == d) / max(1, len(y1)) for d in distinct]
        ax_l.bar(
            [d - w / 2 for d in distinct],
            p0,
            width=w,
            color="#999999",
            alpha=0.85,
            edgecolor="#1a1a1a",
            linewidth=0.4,
            label=lab0,
        )
        ax_l.bar(
            [d + w / 2 for d in distinct],
            p1,
            width=w,
            color="#0072B2",
            alpha=0.85,
            edgecolor="#1a1a1a",
            linewidth=0.4,
            label=lab1,
        )
        ax_l.set_xticks(distinct)
        ax_l.set_xticklabels([f"{d:g}" for d in distinct])
        ax_l.set_ylabel("proportion of observations (1)")
    else:
        n_bins = min(25, max(10, round(math.sqrt(min(len(y0), len(y1))))))
        ax_l.hist(
            y0, bins=n_bins, density=True, color="#999999", alpha=0.55, edgecolor="#1a1a1a", linewidth=0.3, label=lab0
        )
        ax_l.hist(
            y1, bins=n_bins, density=True, color="#0072B2", alpha=0.55, edgecolor="#1a1a1a", linewidth=0.3, label=lab1
        )
        ax_l.set_ylabel("density (1)")
    ax_l.set_xlabel(ylabel)
    ax_l.legend(loc="best", frameon=False)

    # The mean of each group while its rows are added one by one.
    for ys, col, ls, lab in ((y0, "#666666", "--", lab0), (y1, "#0072B2", "-", lab1)):
        if not ys:
            continue
        ns = list(range(1, len(ys) + 1))
        means = _running_mean(ys)
        ax_r.plot(ns, means, color=col, ls=ls, lw=0.95, label=f"{lab}: mean {_fmt_est(means[-1])}")
    ax_r.set_xlabel("number of observations per group (rolls / rows)")
    ax_r.set_ylabel(f"running mean of {ylabel}")
    ax_r.set_xlim(1, max(2, len(y0), len(y1)))
    ax_r.legend(loc="best", frameon=False)


def _curve_label(claim: dict, y: str, method: str, metric: str) -> str:
    """The words for one curve in the key. The estimate is in them only if the claim is about this metric.

    An author can ask for the curve for a claim of another method, whose estimate is another number.
    """
    name, _ = curve_names(claim, y)
    return f"{name} ({metric} {float(claim['estimate']):.3f})" if claim.get("method") == method else name


def _draw_roc_curve(ax: Axes, pairs: list, claim: dict, y: str) -> None:
    """Draw one ROC curve, and the diagonal that a random ranking gives."""
    fx, fy = roc_points([p[0] for p in pairs], [p[1] for p in pairs])
    if fx:
        ax.plot(fx, fy, "-", lw=LINE_PT, color=POINT_COLOUR, label=_curve_label(claim, y, "roc_auc", "AUC"))
    ax.plot([0, 1], [0, 1], ":", lw=LINE_PT, color="k", label="chance (0.500)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # Both axes are shares, so their unit is 1. The unit of the score is in the text beside the figure.
    ax.set_xlabel("false positive rate (1)")
    ax.set_ylabel("true positive rate (1)")


def _draw_two_roc_curves(ax: Axes, pairs: list, claim: dict, y: str) -> None:
    """Draw the ROC curves of the score and of the baseline, and the diagonal that a random ranking gives."""
    labels = [p[0] for p in pairs]
    name_y, name_b = curve_names(claim, y)
    for scores, name, style, colour in (
        ([p[1][0] for p in pairs], name_y, "-", POINT_COLOUR),
        ([p[1][1] for p in pairs], name_b, "--", "#8c8c8c"),
    ):
        fx, fy = roc_points(labels, scores)
        if fx:
            ax.plot(fx, fy, style, lw=LINE_PT, color=colour, label=name)
    ax.plot([0, 1], [0, 1], ":", lw=LINE_PT, color="k", label="chance")
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("false positive rate (1)")
    ax.set_ylabel("true positive rate (1)")


def _draw_bedroc_curve(ax: Axes, pairs: list, claim: dict, y: str) -> None:
    """Draw the curve that ends at the BEDROC of one score, and the curve of a random ranking."""
    labels = [p[0] for p in pairs]
    scores = [p[1] for p in pairs]
    alpha = float(claim.get("alpha") or DEFAULT_ALPHA)
    fx, fy = bedroc_curve(labels, scores, alpha)
    if fx:
        ax.plot(fx, fy, "-", lw=LINE_PT, color=POINT_COLOUR, label=_curve_label(claim, y, "bedroc", "BEDROC"))
    cx, cy = bedroc_curve(labels, scores, alpha, expected=True)
    if cx:
        ax.plot(cx, cy, ":", lw=LINE_PT, color="k", label="chance ranking")
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of the ranked list screened (1)")
    ax.set_ylabel("weighted share of the actives found (1)")


def _draw_two_bedroc_curves(ax: Axes, pairs: list, claim: dict, y: str) -> None:
    """Draw the curves that end at the BEDROC of the score and of the baseline, and the curve of a random ranking."""
    labels = [p[0] for p in pairs]
    # Without an alpha there are no curves, and the axes stay empty.
    raw_alpha = claim.get("alpha")
    alpha = float(raw_alpha) if isinstance(raw_alpha, (int, float)) and not isinstance(raw_alpha, bool) else 0.0
    name_y, name_b = curve_names(claim, y)
    for scores, name, style, colour in (
        ([p[1][0] for p in pairs], name_y, "-", POINT_COLOUR),
        ([p[1][1] for p in pairs], name_b, "--", "#8c8c8c"),
    ):
        fx, fy = bedroc_curve(labels, scores, alpha)
        if fx:
            ax.plot(fx, fy, style, lw=LINE_PT, color=colour, label=name)
    cx, cy = bedroc_curve(labels, [p[1][0] for p in pairs], alpha, expected=True)
    if cx:
        ax.plot(cx, cy, ":", lw=LINE_PT, color="k", label="chance ranking")
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of the ranked list screened (1)")
    ax.set_ylabel("weighted share of the actives found (1)")


def _draw_recovery_bars(ax: Axes, claim: dict) -> None:
    """Draw two bars: the share of the actives that a random shortlist finds, and the share that this one found.

    A random shortlist of N out of M compounds finds N/M of the actives on average. This one found k of K.
    """
    chance_val = float(claim.get("p_null") or 0.0)
    obs_val = float(claim.get("estimate") or 0.0)
    ax.bar(
        [0, 1],
        [chance_val, obs_val],
        width=0.48,
        color=["#999999", "#0072B2"],
        edgecolor="#1a1a1a",
        linewidth=0.5,
    )
    interval = _finite_interval(claim)
    if interval:
        ax.axhspan(*interval, color="#E69F00", alpha=0.20, label="95% Clopper-Pearson CI")
    for val, name in value_lines(claim):
        if name != "estimate":
            ax.axhline(
                val, color="#D55E00", ls="--" if name == "claimed" else ":", lw=LINE_PT, label=f"{name} ({val:g})"
            )
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="best", frameon=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["chance (N/M)", "shortlist (k/K)"])
    # High enough for both bars and the interval, with some room above, but not much above 1.
    ci_hi = float(claim.get("ci_hi") or 0.0)
    ax.set_ylim(0, min(1.05, max(0.25, chance_val * 1.25, obs_val * 1.25, ci_hi * 1.15)))
    ax.set_xlabel("screening selection (1)")
    ax.set_ylabel("share of actives recovered (1)")


def _draw_two_series(ax: Axes, pairs: list, claim: dict, x: str, y: str) -> None:
    """Draw two sets of points over the same x: dark circles for the score, grey triangles for the baseline."""
    xs = [p[0] for p in pairs]
    ys = [p[1][0] for p in pairs]
    bs = [p[1][1] for p in pairs]
    name_y, name_b = curve_names(claim, y)
    # Many points are drawn smaller and fainter, or they would hide each other. 200 is our choice.
    ms = 3 if len(xs) > 200 else 4.5
    alpha = 0.45 if len(xs) > 200 else 0.8
    ax.plot(xs, ys, "o", ms=ms, alpha=alpha, color=POINT_COLOUR, label=name_y)
    ax.plot(xs, bs, "^", ms=ms, alpha=alpha, color="#8c8c8c", label=name_b)
    if identity_drawn(claim, pairs):
        lo = min(min(xs), min(ys), min(bs))
        hi = max(max(xs), max(ys), max(bs))
        ax.plot([lo, hi], [lo, hi], "k-", lw=LINE_PT)
    ax.legend(loc="best", frameon=False)
    yu = claim.get("y_unit") or "unit not declared"
    bu = claim.get("baseline_unit") or "unit not declared"
    ax.set_xlabel(axis_label(claim, "x", x))
    ax.set_ylabel(f"{name_y}, {name_b} ({yu})" if yu == bu else f"{name_y} ({yu}) / {name_b} ({bu})")


def _draw_points(ax: Axes, xs: Sequence[float], ys: list[float], claim: dict, clusters: list[str] | None) -> None:
    """Draw the points, with one colour for each resampling unit if there are not too many units.

    The colours show whether a trend comes from all units or from a few.
    """
    import matplotlib.pyplot as plt

    labels = sorted(set(clusters)) if clusters else []
    if clusters and 1 < len(labels) <= MAX_UNIT_COLOURS:
        cmap = plt.get_cmap("tab20")
        for i, lab in enumerate(labels):
            sel = [k for k, c in enumerate(clusters) if c == lab]
            ax.plot([xs[k] for k in sel], [ys[k] for k in sel], "o", ms=4, alpha=0.8, color=cmap(i % 20), label=lab)
        ax.legend(ncol=2, title=claim.get("resampling_unit"), loc="best", frameon=False)
    else:
        # Many points are drawn smaller and fainter, or they would hide each other. 200 is our choice.
        ax.plot(xs, ys, "o", ms=3 if len(xs) > 200 else 5, alpha=0.35 if len(xs) > 200 else 0.8, color=POINT_COLOUR)


def _draw_one_column(ax: Axes, pairs: list, claim: dict, clusters: list[str] | None, y: str) -> None:
    """Draw the values of one column, with the units side by side, and the numbers of the claim as horizontal lines."""
    xs, ys, ticks, ticklabels = value_points(pairs, clusters)
    _draw_points(ax, xs, ys, claim, clusters)
    # The estimate and the claimed value can be the same number, so each line has its own dashes and a name in the key.
    lines = value_lines(claim)
    for value, name in lines:
        ax.axhline(
            value,
            color="k",
            lw=LINE_PT,
            label=name,
            ls="-" if name == "estimate" else ("--" if name == "claimed" else ":"),
        )
    # A second key replaces the first one, so this one has the units and the lines. It has no title, because the name
    # of the unit would not fit the lines.
    if lines and len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(ncol=2, loc="best", frameon=False)
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels, rotation=90 if len(ticks) > 6 else 0)
    ax.set_xlabel(_unit_on_axis(claim, clusters) or "row (file order)")
    ax.set_ylabel(axis_label(claim, "y", y))


def _draw_two_columns(ax: Axes, pairs: list, claim: dict, clusters: list[str] | None, x: str, y: str) -> None:
    """Draw one column against the other, and the line y = x if they have the same unit.

    Without points, only the words along the axes are drawn.
    """
    if pairs:
        xs = [a for a, _ in pairs]
        ys = [b for _, b in pairs]
        _draw_points(ax, xs, ys, claim, clusters)
        if identity_drawn(claim, pairs):
            lo, hi = min(min(xs), min(ys)), max(max(xs), max(ys))
            ax.plot([lo, hi], [lo, hi], "k-", lw=LINE_PT)
    ax.set_xlabel(axis_label(claim, "x", x))
    ax.set_ylabel(axis_label(claim, "y", y))


def _style_axes(ax: Axes) -> None:
    """Take away what carries no data: the grid, the lines at the top and on the right, and the small ticks."""
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.minorticks_off()
    ax.tick_params(which="both", top=False, right=False)


def marks(
    claim: dict,
    files: dict[str, list[str]],
    n_points: int = 0,
    units: list[str] | None = None,
    identity_line: bool = False,
    x: str = "",
    y: str = "",
    mode: str = "",
) -> str:
    """The caption: what one point is, how many there are, and what each colour and each line means.

    The words go into the text beside the figure and never onto the canvas. They have to fit what `figure` draws, so a
    new mark there needs a word here.

    Parameters
    ----------
    claim
        One row of `results/claims.json`.
    files
        The files of each dataset, under its id.
    n_points
        How many points were drawn.
    units
        The resampling unit of each point, if there is one.
    identity_line
        Whether the line y = x was drawn, see `identity_drawn`.
    x, y
        The names of the columns, for a claim that does not name them itself.
    mode
        The kind of plot, as `plot_mode` chose it. Without it, this function has to guess from the claim alone, and the
        words may not fit the picture.
    """
    # What every caption needs: the files, and what the two axes are.
    ds = sorted({str(d) for d in (claim.get("x_dataset"), claim.get("y_dataset")) if d is not None})
    where = "; ".join(", ".join(files.get(d, [])) for d in ds if files.get(d)) or ", ".join(ds)
    x_label = axis_label(claim, "x", x)
    one_column = value_scatter(claim, [(0, 0)])
    if one_column and n_points:
        x_label = _unit_on_axis(claim, units) or "row (file order)"
    axes = f"The canvas: x axis {x_label}, y axis {axis_label(claim, 'y', y)}."
    if not n_points:
        why = claim.get("why") or "the pairs could not be formed"
        return f"{axes} No points could be drawn, so the axes are empty and labelled: {why}."
    unit = claim.get("resampling_unit")
    # Without a resampling unit, every row is a unit of its own.
    n_units = len(set(units)) if units else None if unit else n_points
    # The kind of interval has no word here, because it is not the same for every method.
    no_error_bars = (
        "No error bars are drawn, because the interval belongs to the claim and not to a point."
        if claim.get("ci_lo") is not None
        else "No error bars are drawn, and the claim has no interval."
    )
    # First the comparisons of two predictions, where the baseline has a mark of its own.
    if str(claim.get("method", "")) == "bedroc_difference" and n_points:
        # The claim is the gap at the right edge, and chance is a curve here. A reader would not guess either.
        name_y, name_b = curve_names(claim, y)
        n_act = claim.get("n_actives")
        alpha = claim.get("alpha")
        exp_ = claim.get("random_expectation")
        return " ".join(
            [
                "The canvas: x axis fraction of the ranked list screened (1), "
                "y axis weighted share of the actives found (1).",
                f"Two weighted enrichment curves over the same {n_points} rows from {where or 'the declared files'}"
                + (f", of which {n_act} carry the positive label {claim.get('x')}" if isinstance(n_act, int) else "")
                + "; one vertex is one distinct score value, and a block of tied scores is one step "
                "carrying the mean weight over the positions it spans.",
                f"The solid dark line is {name_y} ({claim.get('y_unit') or 'unit not declared'}) and the dashed grey "
                f"line is {name_b} ({claim.get('baseline_unit') or 'unit not declared'}), both read higher-is-active; "
                f"each is named in the key.",
                f"Each active at list position k of N contributes exp(-alpha * k / N) with alpha = {alpha}, "
                f"normalised so that each curve ends at that column's BEDROC and starts at 0 to within rounding.",
                "The dotted line is the chance ranking, which is a curve and not a diagonal: "
                "it ends at the BEDROC a random "
                + (f"ranking scores at this active fraction, {exp_}, " if exp_ is not None else "ranking scores, ")
                + "which is what each column is read against and is not 0.5.",
                f"The claim is the vertical gap between the two curves at the right-hand edge, positive where "
                f"{name_y} ends above {name_b}; its interval is the paired bootstrap over {n_units or '?'} "
                f"{unit or 'row'}(s) and is not drawn.",
                "No error bars are drawn: a curve is one pass over all the rows, and the interval belongs to the "
                "difference of the two endpoints, not to any point on either curve.",
            ]
        )
    if str(claim.get("method", "")) in PAIRED_METRIC_DIFFERENCE_METHODS and n_points:
        name_y, name_b = curve_names(claim, y)
        yu = claim.get("y_unit") or "unit not declared"
        bu = claim.get("baseline_unit") or "unit not declared"
        ylab = f"{name_y}, {name_b} ({yu})" if yu == bu else f"{name_y} ({yu}) / {name_b} ({bu})"
        # What the method subtracts, written as a formula.
        metric_desc = {
            "spearman_difference": f"spearman({claim.get('x')}, {name_y}) - spearman({claim.get('x')}, {name_b})",
            "pearson_difference": f"pearson({claim.get('x')}, {name_y}) - pearson({claim.get('x')}, {name_b})",
            "mae_difference": f"mean(|{name_y} - {claim.get('x')}|) - mean(|{name_b} - {claim.get('x')}|)",
        }.get(
            str(claim.get("method", "")),
            f"{claim.get('method')} between {name_y} and {name_b}, both against {claim.get('x')}",
        )
        parts = [
            f"The canvas: x axis {axis_label(claim, 'x', x)}, y axis {ylab}.",
            f"Two-series scatter over the same {n_points} rows from {where or 'the declared files'}; "
            f"one point per series per row.",
            f"Filled dark circles are {name_y} ({yu}) and grey triangles are {name_b} ({bu}); "
            f"each is named in the key.",
        ]
        if identity_line:
            parts.append(f"The solid line is y = x; all three columns are in {claim.get('x_unit')}.")
        else:
            parts.append("No reference line is drawn.")
        parts.append(
            f"The claim is {metric_desc}; its interval is the paired bootstrap over {n_units or '?'} "
            f"{unit or 'row'}(s) and is not drawn."
        )
        parts.append("No error bars are drawn, because the interval belongs to the difference and not to a point.")
        return " ".join(parts)
    if str(claim.get("method", "")) == "roc_auc_difference" and n_points:
        # The claim is the area between the two curves, and the diagonal is chance.
        name_y, name_b = curve_names(claim, y)
        n_act = claim.get("n_actives")
        return " ".join(
            [
                "The canvas: x axis false positive rate (1), y axis true positive rate (1).",
                f"Two ROC curves over the same {n_points} rows from {where or 'the declared files'}"
                + (f", of which {n_act} carry the positive label {claim.get('x')}" if isinstance(n_act, int) else "")
                + "; one vertex is one distinct score value, and a block of tied scores is one step.",
                f"The solid dark line is {name_y} ({claim.get('y_unit') or 'unit not declared'}) and the dashed grey "
                f"line is {name_b} ({claim.get('baseline_unit') or 'unit not declared'}), both read higher-is-active; "
                f"each is named in the key.",
                "The dotted diagonal is chance, AUROC 0.5, which both curves are read against.",
                f"The claim is the signed area between the two curves, positive where {name_y} lies above {name_b}; "
                f"its interval is the paired bootstrap over {n_units or '?'} {unit or 'row'}(s) "
                "and is not drawn.",
                "No error bars are drawn: a curve is one pass over all the rows, and the interval belongs to the "
                "difference of the two areas, not to any point on either curve.",
            ]
        )
    # Then the kinds of plot that `plot_mode` can choose for one prediction or one column.
    mode = mode or (plot_mode(claim, [(0.0, 0.0)] * n_points) if n_points else "empty")
    if mode == "roc_single":
        score_name = str(claim.get("y") or y).rpartition(".")[2] or "score"
        return (
            "The canvas: x axis false positive rate (1), y axis true positive rate (1). "
            f"ROC curve over {n_points} points from {where or 'the declared files'} for {score_name} "
            f"({claim.get('y_unit') or 'unit not declared'}), with the dotted chance diagonal at AUROC 0.5. "
            f"{no_error_bars}"
        )
    if mode == "bedroc_single":
        score_name = str(claim.get("y") or y).rpartition(".")[2] or "score"
        alpha = claim.get("alpha") or DEFAULT_ALPHA
        exp_ = claim.get("random_expectation")
        exp_note = f" ({exp_})" if exp_ is not None else ""
        return (
            "The canvas: x axis fraction of the ranked list screened (1), "
            "y axis weighted share of the actives found (1). "
            f"Weighted enrichment curve (BEDROC alpha = {alpha}) over {n_points} points "
            f"from {where or 'the declared files'} for {score_name} ({claim.get('y_unit') or 'unit not declared'}), "
            f"alongside the dotted chance ranking curve{exp_note}. {no_error_bars}"
        )
    if mode == "topn_recovery":
        return (
            "The canvas: x axis screening selection (1), y axis share of actives recovered (1). "
            f"Active recovery across {n_points} points from {where or 'the declared files'}, "
            "comparing the shortlist recovery share against the library chance share, "
            "with horizontal lines at any finite claimed bounds"
            + (" and a shaded band for the 95% Clopper-Pearson interval" if _finite_interval(claim) else "")
            + f". {no_error_bars}"
        )
    # The numbers of the claim that some plots show as lines and as a band, by their names in the key.
    drawn = [name for _, name in value_lines(claim)] + (["95% CI"] if _finite_interval(claim) else [])
    shown = f" with {', '.join(drawn)}" if drawn else ""
    if mode in ("value_summary", "difference_summary", "group_summary", "histogram", "running_mean", "cumulative_sum"):
        if mode == "group_summary":
            return (
                f"Two-panel group comparison over {n_points} observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)). "
                f"Panel a: side-by-side distribution histogram of {axis_label(claim, 'y', y)} "
                f"split by {claim.get('x')}. "
                f"Panel b: running average vs number of observations for each group."
            )
        if mode == "value_summary":
            return (
                f"Two-panel figure over {n_points} observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)). "
                f"Panel a: frequency histogram of {axis_label(claim, 'y', y)}. A dashed line, if there is one, shows "
                f"where the bars would end if every value were equally likely. "
                f"Panel b: running average vs number of observations (1 to {n_points}){shown}."
            )
        if mode == "difference_summary":
            return (
                f"Two-panel figure over {n_points} paired observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)). "
                f"Panel a: histogram of paired differences ({claim.get('y')} - {claim.get('x')}){shown}. "
                f"Panel b: running mean difference vs number of observations (1 to {n_points})."
            )
        if mode == "histogram":
            return (
                f"Histogram over {n_points} observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)){shown}."
            )
        if mode == "running_mean":
            return (
                f"Running average vs number of observations (1 to {n_points}) from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)){shown}."
            )
        return (
            f"Cumulative total sum across observations (1 to {n_points}) from {where or 'the declared files'} "
            f"({n_units or '?'} {unit or 'row'}(s))"
            + (" with the line that a claimed value predicts (claimed x n)." if "claimed" in drawn else ".")
        )

    # What is left are figures with points: say what one point is, what the colours mean, and what each line is.
    out = [axes, f"{n_points} points from {where or 'the declared files'}; one point is one row."]
    if unit and n_units and 1 < n_units <= MAX_UNIT_COLOURS:
        out.append(f"{n_units} {unit}(s), one colour per {unit}, each named in the key.")
    elif unit and n_units == 1:
        out.append(f"There is only one {unit}, so all points have one colour.")
    elif unit and n_units:
        out.append(
            f"{n_units} {unit}(s), all points one colour, because more than {MAX_UNIT_COLOURS} colours cannot be read."
        )
    if identity_line:
        out.append(f"The straight line is y = x; both columns are in {claim.get('x_unit')}.")
    elif one_column:
        # The x axis is no measurement here, and the horizontal lines are the numbers of the claim. Both need a word.
        if unit and not _unit_on_axis(claim, units):
            out.append("Along the x axis the points follow the order of the rows, which is not a measured quantity.")
        else:
            out.append(
                f"The value is spread over the {unit or 'row'} on the x axis, which is the axis "
                "the interval is taken over, not a second measured quantity."
            )
        lines = value_lines(claim)
        if lines:
            named = "; ".join(f"{name} at {v:g}" for v, name in lines)
            out.append(f"The horizontal lines are {named}.")
        else:
            out.append("No reference line is drawn, because the claim states no finite bound.")
    else:
        out.append("No reference line is drawn.")
    out.append(no_error_bars)
    return " ".join(out)


def commentary(
    claim: dict,
    files: dict[str, list[str]],
    n_points: int = 0,
    units: list[str] | None = None,
    identity_line: bool = False,
    project: str = "",
    x: str = "",
    y: str = "",
    mode: str = "",
) -> str:
    """The text that goes with a figure: the claim, its result, where the points come from, and the caption.

    The dashboard takes it apart at the empty lines, so there are always five parts, and `marks` is the last one.
    Its parameters are those of `marks`, and the name of the project.
    """
    return (
        "\n\n".join(
            [
                f"# {claim.get('id')}",
                statement(claim),
                result_line(claim),
                data_line(claim, files, project),
                marks(claim, files, n_points, units, identity_line, x, y, mode=mode),
            ]
        )
        + "\n"
    )


def pairs_for(
    root: Path, ctx: dict, claim: dict, sets: dict
) -> tuple[list[tuple[float, float]], list[str] | None, str, str]:
    """The points of one claim, from the same rows as its verdict.

    Parameters
    ----------
    root
        The folder of the project. It is not used here.
    ctx
        What `context.toml` declares. It says on which column two tables are joined.
    claim
        One row of `results/claims.json`.
    sets
        The datasets that could be loaded, each under its id.

    Returns
    -------
    tuple
        The points, the resampling unit of each point or None, and the two columns without their dataset. A point is
        `(x, y)`, or `(x, (y, baseline))` for a claim that compares two predictions. There are no points if a table or
        a column is missing, or if the tables cannot be joined. The column to join on is looked up by the id of the
        claim. `build` gives an id to every claim that has none.

    Raises
    ------
    DatasetError
        A column has no dataset in front, and `sets` does not hold exactly one.
    """
    only = next(iter(sets)) if len(sets) == 1 else None
    xd, x = _ref(str(claim["x"]), only)
    yd, y = _ref(str(claim["y"]), only)
    if xd not in sets or yd not in sets:
        return [], None, x, y
    unit = str(claim.get("resampling_unit") or "")
    if xd == yd:
        rows, cols = sets[xd]["rows"], columns_of(sets[xd]["rows"])
    else:
        rel: dict[str, Any] = next((r for r in ctx.get("relationships", []) if r.get("id") == claim.get("id")), {})
        key = rel.get("join")
        if not isinstance(key, str):
            return [], None, x, y
        pr, report = join(sets[xd], sets[yd], key)
        base = str(claim.get("baseline") or "").rpartition(".")[2] or None
        left, right = columns_of(sets[xd]["rows"]), columns_of(sets[yd]["rows"])
        # A joined row has one value under each name, the one from the table of x. If both tables have the column, the
        # points would be of the wrong one. `relate` refuses such a claim.
        if report["refused"] or join_collision(left & right, key, y, base):
            return [], None, x, y
        rows, cols = joined_rows(pr, unit), left | right
    if not rows or x not in cols or y not in cols:
        return [], None, x, y
    # A baseline travels inside the pair, as in `relate`. So a row that lacks any of the three values is left out.
    second = str(claim.get("baseline") or "").rpartition(".")[2] or None
    if str(claim.get("method", "")) not in ALL_PAIRED_DIFFERENCE_METHODS or not second or second not in cols:
        second = None
    pairs, clusters, _ = _paired(rows, x, y, unit, second=second)
    # Some rows have no unit, or there is no such column. `relate` refuses the claim, and the points are drawn in grey.
    if clusters and not all(clusters):
        clusters = None
    return pairs, clusters, x, y


def figure(
    claim: dict,
    pairs: list,
    clusters: list[str] | None,
    x: str,
    y: str,
    files: dict[str, list[str]],
    set_by_style: frozenset[str] = frozenset(),
) -> Figure:
    """Draw one claim, and return the matplotlib figure. It is not saved and not closed yet.

    Parameters
    ----------
    claim
        One row of `results/claims.json`, with `plot` and `group_labels` if the author gave them.
    pairs, clusters, x, y
        What `pairs_for` returns.
    files
        The files of each dataset. They are not used here.
    set_by_style
        The settings that a style file makes. They stay as they are.
    """
    import matplotlib

    # Agg draws without a screen. It is chosen before pyplot is loaded, so that pyplot does not look for one.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mode = plot_mode(claim, pairs)
    # The text gets its size here, unless a style has set one.
    with matplotlib.rc_context(cast(Any, {k: v for k, v in TEXT_RC.items() if k not in set_by_style})):
        # Two panels side by side, with the letters a and b in 8-pt bold.
        if mode in ("group_summary", "value_summary", "difference_summary"):
            fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(FIG_W_IN, FIG_H_IN))
            if mode == "group_summary":
                _draw_group_summary(ax_l, ax_r, pairs, claim, x, y)
            else:
                values, ylabel = _series_values(claim, pairs)
                _draw_histogram_panel(ax_l, values, ylabel, claim, show_ref_lines=(mode == "difference_summary"))
                _draw_running_mean_panel(ax_r, values, ylabel, claim)
            for ax, tag in ((ax_l, "a"), (ax_r, "b")):
                _style_axes(ax)
                ax.text(
                    -0.12, 1.03, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left"
                )
            fig.tight_layout(pad=PAD_IN)
            return fig

        # One panel. Each of these draws the marks, the key and the words along the axes.
        fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
        if mode == "histogram":
            _draw_histogram_panel(ax, *_series_values(claim, pairs), claim)
        elif mode == "running_mean":
            _draw_running_mean_panel(ax, *_series_values(claim, pairs), claim)
        elif mode == "cumulative_sum":
            _draw_cumulative_sum_panel(ax, *_series_values(claim, pairs), claim)
        elif mode == "roc_single":
            _draw_roc_curve(ax, pairs, claim, y)
        elif mode == "roc":
            _draw_two_roc_curves(ax, pairs, claim, y)
        elif mode == "bedroc_single":
            _draw_bedroc_curve(ax, pairs, claim, y)
        elif mode == "bedroc":
            _draw_two_bedroc_curves(ax, pairs, claim, y)
        elif mode == "topn_recovery":
            _draw_recovery_bars(ax, claim)
        elif mode == "paired_scatter":
            _draw_two_series(ax, pairs, claim, x, y)
        elif mode == "value_scatter":
            _draw_one_column(ax, pairs, claim, clusters, y)
        else:
            _draw_two_columns(ax, pairs, claim, clusters, x, y)
        _style_axes(ax)
        fig.tight_layout(pad=PAD_IN)
    return fig


def draw(
    claim: dict,
    pairs: list,
    clusters: list[str] | None,
    x: str,
    y: str,
    files: dict[str, list[str]],
    out: Path,
    set_by_style: frozenset[str] = frozenset(),
) -> None:
    """Draw one claim into a PNG file. The parameters are those of `figure`, and `out` is the file."""
    fig = figure(claim, pairs, clusters, x, y, files, set_by_style)  # this also chooses Agg, so it has to come first
    import matplotlib.pyplot as plt

    # The picture is made in memory first, so a failure leaves no half file. pyplot keeps every figure until it is
    # closed, so it is closed in any case.
    buf = io.BytesIO()
    try:
        fig.savefig(buf, dpi=DPI, format="png")
    finally:
        plt.close(fig)
    atomic_write_bytes(out, buf.getvalue())


def style_choice(root: Path, ctx: dict) -> tuple[Path, str] | None:
    """The style file that somebody asked for and where they did, or None.

    The key `figstyle` wins over the environment variable, even if its file turns out to be unusable. A relative path
    in the key starts at the folder of the project, and one in the variable at the working folder.
    """
    key = str((ctx.get("project") or {}).get(STYLE_KEY) or "").strip()
    if key:
        path = Path(key)
        return (path if path.is_absolute() else root / path).absolute(), f"[project].{STYLE_KEY} in context.toml"
    var = os.environ.get(STYLE_ENV, "").strip()
    if var:
        return Path(var).absolute(), f"the environment variable {STYLE_ENV}"
    return None


def load_style(root: Path | str, ctx: dict) -> tuple[Any, Path | None]:
    """The settings of the style file that somebody asked for, and its path.

    Both are None if nobody asked for one. They are also None if the file cannot be used: then one warning is printed
    and the figures get the usual look. The verdicts are written already, so nothing happens to them.

    Parameters
    ----------
    root
        The folder of the project.
    ctx
        What `context.toml` declares.
    """
    choice = style_choice(Path(root), ctx)
    if choice is None:
        return None, None
    path, origin = choice

    def refuse(why: str) -> tuple[None, None]:
        """Say in one line what is wrong with the file, and go on without a style."""
        print(
            f"WARNING claimcheck.figures: figstyle {path} (from {origin}) {why}; "
            "the figures are drawn with the default look. The verdicts are unaffected.",
            file=sys.stderr,
        )
        return None, None

    if not path.is_file():
        return refuse("does not exist or is not a file")
    import matplotlib

    try:
        return matplotlib.rc_params_from_file(path, use_default_template=False), path
    except (OSError, ValueError) as exc:  # unreadable, or not text (UnicodeDecodeError is a ValueError)
        return refuse(f"could not be read as a matplotlib style ({type(exc).__name__}: {' '.join(str(exc).split())})")


def _styled(params: Any) -> contextlib.AbstractContextManager[Any]:
    """Use a style inside a `with` block. Afterwards the settings are as before. Without a style nothing happens."""
    if params is None:
        return contextlib.nullcontext()
    from matplotlib import style

    return style.context(params)


def _path_in_index(path: Path, root: Path) -> str:
    """The path as `index.json` shows it: from the project's folder on, or in full if it is elsewhere."""
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def build(root: Path | str, out_dir: Path | str) -> list[dict]:
    """Draw every claim of a project, and write the texts and `index.json`.

    Parameters
    ----------
    root
        The folder with `context.toml` and `results/claims.json`.
    out_dir
        The folder for the files. It is made if it is not there.

    Returns
    -------
    list of dict
        What `index.json` holds: for each claim its id, its verdict, how many points it has, and the two files. With a
        style, also the path of the style file and the start of its sha256.
    """
    root, out_dir = Path(root), Path(out_dir)
    ctx = read_context(root)
    verdicts = read_verdicts(root)
    # A claim without an id has the same name here as on the dashboard. The verdicts are in the order of the
    # declarations, so the same number finds what the claim declares.
    for claims in (ctx.get("relationships", []), verdicts.get("relationships", [])):
        for i, claim in enumerate(claims, 1):
            claim["id"] = claim.get("id") or f"claim_{i}"
    files = {d["id"]: list(d.get("files", [])) for d in ctx.get("datasets", [])}
    proj = ctx.get("project") or {}
    project = str(proj.get("name") or proj.get("title") or verdicts.get("project") or "")
    # A dataset that cannot be loaded is left out. The verdict of its claims says why, and their figures stay empty.
    sets = {}
    for d in ctx.get("datasets", []):
        try:
            sets[d["id"]] = load_dataset(root, d)
        except (DatasetError, OSError):
            continue
    params, style_path = load_style(root, ctx)
    # Snakemake does not watch the style file, so `index.json` says which one the figures were drawn with.
    styled = (
        {"figstyle": str(style_path), "figstyle_sha256": hashlib.sha256(style_path.read_bytes()).hexdigest()[:16]}
        if style_path is not None
        else {}
    )
    # Two settings of a figure are in `context.toml` and not in the verdicts.
    rel_meta = {r["id"]: {k: r[k] for k in ("plot", "group_labels") if k in r} for r in ctx.get("relationships", [])}
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for claim in verdicts.get("relationships", []):
        claim = rel_meta.get(claim["id"], {}) | claim
        try:
            pairs, clusters, x, y = pairs_for(root, ctx, claim, sets)
        except DatasetError:
            # A column has no dataset in front, and there are several datasets, or the only one could not be loaded.
            # So there are no points.
            pairs, clusters, x, y = [], None, str(claim.get("x")), str(claim.get("y"))
        path = out_dir / f"{claim['id']}.png"
        with _styled(params):
            draw(claim, pairs, clusters, x, y, files, path, frozenset(params or ()))
        note = out_dir / f"{claim['id']}.commentary.md"
        atomic_write_text(
            note,
            commentary(
                claim,
                files,
                len(pairs),
                clusters,
                identity_drawn(claim, pairs),
                project,
                x,
                y,
                mode=plot_mode(claim, pairs),
            ),
        )
        index.append(
            {
                "id": claim["id"],
                "verdict": claim.get("verdict"),
                "n_points": len(pairs),
                "figure": _path_in_index(path, root),
                "commentary": _path_in_index(note, root),
                **styled,
            }
        )
    atomic_write_text(out_dir / "index.json", json.dumps(index, indent=1) + "\n")
    return index


@command
def main(argv: list[str] | None = None) -> int:
    """Draw the figures of a project, and print how many there are for each verdict."""
    ap = argparse.ArgumentParser(prog="python -m claimcheck.figures", description=main.__doc__)
    ap.add_argument("root", help="the folder of the project")
    ap.add_argument("out", nargs="?", help="the folder for the figures (default: figures/claims in the project)")
    a = ap.parse_args(argv)
    out = a.out or str(Path(a.root, "figures", "claims"))
    # The Snakemake rule that writes the verdicts runs this too, and Snakemake deletes what a failed rule has written.
    # So a missing matplotlib is only a warning.
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print(
            f"WARNING claimcheck.figures: matplotlib is not importable with {sys.executable}; "
            f"no claim figures written to {out}. "
            "The verdicts are unaffected. Install matplotlib there, or let CLAIMCHECK_PY name a Python that has "
            "matplotlib and claimcheck.",
            file=sys.stderr,
        )
        return 0
    index = build(a.root, out)
    counts: dict[str, int] = {}
    for r in index:
        counts[str(r["verdict"])] = counts.get(str(r["verdict"]), 0) + 1
    in_style = f" (style {index[0]['figstyle']})" if index and "figstyle" in index[0] else ""
    print(
        f"{len(index)} claim figures in {out}{in_style}: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
