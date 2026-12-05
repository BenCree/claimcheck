"""One figure per claim, drawn from the pairs its verdict was computed on, with its commentary beside it.

    python -m claimcheck.figures <project-dir> <out-dir>

NO WORDS ON THE CANVAS BUT THE ONES THE DATA NEEDS (2026-11-13, project owner: the figures still looked weird, with too many
lines and words at the bottom that belong in the caption). A claim figure carries the points, the two axis lines with their major
ticks, the axis labels with units, the tick labels, and a key only where there is more than one series. Nothing else: no
suptitle, no title, no on-canvas caption, no text block, no grid, no box frame, no minor ticks. Everything that was drawn
beneath the axes until 2026-11-13, and the statement and verdict that were a suptitle until 2026-11-12, is in
`<claim id>.commentary.md`, written beside the PNG by the same code.

`<claim id>.commentary.md` holds the claim's id and statement (the first sentences of `evidence.source`), the estimate with its
interval and the number of independent units it resamples, the claimed value and the verdict, p and R squared, the project and
the dataset and files the points came from, and the caption: what one point is, how many there are, what the colours mean, every
line that is drawn, and that no error bars are drawn.

WHERE EACH RULE COMES FROM. Nature's research figure guide, quoted; a rule with no source says so.
  - "Axis lines and tick marks to be included" and "All axes to be labelled with units in parentheses, e.g. Data (unit)"
    (research-figure-guide.nature.com/figures/preparing-figures-our-specifications/): the left and bottom spines, their major
    ticks and the tick labels stay, and every axis label carries its unit in parentheses.
  - "We avoid Background gridlines ... Superfluous icons and other decorative elements ... Drop shadows ... Patterns ...
    Overlapping text ... Coloured text; keylines, keys, etc. should be used instead" (same page): no grid, nothing decorative,
    and no coloured word anywhere, so the verdict is not drawn.
  - "Keys or keylines should be used in the figure wherever possible, rather than having colour descriptions in the figure
    caption" (.../building-and-exporting-figure-panels/): where the points are coloured by resampling unit, the key on the
    canvas names the units, and the commentary does not have to describe a colour.
  - "The widths of printed figures are: 89 mm (single column) 183 mm (double column)" and "The maximum height for a Nature
    figure is 170 mm, to allow space for the figure legend to fit underneath" (same page); "Maximum page dimensions are 180 mm
    wide by 170 mm tall (170 mm to fit a legend underneath)" and "Figures should be sized so that they fit to a single page
    (preferably leaving enough room for the legend to be set below, across two columns)" (.../extended-data-formatting-guidelines/). What Nature
    calls the legend is what this package calls the caption: it is set BENEATH the artwork and is not part of it, which is why
    the caption is now in the commentary. The canvas is 183 mm wide; its height, 120 mm, is our choice inside the 170 mm bound.
  - "All text should be sans-serif typeface, preferably Helvetica or Arial and please use 7-pt text" and "Lines and strokes
    should be set between 0.25 and 1 pt" (.../extended-data-formatting-guidelines/), with "Maximum text size: 7 pt" and
    "Minimum text size: 5 pt" (.../preparing-figures-our-specifications/): text is 7 pt at the size the figure is read at, and
    the y = x line is 0.6 pt. The 7 pt is a default for the rcParams keys a figstyle does not set, so a lab style still decides.
  - "Separate panels in multi-panelled figures should be labelled with 8-pt bold, upright (not italic) and lowercase a, b, c,
    etc." (same page): one claim is one panel, so no panel label is drawn.
  - "high-resolution images supplied at 300 dpi or above" (same page): the PNG is written at 300 dpi, up from 130. The guide
    asks for vector artwork wherever there are lines and text, which a PNG cannot be, so 300 dpi is the closest a raster comes
    (our reading of the guide). It costs about four times the pixels of the 130 dpi canvas and little in bytes: the figures of
    `tests/test_figures_default_look.py` are 91 to 94 kB, against 77 to 87 kB for the claim figures of `claimcheck-toy` drawn
    at 130 dpi, which are different claims and so an indication and not a measurement of the same figure twice.
  - OUR CHOICE, NO SOURCE: the top and right spines are not drawn, because they are not axis lines and carry no data; minor
    ticks are off; the key has no frame; the points are one dark grey, or tab20 by resampling unit; the point sizes; the 120 mm
    height; and `tight_layout(pad=0.4)`.
  - NOT CHANGED, AND A DECISION FOR THE PROJECT OWNER: the guide asks for "An accessible colour palette to be used (for example
    Wong, B. ...)". The unit colours are still matplotlib's tab20, which is not that palette and runs to twenty hues; Wong's has
    eight. Choosing a palette, and with it the maximum number of units that may be coloured, is not a drawing decision.

The points are rebuilt exactly as `claimcheck.relate` builds them (one dataset,
or two joined on the declared key; rows usable for both columns, non-finite
values dropped), so the figure shows the population the number describes and
not a neighbouring one. Points are coloured by resampling unit when there are
at most twenty units, because a correlation over clustered rows is read by
looking at the clusters. A claim that could not be measured (no data, no column,
no unit) gets a figure too, empty labelled axes, with the reason in its
commentary: an absent figure reads as an oversight.

Writes `<out-dir>/<claim id>.png`, `<out-dir>/<claim id>.commentary.md` and `<out-dir>/index.json` (claim id, verdict,
figure path, commentary path). Needs matplotlib; nothing else in the package does.

A shared matplotlib style can be named so that figures from different projects look
alike: `[project] figstyle = "<path to an .mplstyle>"` in context.toml (a relative path
is read from the directory holding context.toml), or the environment variable
CLAIMCHECK_FIGSTYLE (a relative path is read from the working directory). The key wins
over the variable. Each figure is drawn inside `matplotlib.style.context`, so the style
reaches whatever `draw` leaves to matplotlib's rcParams: the font family, the sizes of
text (7 pt where the style sets no size), the width of the axis lines, face and edge
colours. It does not reach what `draw` sets itself: the point and unit colours, the
figure size, the resolution, the absence of a grid, of the top and right spines, of
minor ticks and of a frame around the key. A path that does not exist, or cannot be
read as a style, prints one warning and the figures are drawn as they are without a
style. With neither set no style is loaded or entered and the output is what it was
before styles existed. When a style is applied, `index.json` names it (`figstyle`) with
the first 16 hex characters of its sha256 (`figstyle_sha256`), because Snakemake does
not track it.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, cast

from claimcheck._io import atomic_write_bytes, atomic_write_text
from claimcheck.datasets import DatasetError, join
from claimcheck.datasets import load as load_dataset
from claimcheck.relate import (
    ALL_PAIRED_DIFFERENCE_METHODS,
    PAIRED_METRIC_DIFFERENCE_METHODS,
    POOLED_METHODS,
    _bedroc_bounds,
    _bedroc_weights,
    _paired,
    _ref,
)

MM = 1.0 / 25.4                             # inches per millimetre; the guide states every size in millimetres
POINT_COLOUR = "#333333"                    # one colour for one series; the verdict is not drawn, so no colour encodes it
FIG_W_IN = 183 * MM                         # "The widths of printed figures are: 89 mm (single column) 183 mm (double column)"
FIG_H_IN = 120 * MM                         # our choice, no source, inside "The maximum height for a Nature figure is 170 mm"
DPI = 300                                   # "high-resolution images supplied at 300 dpi or above"
TEXT_PT = 7.0                               # "please use 7-pt text", between the stated minimum of 5 pt and maximum of 7 pt
LINE_PT = 0.6                               # the y = x line; "Lines and strokes should be set between 0.25 and 1 pt"
PAD_IN = 0.4                                # tight_layout's margin, in font-size units; our choice, no source
#: Text sizes applied only where a figstyle sets nothing, so a lab style still decides. `font.size` carries the relative sizes
#: ("medium" for axis labels, tick labels and the key), so one key is enough and a style setting any of them still wins.
TEXT_RC = {"font.size": TEXT_PT}
MAX_UNIT_COLOURS = 20

#: On a value figure the resampling unit is categorical, so its tick labels are the
#: unit names. Above this many they overlap, which the guide's "We avoid ...
#: Overlapping text" forbids, so the labels are dropped and the points kept: the
#: points are the data and the labels are navigation. Our choice, no source.
MAX_UNIT_TICKS = 24
STYLE_KEY = "figstyle"                      # in [project] of context.toml
STYLE_ENV = "CLAIMCHECK_FIGSTYLE"           # the same, from the environment; the key wins


def statement(claim: dict, max_sentences: int = 2) -> str:
    """The claim in words: the first sentences of evidence.source, one paragraph."""
    src = " ".join(str((claim.get("evidence") or {}).get("source", "")).split())
    if not src:
        return f"{claim.get('y')} against {claim.get('x')}"
    parts = re.split(r"(?<=[.:;])\s+(?=[A-Z(])", src)
    return " ".join(parts[:max_sentences])


def _num(v: object, fmt: str = "{:+.3f}") -> str:
    return fmt.format(v) if isinstance(v, (int, float)) and math.isfinite(v) else "n/a"


def _bound(v: object) -> str:
    """One side of a `claimed_range`, for the caption.

    An INFINITE side is written as a direction and not as a number, because that is what an open range means and what
    `docs/RULES.md` says it is spelled as. A NON-NUMERIC side renders as itself rather than raising: a bound stored as the
    string "inf" instead of TOML's float `inf` is wrong in the declaration, and four `context.toml` files in this tree carry
    it, but a bad bound must not take the figure run down with it. Before 2026-11-22 this line formatted the bound with a raw
    `{:g}`, so one such claim raised `ValueError: Unknown format code 'g' for object of type 'str'` and EVERY CLAIM AFTER IT
    went undrawn, which is the fail-soft rule broken: never let one item exit a loop over many.
    """
    if isinstance(v, (int, float)):
        if math.isinf(v):
            return "-inf" if v < 0 else "inf"
        return f"{v:g}"
    return str(v)


def result_line(claim: dict) -> str:
    """Estimate, interval, units, claimed value, verdict, p and R squared, in one line."""
    verdict = str(claim.get("verdict", "unverifiable"))
    if claim.get("estimate") is None:
        return f"{verdict.upper()}: {claim.get('why', 'not measured')}"
    unit = claim.get("resampling_unit") or "row"
    if claim.get("kind") == "value":
        # a value claim: the method's value, its interval, and the claimed value or range; no p and no R squared (relate reports none)
        rng = claim.get("claimed_range")
        what = f"claimed range [{_bound(rng[0])}, {_bound(rng[1])}]" if rng else f"claimed {_num(claim.get('claimed'), '{:.4g}')}"
        if claim.get("ci_lo") is None:
            return f"{claim['method']} = {_num(claim.get('estimate'), '{:.4g}')}, no interval; {what}: {verdict.upper()}. {claim.get('why', '')}"
        return (f"{claim['method']} = {_num(claim.get('estimate'), '{:.4g}')}, 95% CI [{_num(claim.get('ci_lo'), '{:.4g}')}, "
                f"{_num(claim.get('ci_hi'), '{:.4g}')}] over {claim.get('n_units', '?')} {unit}(s); {what}: {verdict.upper()}. {claim.get('why', '')}")
    p = claim.get("p_value")
    method = str(claim.get("method", "r"))
    is_screen = method in ("roc_auc", "bedroc") or method in ALL_PAIRED_DIFFERENCE_METHODS
    p_txt = (f"p < {claim['p_floor']:.1g}" if claim.get("p_at_floor") and claim.get("p_floor") else f"p = {_num(p, '{:.2g}')}")
    p_part = "" if (is_screen and p is None) else f", {p_txt}"
    r2_on = claim.get("r_squared_is_on")
    r2_part = "" if (is_screen and claim.get("r_squared") is None) else (
        f", R² = {_num(claim.get('r_squared'), '{:.3f}')}" + (f" (on {r2_on})" if r2_on else "")
    )
    stat_head = f"{method} =" if is_screen else f"{method} r ="
    lvl = int(round(100 * float(claim.get("ci_level", 0.95))))
    rng = claim.get("claimed_range")
    claimed = claim.get("claimed")
    what = f"claimed range [{_bound(rng[0])}, {_bound(rng[1])}]" if rng else f"claimed {_num(claimed, '{:+.2f}')}"
    if claim.get("ci_lo") is None or claim.get("ci_hi") is None:
        return (f"{stat_head} {_num(claim.get('estimate'))}, no interval; {what}: "
                f"{verdict.upper()}: {claim.get('why', '')}")
    est = claim.get("estimate")
    near = ""
    if isinstance(est, (int, float)) and isinstance(claimed, (int, float)) and 0 < abs(est - claimed) < 5e-4:
        near = f" (r - claimed = {est - claimed:+.2e})"               # three decimals would print the claimed value and hide the verdict's reason
    return (f"{stat_head} {_num(est)}{near}, {lvl}% CI [{_num(claim.get('ci_lo'))}, {_num(claim.get('ci_hi'))}] "
            f"over {claim.get('n_units', '?')} {unit}(s){p_part}{r2_part}; {what}: {verdict.upper()}. "
            f"{claim.get('why', '')}")


def data_line(claim: dict, files: dict[str, list[str]], project: str = "") -> str:
    """The system the points come from: the project, the rows kept and dropped, the verification level, the datasets and files."""
    ds = sorted({str(d) for d in (claim.get("x_dataset"), claim.get("y_dataset")) if d is not None})
    where = "; ".join(f"{d}: {', '.join(files.get(d, []))}" for d in ds)
    rows = claim.get("n_rows")
    drop = claim.get("dropped")
    lvl = claim.get("level")
    head = f"{rows} rows" + (f" ({drop} dropped)" if drop else "") if rows is not None else "no rows"
    line = f"{head}, level {lvl}; data {where}" if lvl else f"{head}; data {where}"
    return f"System {project}; {line}" if project else line


def axis_label(claim: dict, side: str, fallback: str) -> str:
    """One axis label as it is drawn: the column, and its unit in parentheses.

    "All axes to be labelled with units in parentheses, e.g. Data (unit)"
    (research-figure-guide.nature.com/figures/preparing-figures-our-specifications/). A column whose variable declares no unit
    says so, because a missing unit makes the claim unverifiable and the figure should not hide it.
    """
    return f"{claim.get(side, fallback)} ({claim.get(f'{side}_unit') or 'unit not declared'})"


def two_curves(claim: dict, pairs: list) -> bool:
    """Whether this claim is drawn as two ROC curves rather than a scatter: a `roc_auc_difference`, whose pairs are
    `(label, (score, baseline))`.

    THE FIGURE HAS TO SHOW THE CLAIMED QUANTITY. Drawn as a scatter this claim would put the binary label on one axis and
    the method's score on the other, which is the figure its `roc_auc` neighbour already has, and would leave the
    baseline, the whole comparison, off the canvas. Two ROC curves on one pair of axes show both columns, and the signed
    area between them IS the estimate (2026-11-20, with `relate.roc_auc_difference`)."""
    return bool(pairs) and str(claim.get("method", "")) == "roc_auc_difference" and isinstance(pairs[0][1], tuple)


def two_weighted_curves(claim: dict, pairs: list) -> bool:
    """Whether this claim is drawn as two WEIGHTED enrichment curves: a `bedroc_difference` (2026-11-22).

    The ROC pair is the wrong canvas for it. A BEDROC difference can be large where the two ROC curves are almost on top
    of one another (10 actives of 1,000 at positions 1 to 5 and 496 to 500 against 248 to 257: AUROC 0.7525 against
    0.7505, BEDROC at alpha 20 0.5250 against 0.0072), so drawing the ROC curves would show a reader two nearly
    identical lines beside an estimate of half the scale and define neither. The curve drawn instead is the one whose
    endpoint IS each column's BEDROC, so the vertical gap at the right-hand edge is the estimate."""
    return bool(pairs) and str(claim.get("method", "")) == "bedroc_difference" and isinstance(pairs[0][1], tuple)


def two_series_scatter(claim: dict, pairs: list) -> bool:
    """Whether this claim is drawn as a two-series parity scatter (`x` vs `y` and `x` vs `baseline`):
    `spearman_difference`, `pearson_difference`, and `mae_difference`, whose pairs are `(x, (y, baseline))`."""
    return bool(pairs) and str(claim.get("method", "")) in PAIRED_METRIC_DIFFERENCE_METHODS and isinstance(pairs[0][1], tuple)


def bedroc_curve(labels: list[float], scores: list[float], alpha: float,
                 expected: bool = False) -> tuple[list[float], list[float]]:
    """The weighted enrichment curve of one score column as `(fraction of the list screened, normalised weight of the actives found)`.

    THE CURVE WHOSE ENDPOINT IS THE BEDROC. At list position k of N the value is
    `(sum of the weights exp(-alpha * j / N) of the actives at positions j <= k - S_min) / (S_max - S_min)`, so at k = N
    it is exactly `relate.bedroc` and at k = 0 it is `-S_min / (S_max - S_min)`, which is 0 to within rounding wherever
    alpha is large enough for the claim to be about early recognition (S_min is the weight of the LAST n_pos positions,
    each below exp(-alpha); the test bounds the start of the curve at 1e-6 of the span).
    The two columns of one claim share N, the active count and alpha, so they share S_min and S_max, and THE VERTICAL
    GAP BETWEEN THE TWO CURVES AT THE RIGHT-HAND EDGE IS THE ESTIMATE, exactly, as the area between two ROC curves is
    the AUROC difference.

    ONE VERTEX PER DISTINCT SCORE VALUE, with a tied block contributing `(actives in it) * (mean weight over it)`, which
    is the same tie rule `relate.bedroc` applies: the expectation over a random order within the tie.

    `expected = True` draws the chance reference instead, the curve a uniformly random ranking gives on average: every
    position carries the active fraction, so it ends at `relate.bedroc_random_expectation`. It is this figure's
    equivalent of the ROC diagonal and it is NOT a straight line, which is the point BEDROC exists to make.

    Empty lists where either class is empty or alpha is unusable, which is the case the claim reads `unverifiable` for.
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
    if expected:
        share = n_pos / n_total
        for k in range(n_total):
            acc += share * w[k]
            xs.append((k + 1) / n_total)
            ys.append((acc - s_min) / span)
        return xs, ys
    order = sorted(range(n_total), key=lambda i: -scores[i])
    i = 0
    while i < n_total:
        j = i
        while j + 1 < n_total and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        in_block = sum(1 for k in range(i, j + 1) if labels[order[k]] >= 0.5)
        if in_block:
            acc += in_block * math.fsum(w[i:j + 1]) / (j - i + 1)
        xs.append((j + 1) / n_total)
        ys.append((acc - s_min) / span)
        i = j + 1
    return xs, ys


def roc_points(labels: list[float], scores: list[float]) -> tuple[list[float], list[float]]:
    """The ROC curve as `(false positive rates, true positive rates)`, from (0, 0) to (1, 1).

    ONE VERTEX PER DISTINCT SCORE, not per row: a block of tied scores is one step, so the segment across it is the
    diagonal that a tie earns and the area under the drawn curve is the AUROC `relate.roc_auc` reports from mid-ranks.
    The label is read as an indicator at >= 0.5, as everywhere else. Empty lists where either class is empty, which is
    the case the claim comes back `unverifiable` for."""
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
    """The two series' names for the key: the score column and the baseline column, bare of their dataset prefixes."""
    return (str(claim.get("y") or y).rpartition(".")[2] or "score",
            str(claim.get("baseline") or "baseline").rpartition(".")[2] or "baseline")


def identity_drawn(claim: dict, pairs: list) -> bool:
    """Whether the y = x line belongs on this figure: there are points, both columns declare the same unit, and they are not the
    same column. A `kind = "value"` claim declares `x = y`, where y = x runs through every point and carries no information.

    Never on a two-curve figure, whose axes are rates or shares of a weight and whose reference line is the chance
    ranking: a different mark with a different meaning, which that figure draws and defines itself.
    On a two-series paired metric scatter, y = x is drawn when x, y and baseline all share the same declared unit.
    """
    if not pairs or two_curves(claim, pairs) or two_weighted_curves(claim, pairs):
        return False
    if str(claim.get("method", "")) in ("roc_auc", "bedroc", "topn_recovery"):
        return False
    if two_series_scatter(claim, pairs):
        ux = claim.get("x_unit")
        return (bool(ux) and ux == claim.get("y_unit") and ux == claim.get("baseline_unit")
                and str(claim.get("x")) != str(claim.get("y")))
    return (bool(claim.get("x_unit")) and claim.get("x_unit") == claim.get("y_unit")
            and str(claim.get("x")) != str(claim.get("y")))


def value_scatter(claim: dict, pairs: list) -> bool:
    """Whether this claim's points should be spread across the resampling unit instead of plotted against themselves.

    A `kind = "value"` claim declares `x = y`: the mean of a column, a fraction, a sign test. Drawing it as x against y put
    every point on the diagonal, where the figure carried the numbers and showed nothing about them: not the spread, not an
    outlier, not whether one resampling unit carries the result. The owner asked twice for every claim to get a real scatter
    (2026-11-13), and this is what that means for a one-column claim.

    So the value goes up the y axis and the resampling unit goes along the x axis, which is the axis the interval is taken over.
    The claimed value, or the two bounds of a claimed range, and the estimate are drawn as reference lines and defined in the
    commentary. Where no resampling unit is declared the points spread over file order, which at least shows the distribution.
    """
    return bool(pairs) and str(claim.get("x")) == str(claim.get("y"))


def value_points(pairs, clusters):
    """(xs, ys, tick positions, tick labels) for a value claim: one column of points per resampling unit, in unit order.

    The unit is categorical, so the x position is an index and the tick labels name the units. More than
    `MAX_UNIT_TICKS` of them and the labels are dropped rather than overlapped, which the guide's "We avoid ... Overlapping
    text" forbids; the points stay, because they are the data.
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
    """The horizontal reference lines on a value figure: the claim's own bounds and its estimate, each with a name.

    Nothing is drawn that the claim does not state. An open side of a `claimed_range` is written as an infinity and has no
    line, because a bound at infinity is not a position on the canvas.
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


_EXPLICIT_PLOTS = frozenset({
    "histogram", "running_mean", "cumulative_sum", "value_summary",
    "difference_summary", "group_summary", "roc_single", "bedroc_single", "topn_recovery",
})
_GROUP_METHODS = frozenset({"mean_diff", "cohen_d", "mann_whitney", "welch_t"})


def _fmt_est(val: float) -> str:
    return f"{val:.4g}" if abs(val) < 1e-3 and val != 0 else f"{val:.3f}"


def _is_discrete_series(values: list[float]) -> bool:
    if len(values) < 20:
        return False
    distinct = set(values)
    return 1 < len(distinct) <= 12 and len(values) >= 3 * len(distinct)


def plot_mode(claim: dict, pairs: list) -> str:
    """Choose the clearest plot type for this claim without altering continuous scatter golden figures."""
    if not pairs:
        return "empty"
    if two_weighted_curves(claim, pairs):
        return "bedroc"
    if two_curves(claim, pairs):
        return "roc"
    if two_series_scatter(claim, pairs):
        return "paired_scatter"
    explicit = str(claim.get("plot") or "").strip().lower()
    if explicit in _EXPLICIT_PLOTS:
        return explicit
    method = str(claim.get("method", ""))
    if method == "roc_auc" and claim.get("estimate") is not None and not isinstance(pairs[0][1], tuple):
        fx, _ = roc_points([p[0] for p in pairs], [p[1] for p in pairs])
        if fx:
            return "roc_single"
    if (
        method == "bedroc"
        and claim.get("estimate") is not None
        and not isinstance(pairs[0][1], tuple)
        and isinstance(claim.get("alpha"), (int, float))
        and float(claim["alpha"]) > 0
    ):
        fx, _ = bedroc_curve([p[0] for p in pairs], [p[1] for p in pairs], float(claim["alpha"]))
        if fx:
            return "bedroc_single"
    if method == "topn_recovery" and claim.get("estimate") is not None:
        return "topn_recovery"
    if method in _GROUP_METHODS and str(claim.get("x")) != str(claim.get("y")):
        xs = {a for a, _ in pairs}
        if len(xs) == 2:
            return "group_summary"
    if method in ("mean_difference", "median_difference") and str(claim.get("x")) != str(claim.get("y")):
        return "difference_summary"
    if value_scatter(claim, pairs):
        ys = [b for _, b in pairs]
        if method not in POOLED_METHODS and _is_discrete_series(ys):
            return "value_summary"
        return "value_scatter"
    return "scatter"


def _series_values(claim: dict, pairs: list) -> tuple[list[float], str]:
    """Return the primary 1D numeric series and its axis label for histogram / running-mean / cumulative-sum plots."""
    method = str(claim.get("method", ""))
    if method in ("mean_difference", "median_difference") and str(claim.get("x")) != str(claim.get("y")):
        vals = [b - a for a, b in pairs]
        unit = claim.get("y_unit") or claim.get("x_unit") or "unit not declared"
        x_name = str(claim.get("x", "x")).rpartition(".")[2]
        y_name = str(claim.get("y", "y")).rpartition(".")[2]
        return vals, f"{y_name} - {x_name} ({unit})"
    return [b for _, b in pairs], axis_label(claim, "y", str(claim.get("y", "y")))


def _draw_histogram_panel(ax, values: list[float], ylabel: str, claim: dict, *, show_ref_lines: bool = True) -> None:
    """Draw a clean frequency histogram (exact integer/discrete bars when <= 12 distinct values, else binned)."""
    n = len(values)
    distinct = sorted(set(values))
    if len(distinct) <= 12:
        counts = [sum(1 for v in values if v == d) for d in distinct]
        props = [c / n for c in counts]
        width = 0.72 * min((distinct[i + 1] - distinct[i] for i in range(len(distinct) - 1)), default=1.0)
        ax.bar(distinct, props, width=width, color="#0072B2", alpha=0.82, edgecolor="#1a1a1a", linewidth=0.5, label="observed")
        ax.set_xticks(distinct)
        ax.set_xticklabels([f"{d:g}" for d in distinct])
        if len(distinct) > 1 and str(claim.get("method", "")) not in ("mean_difference", "median_difference"):
            ax.axhline(1.0 / len(distinct), color="#D55E00", ls="--", lw=LINE_PT, label=f"uniform (1/{len(distinct)})")
        ax.set_ylabel("proportion of observations (1)")
    else:
        n_bins = min(30, max(10, int(round(math.sqrt(n)))))
        ax.hist(values, bins=n_bins, color="#0072B2", alpha=0.78, edgecolor="#1a1a1a", linewidth=0.4, label="observed")
        ax.set_ylabel("count (observations)")
    ax.set_xlabel(ylabel)
    if show_ref_lines:
        ci_lo, ci_hi = claim.get("ci_lo"), claim.get("ci_hi")
        if isinstance(ci_lo, (int, float)) and isinstance(ci_hi, (int, float)) and math.isfinite(ci_lo) and math.isfinite(ci_hi):
            ax.axvspan(float(ci_lo), float(ci_hi), color="#E69F00", alpha=0.22, label="95% CI")
        for val, name in value_lines(claim):
            if name == "estimate":
                ax.axvline(val, color="#1a1a1a", ls="-", lw=0.9, label=f"estimate ({_fmt_est(val)})")
            elif name == "claimed":
                ax.axvline(val, color="#D55E00", ls="--", lw=0.9, label=f"claimed ({val:g})")
            else:
                ax.axvline(val, color="#D55E00", ls=":", lw=0.8, label=f"{name} ({val:g})")
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(loc="best", frameon=False)


def _draw_running_mean_panel(ax, values: list[float], ylabel: str, claim: dict) -> None:
    """Draw cumulative running average vs observation number (1..N) with claimed, estimate, and 95% CI."""
    ns = list(range(1, len(values) + 1))
    running: list[float] = []
    acc = 0.0
    for i, v in enumerate(values, start=1):
        acc += v
        running.append(acc / i)
    ci_lo, ci_hi = claim.get("ci_lo"), claim.get("ci_hi")
    if isinstance(ci_lo, (int, float)) and isinstance(ci_hi, (int, float)) and math.isfinite(ci_lo) and math.isfinite(ci_hi):
        ax.axhspan(float(ci_lo), float(ci_hi), color="#E69F00", alpha=0.22, label="95% CI")
    ax.plot(ns, running, color="#0072B2", lw=0.95, label="running mean")
    for val, name in value_lines(claim):
        if name == "estimate":
            ax.axhline(val, color="#1a1a1a", ls="-", lw=LINE_PT, label=f"estimate ({_fmt_est(val)})")
        elif name == "claimed":
            ax.axhline(val, color="#D55E00", ls="--", lw=0.9, label=f"claimed ({val:g})")
        else:
            ax.axhline(val, color="#D55E00", ls=":", lw=0.8, label=f"{name} ({val:g})")
    ax.set_xlabel("number of observations (rolls / rows)")
    ax.set_ylabel(f"running mean of {ylabel}")
    ax.set_xlim(1, max(2, len(values)))
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(loc="best", frameon=False)


def _draw_cumulative_sum_panel(ax, values: list[float], ylabel: str, claim: dict) -> None:
    """Draw cumulative total sum across observations (1..N) alongside expected sum (claimed * n)."""
    ns = list(range(1, len(values) + 1))
    csum: list[float] = []
    acc = 0.0
    for v in values:
        acc += v
        csum.append(acc)
    ax.plot(ns, csum, color="#0072B2", lw=0.95, label="observed total sum")
    claimed = claim.get("claimed")
    if isinstance(claimed, (int, float)) and math.isfinite(float(claimed)):
        ax.plot(ns, [float(claimed) * n for n in ns], color="#D55E00", ls="--", lw=0.9, label=f"expected ({float(claimed):g} x n)")
    ax.set_xlabel("number of observations (rolls / rows)")
    ax.set_ylabel(f"cumulative sum of {ylabel}")
    ax.set_xlim(1, max(2, len(values)))
    if len(ax.get_legend_handles_labels()[1]) > 1:
        ax.legend(loc="best", frameon=False)


def _draw_group_summary(ax_l, ax_r, pairs: list, claim: dict, x: str, y: str) -> None:
    """Two-panel comparison for binary-group claims (mean_diff, pool_check, etc.):
    panel a = side-by-side distribution histogram, panel b = running mean vs observations for both groups."""
    groups = sorted({a for a, _ in pairs})
    g0, g1 = groups[0], groups[-1]
    y0 = [b for a, b in pairs if a == g0]
    y1 = [b for a, b in pairs if a == g1]
    ylabel = axis_label(claim, "y", y)
    xname = str(claim.get("x") or x).rpartition(".")[2]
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

    distinct = sorted(set(y0) | set(y1))
    if len(distinct) <= 12:
        step = min((distinct[i + 1] - distinct[i] for i in range(len(distinct) - 1)), default=1.0)
        w = 0.36 * step
        p0 = [sum(1 for v in y0 if v == d) / max(1, len(y0)) for d in distinct]
        p1 = [sum(1 for v in y1 if v == d) / max(1, len(y1)) for d in distinct]
        ax_l.bar([d - w / 2 for d in distinct], p0, width=w, color="#999999", alpha=0.85, edgecolor="#1a1a1a", linewidth=0.4, label=lab0)
        ax_l.bar([d + w / 2 for d in distinct], p1, width=w, color="#0072B2", alpha=0.85, edgecolor="#1a1a1a", linewidth=0.4, label=lab1)
        ax_l.set_xticks(distinct)
        ax_l.set_xticklabels([f"{d:g}" for d in distinct])
        ax_l.set_ylabel("proportion of observations (1)")
    else:
        n_bins = min(25, max(10, int(round(math.sqrt(min(len(y0), len(y1)))))))
        ax_l.hist(y0, bins=n_bins, density=True, color="#999999", alpha=0.55, edgecolor="#1a1a1a", linewidth=0.3, label=lab0)
        ax_l.hist(y1, bins=n_bins, density=True, color="#0072B2", alpha=0.55, edgecolor="#1a1a1a", linewidth=0.3, label=lab1)
        ax_l.set_ylabel("density (1)")
    ax_l.set_xlabel(ylabel)
    ax_l.legend(loc="best", frameon=False)

    for ys, col, ls, lab in ((y0, "#666666", "--", lab0), (y1, "#0072B2", "-", lab1)):
        if not ys:
            continue
        ns = list(range(1, len(ys) + 1))
        running: list[float] = []
        acc = 0.0
        for i, v in enumerate(ys, start=1):
            acc += v
            running.append(acc / i)
        ax_r.plot(ns, running, color=col, ls=ls, lw=0.95, label=f"{lab}: mean {_fmt_est(running[-1])}")
    ax_r.set_xlabel("number of observations per group (rolls / rows)")
    ax_r.set_ylabel(f"running mean of {ylabel}")
    ax_r.set_xlim(1, max(2, len(y0), len(y1)))
    ax_r.legend(loc="best", frameon=False)


def _style_axes(ax) -> None:
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.minorticks_off()
    ax.tick_params(which="both", top=False, right=False)


def marks(claim: dict, files: dict[str, list[str]], n_points: int = 0, units: list[str] | None = None,
          identity_line: bool = False, x: str = "", y: str = "", mode: str = "") -> str:
    """The caption: what one point is, how many there are, what each colour and each line means, and that no error bars are drawn.

    IT IS WRITTEN INTO THE COMMENTARY AND NEVER ON THE CANVAS (2026-11-13, project owner: "no words at the bottom that should be
    in the caption"). What Nature calls the figure legend is "set below" the artwork, outside it, which is why the page allowance
    is "180 mm wide by 170 mm tall (170 mm to fit a legend underneath)"
    (research-figure-guide.nature.com/figures/extended-data-formatting-guidelines/). Until 2026-11-13 these sentences were drawn
    beneath the axes at 7 pt and the figure was made taller to hold them.

    The text describes only what `figure` draws, from the same two helpers (`axis_label`, `identity_drawn`), so a mark cannot be
    defined here and left undrawn, or drawn and left undefined.
    """
    ds = sorted({str(d) for d in (claim.get("x_dataset"), claim.get("y_dataset")) if d is not None})
    where = "; ".join(", ".join(files.get(d, [])) for d in ds if files.get(d)) or ", ".join(ds)
    axes = f"The canvas: x axis {axis_label(claim, 'x', x)}, y axis {axis_label(claim, 'y', y)}."
    if not n_points:
        why = claim.get("why") or "the pairs could not be formed"
        return (f"{axes} No points could be drawn, so the axes are empty and labelled: {why}. An absent figure would read as an "
                "oversight, so the figure is written.")
    unit = claim.get("resampling_unit")
    n_units = len(set(units)) if units else None
    if str(claim.get("method", "")) == "bedroc_difference" and n_points:
        # The weighted-curve figure: every mark named here, from the same helpers that drew it. The gap at the right-hand
        # edge is the claim, so the caption says where to look and what the third line is, which is not a diagonal.
        name_y, name_b = curve_names(claim, y)
        n_act = claim.get("n_actives")
        alpha = claim.get("alpha")
        exp_ = claim.get("random_expectation")
        return " ".join([
            "The canvas: x axis fraction of the ranked list screened (1), y axis weighted share of the actives found (1).",
            f"Two weighted enrichment curves over the same {n_points} rows from {where or 'the declared files'}"
            + (f", of which {n_act} carry the positive label {claim.get('x')}" if isinstance(n_act, int) else "")
            + "; one vertex is one distinct score value, and a block of tied scores is one step carrying the mean weight "
              "over the positions it spans.",
            f"The solid dark line is {name_y} ({claim.get('y_unit') or 'unit not declared'}) and the dashed grey line is "
            f"{name_b} ({claim.get('baseline_unit') or 'unit not declared'}), both read higher-is-active; each is named in "
            f"the key.",
            f"Each active at list position k of N contributes exp(-alpha * k / N) with alpha = {alpha}, normalised so that "
            f"each curve ENDS AT THAT COLUMN'S BEDROC and starts at 0 to within rounding.",
            "The dotted line is the chance ranking, which is a CURVE and not a diagonal: it ends at the BEDROC a random "
            + (f"ranking scores at this active fraction, {exp_}, " if exp_ is not None else "ranking scores, ")
            + "which is what each column is read against and is not 0.5.",
            f"The claim is the VERTICAL GAP BETWEEN THE TWO CURVES AT THE RIGHT-HAND EDGE, positive where {name_y} ends "
            f"above {name_b}; its interval is the paired bootstrap over {n_units or '?'} {unit or 'row'}(s), stated in the "
            f"result line above and not drawn on the canvas.",
            "No error bars are drawn: a curve is one pass over all the rows, and the interval belongs to the difference of "
            "the two endpoints, not to any point on either curve."])
    if str(claim.get("method", "")) in PAIRED_METRIC_DIFFERENCE_METHODS and n_points:
        name_y, name_b = curve_names(claim, y)
        yu = claim.get("y_unit") or "unit not declared"
        bu = claim.get("baseline_unit") or "unit not declared"
        ylab = f"{name_y}, {name_b} ({yu})" if yu == bu else f"{name_y} ({yu}) / {name_b} ({bu})"
        metric_desc = {
            "spearman_difference": f"spearman({claim.get('x')}, {name_y}) - spearman({claim.get('x')}, {name_b})",
            "pearson_difference": f"pearson({claim.get('x')}, {name_y}) - pearson({claim.get('x')}, {name_b})",
            "mae_difference": f"mean(|{name_y} - {claim.get('x')}|) - mean(|{name_b} - {claim.get('x')}|)",
        }[str(claim.get("method", ""))]
        parts = [
            f"The canvas: x axis {axis_label(claim, 'x', x)}, y axis {ylab}.",
            f"Two-series scatter over the same {n_points} rows from {where or 'the declared files'}; "
            f"one point per series per row.",
            f"Filled dark circles are {name_y} ({yu}) and grey triangles are {name_b} ({bu}); each is named in the key.",
        ]
        if identity_line:
            parts.append(f"The solid line is y = x, at {LINE_PT} pt; all three columns are in {claim.get('x_unit')}.")
        else:
            parts.append("No reference line is drawn.")
        parts.append(
            f"The claim is {metric_desc}; its interval is the paired bootstrap over {n_units or '?'} "
            f"{unit or 'row'}(s), stated in the result line above and not drawn on the canvas."
        )
        parts.append("No error bars are drawn: the interval in the result line above belongs to the difference, not to any point.")
        return " ".join(parts)
    if str(claim.get("method", "")) == "roc_auc_difference" and n_points:
        # The two-curve figure: every mark on it named here, from the same helpers that drew it, because a mark defined
        # nowhere is decoration and this canvas carries two series and a reference line.
        name_y, name_b = curve_names(claim, y)
        n_act = claim.get("n_actives")
        return " ".join([
            "The canvas: x axis false positive rate (1), y axis true positive rate (1).",
            f"Two ROC curves over the same {n_points} rows from {where or 'the declared files'}"
            + (f", of which {n_act} carry the positive label {claim.get('x')}" if isinstance(n_act, int) else "")
            + "; one vertex is one distinct score value, and a block of tied scores is one step.",
            f"The solid dark line is {name_y} ({claim.get('y_unit') or 'unit not declared'}) and the dashed grey line is "
            f"{name_b} ({claim.get('baseline_unit') or 'unit not declared'}), both read higher-is-active; each is named in "
            f"the key.",
            "The dotted diagonal is chance, AUROC 0.5, which both curves are read against.",
            f"The claim is the SIGNED AREA BETWEEN THE TWO CURVES, positive where {name_y} lies above {name_b}; its "
            f"interval is the paired bootstrap over {n_units or '?'} {unit or 'row'}(s), stated in the result line above "
            f"and not drawn on the canvas.",
            "No error bars are drawn: a curve is one pass over all the rows, and the interval belongs to the difference "
            "of the two areas, not to any point on either curve."])
    mode = mode or (plot_mode(claim, [(0.0, 0.0)] * n_points) if n_points else "empty")
    if mode == "roc_single":
        score_name = str(claim.get("y") or y).rpartition(".")[2] or "score"
        return (
            "The canvas: x axis false positive rate (1), y axis true positive rate (1). "
            f"ROC curve over {n_points} points from {where or 'the declared files'} for {score_name} "
            f"({claim.get('y_unit') or 'unit not declared'}), with the dotted chance diagonal at AUROC 0.5. "
            "No error bars are drawn: the interval in the result line above belongs to the claim, not to a point."
        )
    if mode == "bedroc_single":
        score_name = str(claim.get("y") or y).rpartition(".")[2] or "score"
        alpha = claim.get("alpha")
        exp_ = claim.get("random_expectation")
        exp_note = f" ({exp_})" if exp_ is not None else ""
        return (
            "The canvas: x axis fraction of the ranked list screened (1), y axis weighted share of the actives found (1). "
            f"Weighted enrichment curve (BEDROC alpha = {alpha}) over {n_points} points from {where or 'the declared files'} "
            f"for {score_name} ({claim.get('y_unit') or 'unit not declared'}), alongside the dotted chance ranking curve{exp_note}. "
            "No error bars are drawn: the interval in the result line above belongs to the claim, not to a point."
        )
    if mode == "topn_recovery":
        return (
            "The canvas: x axis screening selection (1), y axis share of actives recovered (1). "
            f"Active recovery across {n_points} points from {where or 'the declared files'}, comparing the shortlist recovery "
            "share against the library chance share, with horizontal lines at any finite claimed bounds. "
            "No error bars are drawn: the interval in the result line above belongs to the claim, not to a point."
        )
    if mode in ("value_summary", "difference_summary", "group_summary", "histogram", "running_mean", "cumulative_sum"):
        if mode == "group_summary":
            return (
                f"Two-panel group comparison over {n_points} observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)). "
                f"Panel a: side-by-side distribution histogram of {axis_label(claim, 'y', y)} split by {claim.get('x')}. "
                f"Panel b: running average vs number of observations for each group."
            )
        if mode == "value_summary":
            return (
                f"Two-panel figure over {n_points} observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)). "
                f"Panel a: frequency histogram of {axis_label(claim, 'y', y)} with uniform reference line. "
                f"Panel b: running average vs number of observations (1 to {n_points}) with claimed value/bounds, "
                f"final estimate, and shaded 95% CI band."
            )
        if mode == "difference_summary":
            return (
                f"Two-panel figure over {n_points} paired observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)). "
                f"Panel a: histogram of paired differences ({claim.get('y')} - {claim.get('x')}) with claimed, estimate, and 95% CI. "
                f"Panel b: running mean difference vs number of observations (1 to {n_points})."
            )
        if mode == "histogram":
            return (
                f"Histogram over {n_points} observations from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)) with claimed, estimate, and shaded 95% CI."
            )
        if mode == "running_mean":
            return (
                f"Running average vs number of observations (1 to {n_points}) from {where or 'the declared files'} "
                f"({n_units or '?'} {unit or 'row'}(s)) with claimed value/bounds, final estimate, and shaded 95% CI."
            )
        return (
            f"Cumulative total sum across observations (1 to {n_points}) from {where or 'the declared files'} "
            f"({n_units or '?'} {unit or 'row'}(s)) compared against the expected cumulative line (claimed x n)."
        )

    out = [axes, f"{n_points} points from {where or 'the declared files'}; one point is one row."]
    if unit and n_units and 1 < n_units <= MAX_UNIT_COLOURS:
        out.append(f"{n_units} {unit}(s), one colour per {unit}, each named in the key (matplotlib tab20).")
    elif unit and n_units:
        out.append(f"{n_units} {unit}(s), all points one colour, because more than {MAX_UNIT_COLOURS} colours cannot be read.")
    if identity_line:
        out.append(f"The straight line is y = x, at {LINE_PT} pt; both columns are in {claim.get('x_unit')}.")
    elif value_scatter(claim, [(0, 0)]):
        # A one-column claim: the value is spread over its resampling unit rather
        # than plotted against itself, and the horizontal lines are the claim's own
        # numbers. Each is named here, because an undefined line is decoration.
        lines = value_lines(claim)
        if lines:
            named = "; ".join(f"{name} at {v:g}" for v, name in lines)
            out.append(f"The value is spread over the {unit or 'row'} on the x axis, which is the axis "
                       f"the interval is taken over, not a second measured quantity. The horizontal "
                       f"lines, each at {LINE_PT} pt, are {named}.")
        else:
            out.append(f"The value is spread over the {unit or 'row'} on the x axis, which is the axis "
                       "the interval is taken over, not a second measured quantity. No reference line "
                       "is drawn, because the claim states no finite bound.")
    else:
        out.append("No reference line is drawn.")
    # The interval's kind is not named here: it is a bootstrap for most methods, Clopper-Pearson for binomial_count and
    # topn_recovery and a chi-square interval for pooled_sd, and the result line above already says which one and over what.
    out.append("No error bars are drawn: the interval in the result line above belongs to the claim, not to a point."
               if claim.get("ci_lo") is not None else "No error bars are drawn, and the result line above has no interval.")
    return " ".join(out)


def commentary(claim: dict, files: dict[str, list[str]], n_points: int = 0, units: list[str] | None = None,
               identity_line: bool = False, project: str = "", x: str = "", y: str = "", mode: str = "") -> str:
    """The companion text of a claim figure, written beside it as `<id>.commentary.md`: the claim's id, its statement, the result
    line (estimate, interval, units, claimed value, verdict, p, R squared, the checker's reason), the system the points came from
    and the caption (`marks`). The canvas carries none of it: the statement and verdict stopped being a suptitle on 2026-11-12
    and the caption stopped being drawn beneath the axes on 2026-11-13."""
    return "\n\n".join([f"# {claim.get('id')}", statement(claim), result_line(claim), data_line(claim, files, project),
                        marks(claim, files, n_points, units, identity_line, x, y, mode=mode)]) + "\n"


def pairs_for(root: Path, ctx: dict, claim: dict, sets: dict) -> tuple[list[tuple[float, float]], list[str] | None, str, str]:
    """(pairs, cluster labels, x column, y column) exactly as relate forms them; empty pairs if they cannot be formed."""
    only = next(iter(sets)) if len(sets) == 1 else None
    xd, x = _ref(str(claim["x"]), only)
    yd, y = _ref(str(claim["y"]), only)
    if xd not in sets or yd not in sets:
        return [], None, x, y
    unit = claim.get("resampling_unit")
    if xd == yd:
        rows = sets[xd]["rows"]
    else:
        rel: dict[str, Any] = next((r for r in ctx.get("relationships", []) if r.get("id") == claim.get("id")), {})
        key = rel.get("join")
        if not key:
            return [], None, x, y
        pr, report = join(sets[xd], sets[yd], key)
        if report["refused"]:
            return [], None, x, y
        rows = [{**r_, **l_} for l_, r_ in pr]
    if not rows or x not in rows[0] or y not in rows[0]:
        return [], None, x, y
    # A THREE-COLUMN CLAIM IS REBUILT AS ONE (`relate._paired`, `second`): the baseline travels inside the pair, so the
    # figure is drawn from exactly the rows the verdict was computed on, three columns' worth of drops included.
    second = str(claim.get("baseline") or "").rpartition(".")[2] or None
    if str(claim.get("method", "")) not in ALL_PAIRED_DIFFERENCE_METHODS or not second or second not in rows[0]:
        second = None
    pairs, clusters, _ = _paired(rows, x, y, unit if unit and unit in rows[0] else None, second=second)
    return pairs, clusters, x, y


def figure(claim: dict, pairs, clusters, x: str, y: str, files: dict[str, list[str]], set_by_style: frozenset[str] = frozenset()):
    """The matplotlib Figure of one claim, not yet saved or closed.

    THE LAYOUT (2026-11-13): the points, two axis lines with their major ticks and tick labels, an axis label with its unit on
    each, and a key only where there is more than one series. There is no text anywhere else: no suptitle, no title, no caption
    beneath the axes, no annotation, no grid, no box frame and no minor ticks. Until 2026-11-12 the claim's statement, result and
    data were a suptitle of up to a dozen lines and the verdict a coloured title; until 2026-11-13 a caption of up to two lines
    was drawn beneath the axes. All of it is in `<id>.commentary.md` (`commentary`, `marks`).

    What has a source, and what does not, is in the module docstring. In short: axis lines, their major ticks and the units in the
    labels are required by the guide, and the grid, the decorative elements and coloured text are the guide's "We avoid" list.
    Dropping the top and right spines, the minor ticks and the frame of the key is our choice, no source: none of them is an axis
    line and none carries data. Text is 7 pt and the y = x line 0.6 pt, both inside the guide's ranges.

    Every mark is defined in the commentary, from the same helpers that decide to draw it. Points are one colour unless they are
    coloured by resampling unit, and then the key names each unit; no colour encodes the verdict, which the canvas does not state.
    A claim with no points gets its labelled, empty axes, so that an absent figure is never read as an oversight.

    `set_by_style` names the rcParams keys an active figstyle sets. Those are left alone; the rest take `TEXT_RC`, so the text is
    7 pt at the size the figure is read at unless a lab style has decided otherwise.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    identity = identity_drawn(claim, pairs)
    spread = value_scatter(claim, pairs)
    curves = two_curves(claim, pairs)
    weighted = two_weighted_curves(claim, pairs)
    paired_scatter = two_series_scatter(claim, pairs)
    mode = plot_mode(claim, pairs)
    with matplotlib.rc_context(cast(Any, {k: v for k, v in TEXT_RC.items() if k not in set_by_style})):
        if mode == "group_summary":
            fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(FIG_W_IN, FIG_H_IN))
            _draw_group_summary(ax_l, ax_r, pairs, claim, x, y)
            for ax_i, tag in ((ax_l, "a"), (ax_r, "b")):
                _style_axes(ax_i)
                ax_i.text(-0.12, 1.03, tag, transform=ax_i.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
            fig.tight_layout(pad=PAD_IN)
            return fig
        if mode in ("value_summary", "difference_summary"):
            vals, ylabel = _series_values(claim, pairs)
            fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(FIG_W_IN, FIG_H_IN))
            _draw_histogram_panel(ax_l, vals, ylabel, claim, show_ref_lines=(mode == "difference_summary"))
            _draw_running_mean_panel(ax_r, vals, ylabel, claim)
            for ax_i, tag in ((ax_l, "a"), (ax_r, "b")):
                _style_axes(ax_i)
                ax_i.text(-0.12, 1.03, tag, transform=ax_i.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
            fig.tight_layout(pad=PAD_IN)
            return fig
        if mode in ("histogram", "running_mean", "cumulative_sum"):
            vals, ylabel = _series_values(claim, pairs)
            fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
            if mode == "histogram":
                _draw_histogram_panel(ax, vals, ylabel, claim, show_ref_lines=True)
            elif mode == "running_mean":
                _draw_running_mean_panel(ax, vals, ylabel, claim)
            else:
                _draw_cumulative_sum_panel(ax, vals, ylabel, claim)
            _style_axes(ax)
            fig.tight_layout(pad=PAD_IN)
            return fig
        if mode == "roc_single":
            fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
            labels_r = [p[0] for p in pairs]
            scores_r = [p[1] for p in pairs]
            score_name = str(claim.get("y") or y).rpartition(".")[2] or "score"
            fx, fy = roc_points(labels_r, scores_r)
            if fx:
                ax.plot(fx, fy, "-", lw=LINE_PT, color=POINT_COLOUR, label=f"{score_name} (AUC {float(claim['estimate']):.3f})")
            ax.plot([0, 1], [0, 1], ":", lw=LINE_PT, color="k", label="chance (0.500)")
            ax.legend(loc="lower right", frameon=False)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xlabel("false positive rate (1)")
            ax.set_ylabel("true positive rate (1)")
            _style_axes(ax)
            fig.tight_layout(pad=PAD_IN)
            return fig
        if mode == "bedroc_single":
            fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
            labels_b = [p[0] for p in pairs]
            scores_b = [p[1] for p in pairs]
            alpha_f = float(claim.get("alpha") or 20.0)
            score_name = str(claim.get("y") or y).rpartition(".")[2] or "score"
            fx, fy = bedroc_curve(labels_b, scores_b, alpha_f)
            if fx:
                ax.plot(fx, fy, "-", lw=LINE_PT, color=POINT_COLOUR, label=f"{score_name} (BEDROC {float(claim['estimate']):.3f})")
            cx, cy = bedroc_curve(labels_b, scores_b, alpha_f, expected=True)
            if cx:
                ax.plot(cx, cy, ":", lw=LINE_PT, color="k", label="chance ranking")
            ax.legend(loc="lower right", frameon=False)
            ax.set_xlim(0, 1)
            ax.set_xlabel("fraction of the ranked list screened (1)")
            ax.set_ylabel("weighted share of the actives found (1)")
            _style_axes(ax)
            fig.tight_layout(pad=PAD_IN)
            return fig
        if mode == "topn_recovery":
            fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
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
            ci_lo, ci_hi = claim.get("ci_lo"), claim.get("ci_hi")
            if (
                isinstance(ci_lo, (int, float))
                and isinstance(ci_hi, (int, float))
                and math.isfinite(ci_lo)
                and math.isfinite(ci_hi)
            ):
                ax.axhspan(float(ci_lo), float(ci_hi), color="#E69F00", alpha=0.20, label="95% Clopper-Pearson CI")
            for val, name in value_lines(claim):
                if name != "estimate":
                    ax.axhline(val, color="#D55E00", ls="--" if name == "claimed" else ":", lw=LINE_PT, label=f"{name} ({val:g})")
            if ax.get_legend_handles_labels()[1]:
                ax.legend(loc="best", frameon=False)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["chance (N/M)", "shortlist (k/K)"])
            ax.set_ylim(0, min(1.05, max(0.25, chance_val * 1.25, obs_val * 1.25, float(ci_hi or 0.0) * 1.15)))
            ax.set_xlabel("screening selection (1)")
            ax.set_ylabel("share of actives recovered (1)")
            _style_axes(ax)
            fig.tight_layout(pad=PAD_IN)
            return fig

        fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN))
        if weighted:
            # TWO WEIGHTED ENRICHMENT CURVES, and the claim is the vertical gap between them at the right-hand edge.
            # Three series, so a key is required; the chance curve is what each BEDROC is read against and it is a curve
            # and not a straight line, which is the whole difference between this canvas and the ROC one.
            labels = [p[0] for p in pairs]
            raw_alpha = claim.get("alpha")
            alpha = float(raw_alpha) if isinstance(raw_alpha, (int, float)) and not isinstance(raw_alpha, bool) else 0.0
            name_y, name_b = curve_names(claim, y)
            for scores, name, style, colour in (([p[1][0] for p in pairs], name_y, "-", POINT_COLOUR),
                                                ([p[1][1] for p in pairs], name_b, "--", "#8c8c8c")):
                fx, fy = bedroc_curve(labels, scores, alpha)
                if fx:
                    ax.plot(fx, fy, style, lw=LINE_PT, color=colour, label=name)
            cx, cy = bedroc_curve(labels, [p[1][0] for p in pairs], alpha, expected=True)
            if cx:
                ax.plot(cx, cy, ":", lw=LINE_PT, color="k", label="chance ranking")
            if ax.get_legend_handles_labels()[1]:
                ax.legend(loc="lower right", frameon=False)
            ax.set_xlim(0, 1)
        elif curves:
            # TWO ROC CURVES, and the claim is the area between them. Two series, so a key is permitted and required; the
            # chance diagonal is the reference line both AUROCs are read against and is defined in the commentary.
            labels = [p[0] for p in pairs]
            name_y, name_b = curve_names(claim, y)
            for scores, name, style in (([p[1][0] for p in pairs], name_y, "-"), ([p[1][1] for p in pairs], name_b, "--")):
                fx, fy = roc_points(labels, scores)
                if fx:
                    ax.plot(fx, fy, style, lw=LINE_PT, color=POINT_COLOUR if style == "-" else "#8c8c8c", label=name)
            ax.plot([0, 1], [0, 1], ":", lw=LINE_PT, color="k", label="chance")
            if ax.get_legend_handles_labels()[1]:
                ax.legend(loc="lower right", frameon=False)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        elif paired_scatter:
            xs = [p[0] for p in pairs]
            ys = [p[1][0] for p in pairs]
            bs = [p[1][1] for p in pairs]
            name_y, name_b = curve_names(claim, y)
            ms = 3 if len(xs) > 200 else 4.5
            alpha_p = 0.45 if len(xs) > 200 else 0.8
            ax.plot(xs, ys, "o", ms=ms, alpha=alpha_p, color=POINT_COLOUR, label=name_y)
            ax.plot(xs, bs, "^", ms=ms, alpha=alpha_p, color="#8c8c8c", label=name_b)
            if identity:
                lo = min(min(xs), min(ys), min(bs))
                hi = max(max(xs), max(ys), max(bs))
                ax.plot([lo, hi], [lo, hi], "k-", lw=LINE_PT)
            ax.legend(loc="best", frameon=False)
        elif pairs and spread:
            # A one-column claim: the value up the y axis, the resampling unit along
            # the x axis. Plotting it against itself put every point on the diagonal
            # and showed nothing about the spread, which is the whole reason a value
            # claim has an interval.
            xs, ys, ticks, ticklabels = value_points(pairs, clusters)
            labels = sorted(set(clusters)) if clusters else []
            if clusters and 1 < len(labels) <= MAX_UNIT_COLOURS:
                cmap = plt.get_cmap("tab20")
                for i, lab in enumerate(labels):
                    sel = [k for k, c in enumerate(clusters) if c == lab]
                    ax.plot([xs[k] for k in sel], [ys[k] for k in sel], "o", ms=4,
                            alpha=0.8, color=cmap(i % 20), label=lab)
                ax.legend(ncol=2, title=claim.get("resampling_unit"), loc="best", frameon=False)
            else:
                ax.plot(xs, ys, "o", ms=3 if len(xs) > 200 else 5,
                        alpha=0.35 if len(xs) > 200 else 0.8, color=POINT_COLOUR)
            # Each reference line carries its own dash pattern and its name in the key. What this
            # replaced (2026-11-20, project owner) drew the claimed lower bound, the claimed upper
            # bound and the estimate as THREE IDENTICAL BLACK LINES WITH NO KEY, discarding the
            # name: indistinguishable from one another, and exactly coincident whenever claimed
            # equals the estimate, so the figure asserted three different things with one mark. The
            # guide asks for a key in place of a description given elsewhere, and the house rule
            # permits one wherever there is more than one series, which three lines are.
            for value, name in value_lines(claim):
                ax.axhline(value, color="k", lw=LINE_PT, label=name,
                           ls="-" if name == "estimate" else ("--" if name == "claimed" else ":"))
            if value_lines(claim):
                # One legend for the whole axes, drawn after the lines so it carries both the unit
                # colours and the line names; calling ax.legend twice replaces rather than adds. No
                # title here, because the key now mixes units with reference lines and a unit title
                # over both would be false.
                _, _labels = ax.get_legend_handles_labels()
                if len(_labels) > 1:
                    ax.legend(ncol=2, loc="best", frameon=False)
            if ticks:
                ax.set_xticks(ticks)
                ax.set_xticklabels(ticklabels, rotation=90 if len(ticks) > 6 else 0)
        elif pairs:
            xs = [a for a, _ in pairs]
            ys = [b for _, b in pairs]
            labels = sorted(set(clusters)) if clusters else []
            if clusters and 1 < len(labels) <= MAX_UNIT_COLOURS:
                cmap = plt.get_cmap("tab20")
                for i, lab in enumerate(labels):
                    sel = [k for k, c in enumerate(clusters) if c == lab]
                    ax.plot([xs[k] for k in sel], [ys[k] for k in sel], "o", ms=4, alpha=0.8, color=cmap(i % 20), label=lab)
                # the key, which the guide asks for in place of a colour description; its frame is a line carrying no data, so
                # frameon=False (our choice, no source). Its sizes come from rcParams, so a figstyle reaches them.
                ax.legend(ncol=2, title=claim.get("resampling_unit"), loc="best", frameon=False)
            else:
                ax.plot(xs, ys, "o", ms=3 if len(xs) > 200 else 5, alpha=0.35 if len(xs) > 200 else 0.8, color=POINT_COLOUR)
            if identity:
                lo, hi = min(min(xs), min(ys)), max(max(xs), max(ys))
                ax.plot([lo, hi], [lo, hi], "k-", lw=LINE_PT)
        if weighted:
            # Both axes are shares, so both units are 1; the columns' own units are on neither axis and are in the commentary.
            ax.set_xlabel("fraction of the ranked list screened (1)")
            ax.set_ylabel("weighted share of the actives found (1)")
        elif curves:
            # Both axes are rates, so both units are 1; the columns' own units are on neither axis and are in the commentary.
            ax.set_xlabel("false positive rate (1)")
            ax.set_ylabel("true positive rate (1)")
        elif paired_scatter:
            name_y, name_b = curve_names(claim, y)
            yu = claim.get("y_unit") or "unit not declared"
            bu = claim.get("baseline_unit") or "unit not declared"
            ax.set_xlabel(axis_label(claim, "x", x))
            ax.set_ylabel(f"{name_y}, {name_b} ({yu})" if yu == bu else f"{name_y} ({yu}) / {name_b} ({bu})")
        elif spread:
            ax.set_xlabel(claim.get("resampling_unit") or "row (file order)")
            ax.set_ylabel(axis_label(claim, "y", y))
        else:
            ax.set_xlabel(axis_label(claim, "x", x))
            ax.set_ylabel(axis_label(claim, "y", y))
        ax.grid(False)                                            # the guide's "We avoid": "Background gridlines"
        for side in ("top", "right"):                             # our choice, no source: not axis lines, and no data on them
            ax.spines[side].set_visible(False)
        ax.minorticks_off()                                       # our choice, no source: tick marks with no tick label
        ax.tick_params(which="both", top=False, right=False)      # ticks on the two axis lines only (our choice, no source)
        fig.tight_layout(pad=PAD_IN)
    return fig


def draw(claim: dict, pairs, clusters, x: str, y: str, files: dict[str, list[str]], out: Path,
         set_by_style: frozenset[str] = frozenset()) -> None:
    fig = figure(claim, pairs, clusters, x, y, files, set_by_style)   # selects the Agg backend before pyplot is used
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    try:
        fig.savefig(buf, dpi=DPI, format="png")
    finally:
        plt.close(fig)
    atomic_write_bytes(out, buf.getvalue())


def style_choice(root: Path, ctx: dict) -> tuple[Path, str] | None:
    """The style file asked for and where the request came from, or None when nobody asked.

    `[project].figstyle` in context.toml wins over the environment variable CLAIMCHECK_FIGSTYLE, and a key that turns out to be unusable does not fall back to the
    variable. A relative key is read from `root`, the directory holding context.toml; a relative variable from the working directory. An empty value is no value.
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
    """(the rcParams the style file sets, its path); (None, None) when no style is asked for or the one asked for cannot be used.

    A style that cannot be used prints ONE warning and the figures are drawn without one: the verdicts were written before this step and are not touched. The file
    is parsed once, here, so matplotlib reports a bad line once and not once per figure. `Any` because matplotlib is imported only when a style is asked for.
    """
    choice = style_choice(Path(root), ctx)
    if choice is None:
        return None, None
    path, origin = choice

    def refuse(why: str) -> tuple[None, None]:
        print(f"WARNING claimcheck.figures: figstyle {path} (from {origin}) {why}; the figures are drawn with the default look. "
              "The verdicts are unaffected.", file=sys.stderr)
        return None, None

    if not path.is_file():
        return refuse("does not exist or is not a file")
    import matplotlib

    try:
        return matplotlib.rc_params_from_file(path, use_default_template=False), path
    except (OSError, ValueError) as exc:                            # unreadable, or not text (UnicodeDecodeError is a ValueError)
        return refuse(f"could not be read as a matplotlib style ({type(exc).__name__}: {' '.join(str(exc).split())})")


def _styled(params: Any) -> contextlib.AbstractContextManager[Any]:
    """matplotlib's style context for `params`, or nothing at all when there is no style: the code that ran before styles existed."""
    if params is None:
        return contextlib.nullcontext()
    from matplotlib import style

    return style.context(params)


def build(root: Path | str, out_dir: Path | str) -> list[dict]:
    root, out_dir = Path(root), Path(out_dir)
    ctx = tomllib.loads((root / "context.toml").read_text())
    verdicts = json.loads((root / "results" / "claims.json").read_text())
    files = {d["id"]: list(d.get("files", [])) for d in ctx.get("datasets", [])}
    proj = ctx.get("project") or {}
    project = str(proj.get("name") or proj.get("title") or verdicts.get("project") or "")   # the system, for the commentary
    sets = {}
    for d in ctx.get("datasets", []):
        try:
            sets[d["id"]] = load_dataset(root, d)
        except (DatasetError, OSError):
            continue                     # the verdict already says why; the figure states it
    params, style_path = load_style(root, ctx)
    # Snakemake does not track the style (the figures are a side effect of check_claims and the variable is not an input), so the figures name the style that drew them.
    styled = ({"figstyle": str(style_path), "figstyle_sha256": hashlib.sha256(style_path.read_bytes()).hexdigest()[:16]}
              if style_path is not None else {})
    rel_meta = {
        str(r.get("id")): {k: r[k] for k in ("plot", "group_labels") if k in r}
        for r in ctx.get("relationships", []) if r.get("id")
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for claim in verdicts.get("relationships", []):
        extra_meta = rel_meta.get(str(claim.get("id")))
        if extra_meta:
            claim = {**extra_meta, **claim}
        try:
            pairs, clusters, x, y = pairs_for(root, ctx, claim, sets)
        except DatasetError:
            pairs, clusters, x, y = [], None, str(claim.get("x")), str(claim.get("y"))
        path = out_dir / f"{claim['id']}.png"
        with _styled(params):
            draw(claim, pairs, clusters, x, y, files, path, frozenset(params or ()))
        note = out_dir / f"{claim['id']}.commentary.md"
        # what the canvas does not carry: the statement, the result, the verdict, the system, and the caption
        atomic_write_text(note, commentary(claim, files, len(pairs), clusters, identity_drawn(claim, pairs), project, x, y, mode=plot_mode(claim, pairs)))

        def rel(p: Path) -> str:
            return str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
        index.append({"id": claim["id"], "verdict": claim.get("verdict"), "n_points": len(pairs), "figure": rel(path),
                      "commentary": rel(note), **styled})
    atomic_write_text(out_dir / "index.json", json.dumps(index, indent=1) + "\n")
    return index


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    # The shared `check_claims` rule runs this after the verdicts are written, so a missing plotting library must not fail the rule (Snakemake
    # would delete results/claims.json). It warns and exits 0; the verdicts stand without figures.
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print(f"WARNING claimcheck.figures: matplotlib is not importable with {sys.executable}; no claim figures written to {argv[1]}. "
              "The verdicts are unaffected. Install matplotlib in that environment or set CLAIMCHECK_PY.", file=sys.stderr)
        return 0
    index = build(argv[0], argv[1])
    counts: dict[str, int] = {}
    for r in index:
        counts[str(r["verdict"])] = counts.get(str(r["verdict"]), 0) + 1
    in_style = f" (style {index[0]['figstyle']})" if index and "figstyle" in index[0] else ""
    print(f"{len(index)} claim figures in {argv[1]}{in_style}: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
