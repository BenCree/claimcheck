"""Recompute what a project claims about its data, and say whether the data agree.

A claim is one `[[relationships]]` entry in `context.toml`: two columns, a statistic (its `method`), and the value or
the range that somebody says it has. This module reads the columns, computes the statistic again, and puts a 95%
interval around it: how far the number could move if the data were collected again. The claim is held against that
interval and not against the new number itself, because with few rows even a true claim misses the number by a wide
margin.

    agrees        the claimed value lies inside the interval
    refuted       the claimed value lies outside the interval
    unverifiable  the data cannot tell: the statistic is not defined, there are too few rows, or the interval is so
                  wide that claims which contradict each other all fit into it

A claimed range agrees if the whole interval lies inside it, and is refuted if the two do not overlap. Anything in
between is unverifiable, and `unverifiable` is never a pass.

Most intervals are made by drawing the data again many times, with repeats, which is called a bootstrap. What is drawn
is a whole `resampling_unit`: all rows of one compound, say, or of one simulation. Rows that belong together are not
independent, and drawing them one by one would make the interval too narrow. The claim or its dataset has to name the
column that holds the unit. claimcheck does not guess it, and without one it takes every row for independent.

First come the statistics, with a function of its own for each kind of claim that is judged in a special way. Then
comes `METHODS`, the table that says for each `method` what to compute and how to report it, and then the code that
reads the claims and judges them. `check` does all of it for one project, and `main` is the command.
`docs/REFERENCE.md` lists every method and every key of a claim.

    python -m claimcheck.relate PROJECT [OUT.json]

This writes `results/claims.json` in the project unless you name another file.
"""

from __future__ import annotations

import argparse
import bisect
import functools
import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeGuard

from claimcheck._io import atomic_write_text, command, read_context, read_json
from claimcheck.datasets import LEVEL_RANK, LEVELS, canonical_level, join
from claimcheck.datasets import load as load_dataset
from claimcheck.exceptions import DatasetError, ProjectError

__all__ = [
    "AGREES",
    "ALL_PAIRED_DIFFERENCE_METHODS",
    "ALPHA_METHODS",
    "DENOMINATORS",
    "ESTIMATORS",
    "FAMILY_METHODS",
    "INTERVALS",
    "KNOWN_ANSWER_TOL",
    "MAX_INFORMATIVE_WIDTH",
    "METHODS",
    "METHOD_RANGE",
    "MIN_UNITS_PER_CLASS",
    "N_BOOT",
    "PAIRED_DIFFERENCE_METHODS",
    "PAIRED_METRIC_DIFFERENCE_METHODS",
    "PERMUTATION_TIE_TOL",
    "POOLED_METHODS",
    "POOL_BF_P_MIN",
    "POOL_BOOTSTRAP_MIN_GROUPS",
    "POOL_FMAX_ALPHA",
    "POOL_FMAX_MIN_DF",
    "REFUTED",
    "RELATIONSHIP_KEYS",
    "REPLICATE_MEANS",
    "SEED",
    "SIGN_EVENTS",
    "SIGN_TEST_EXACT_MAX_N",
    "STATUS",
    "STRATIFIED_METHODS",
    "TIE_TOL_METHODS",
    "TWO_CLASS_METHODS",
    "UNVERIFIABLE",
    "Difference",
    "Method",
    "as_extreme",
    "bedroc",
    "bedroc_alpha",
    "bedroc_difference",
    "bedroc_difference_alpha",
    "bedroc_random_expectation",
    "beta_ppf",
    "binomial_p",
    "bootstrap_ci",
    "brown_forsythe",
    "check",
    "chi2_cdf",
    "chi2_ppf",
    "clopper_pearson",
    "columns_of",
    "declared_unit",
    "default_width_limit",
    "effective_replicates",
    "f_sf",
    "family_adjust",
    "fmax_critical",
    "holm_adjust",
    "hypergeom_tails",
    "join_collision",
    "join_collision_message",
    "joined_rows",
    "kendall",
    "kendall_tie_tol",
    "mae_difference",
    "main",
    "maxT_adjust",
    "mid_ranks",
    "no_label_refusal",
    "no_verdicts",
    "one_value",
    "paired_raw_swap_p",
    "paired_swap_p",
    "pearson",
    "pearson_difference",
    "permutation_p",
    "pool_check_outcome",
    "pooled_chi2_interval",
    "pooling_trigger",
    "read_verdicts",
    "roc_auc",
    "roc_auc_difference",
    "sign_test_p",
    "spearman",
    "spearman_difference",
    "spearman_difference_tie_tol",
    "spearman_tie_tol",
    "stored",
    "stratified_bootstrap",
    "stratified_shift",
    "unit_label",
    "units_with",
]

#: The three answers. `unverifiable` means that the check could not decide, which is not the same as a wrong claim.
AGREES, REFUTED, UNVERIFIABLE = "agrees", "refuted", "unverifiable"
#: What each answer makes of the belief that rests on the claim. `claimcheck.jobs` answers with the same three words.
STATUS = {AGREES: "measured", REFUTED: "falsified", UNVERIFIABLE: "untested"}

#: How often the data are drawn again, and where the random numbers start. 2,000 draws put the ends of the interval of
#: a correlation right to about two decimals and take little time. The seed is fixed so that the same data always give
#: the same interval.
N_BOOT, SEED = 2000, 20260815

#: The widest interval that lets a claimed correlation agree. r runs from -1 to 1, so an interval of width 1 covers
#: half of everything it could be, and a claim inside a wider one has not been tested by much. Other statistics get
#: half of their own span (`default_width_limit`). A value without a largest or smallest possible number, such as an
#: error in kcal/mol, gets no limit. A claim can set its own with `max_ci_width`.
MAX_INFORMATIVE_WIDTH = 1.0

#: How close r has to come to a claimed 1 or -1. Two programs that compute the same number still differ in the last
#: digits, as an analytical derivative and a finite difference do. A relative difference of 1e-7 takes 5e-15 off r, and
#: then the narrow interval leaves out the 1. This allowance covers a relative difference of about 1.4e-6, and no other
#: claimed value gets one.
KNOWN_ANSWER_TOL = 1e-12

#: A shuffled statistic that is as far from the null value as the observed one has to count as extreme, and rounding
#: can hide that it is: 8/9 and 1/9 are equally far from 0.5, but in floating point 8/9 comes out nearer. This margin
#: is far above such rounding errors (about 1e-16) and far too small to matter otherwise. It can only make a p larger.
PERMUTATION_TIE_TOL = 1e-12


def as_extreme(r: float, obs: float, centre: float = 0.0) -> bool:
    """Whether a shuffled statistic r lies at least as far from the null value as the observed one.

    The null value (`centre`) is what the statistic is on average when there is nothing to find: 0 for a correlation,
    0.5 for `roc_auc`.

    Examples
    --------
    8/9 is as far above 0.5 as 1/9 is below it.

    >>> as_extreme(8 / 9, 1 / 9, centre=0.5)
    True
    """
    return abs(r - centre) >= abs(obs - centre) - PERMUTATION_TIE_TOL


def one_value(vs: Sequence[float]) -> bool:
    """Whether all values of a column are the same. The column must not be empty.

    The values themselves are compared, because a spread computed from them is not always exactly 0: with rounding, the
    mean of ten copies of 0.1 can come out as 0.09999999999999999.
    """
    return min(vs) == max(vs)


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson's correlation r: how close the points lie to a straight line, from -1 to 1.

    It is None with fewer than three points, or when a column holds one value only. Such data say nothing about a
    relation, while a 0 would read as "there is none".

    Examples
    --------
    >>> pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    1.0
    >>> pearson([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None
    True
    """
    n = len(xs)
    if n < 3 or one_value(xs) or one_value(ys):
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    # The squares of very small differences can come out as 0 although the values differ.
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    # Rounding can take a perfect line to 1.0000000000000002.
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def mid_ranks(vs: Sequence[float]) -> list[float]:
    """The rank of each value, counted from 1. Equal values share the mean of their ranks.

    Different ranks would invent an order between equal values. Ranking the ranks again changes nothing, so a statistic
    that reads only the order, such as `roc_auc`, is the same on the ranks as on the values. `paired_swap_p` uses that
    to bring two columns to one scale.

    Examples
    --------
    >>> mid_ranks([5.0, 1.0, 5.0, 3.0])
    [3.5, 1.0, 3.5, 2.0]
    """
    order = sorted(range(len(vs)), key=lambda i: vs[i])
    out = [0.0] * len(vs)
    # Each turn takes one run of equal values, from place i to place j of the sorted list.
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vs[order[j + 1]] == vs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman's rho: does y rise whenever x rises, whatever the shape of the curve?

    It is Pearson's r of the ranks, and it is None in the same cases. Computed binding energies often follow measured
    affinities along a curve. Pearson's r is lower for a curve than for a line and Spearman's is not, so which of the
    two is meant is part of the claim.

    Examples
    --------
    >>> spearman([1.0, 2.0, 3.0, 4.0], [1.0, 8.0, 27.0, 64.0])
    1.0
    >>> round(pearson([1.0, 2.0, 3.0, 4.0], [1.0, 8.0, 27.0, 64.0]), 3)
    0.951
    """
    return pearson(mid_ranks(xs), mid_ranks(ys))


def roc_auc(xs: list[float], ys: list[float]) -> float | None:
    """Area under the ROC curve: the chance that a random positive scores higher than a random negative.

    It answers "does the score put the active compounds above the inactive ones?". 1 is a perfect ranking, 0.5 is what
    a score without any skill gets, and 0 is a perfect ranking upside down. A positive and a negative with the same
    score count as half a success. See `docs/roc_auc.md`.

    Parameters
    ----------
    xs
        The label: 1 for a positive, 0 for a negative. Any number from 0.5 on is read as positive.
    ys
        The score. Higher has to mean more likely positive. Docking scores are better when they are lower, so negate
        them in the table first.

    Returns
    -------
    float or None
        None without a positive or without a negative. A 0.5 would look like a score without skill, although the
        actives may only have been lost on the way to the table.

    Examples
    --------
    Eight of the nine pairs of a positive and a negative are in the right order.

    >>> round(roc_auc([1, 1, 1, 0, 0, 0], [9.0, 8.0, 2.5, 3.0, 2.0, 1.0]), 3)
    0.889
    """
    if not xs or len(xs) != len(ys):
        return None
    pos = [i for i, v in enumerate(xs) if v >= 0.5]
    neg = [i for i, v in enumerate(xs) if v < 0.5]
    if not pos or not neg:
        return None
    # The ranks of the positives, minus the smallest sum that they can have, count the pairs that a positive wins. This
    # is the U of the Mann-Whitney test. Equal scores share a rank, so a pair of them counts one half.
    rank = mid_ranks(ys)
    n_pos, n_neg = len(pos), len(neg)
    u = sum(rank[i] for i in pos) - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)


# Is one score better than another? Two separate intervals can overlap although it is, because most of their width
# comes from which compounds happened to be tested, and that is the same for both scores. The methods called
# `..._difference` therefore compute both numbers on the same rows and subtract, y minus baseline. The two scores of a
# row travel as one pair, `(y, baseline)`, so that every draw of the bootstrap keeps them together.


def _unpack_paired(xs: list[float], ys: list[tuple[float, float]]) -> tuple[list[float], list[float]] | None:
    """The pairs `(y, baseline)` as two columns, or None when the rows do not hold pairs."""
    if not xs or len(xs) != len(ys):
        return None
    try:
        a = [float(v[0]) for v in ys]
        b = [float(v[1]) for v in ys]
    except (TypeError, IndexError, ValueError):
        return None
    return a, b


def _paired_difference(
    statistic: Callable[[list[float], list[float]], float | None], xs: list[float], ys: list[tuple[float, float]]
) -> float | None:
    """One statistic of the first score minus the same statistic of the second. None when either is not defined."""
    unpacked = _unpack_paired(xs, ys)
    if unpacked is None:
        return None
    a, b = unpacked
    first, second = statistic(xs, a), statistic(xs, b)
    if first is None or second is None:
        return None
    return first - second


def roc_auc_difference(xs: list[float], ys: list[tuple[float, float]]) -> float | None:
    """ROC AUC of one score minus ROC AUC of another on the same rows. Positive if the first score is better.

    `xs` is the label as in `roc_auc`, and `ys` holds the pair `(y, baseline)` of each row. The result lies between -1
    and 1, and a score against its own copy gives exactly 0. When an AUC is not defined it is None, because a 0 would
    say that the two scores are equally good. See `docs/roc_auc_difference.md`.

    Examples
    --------
    >>> labels = [1, 1, 1, 0, 0, 0]
    >>> perfect, good = [9.0, 8.0, 7.0, 3.0, 2.0, 1.0], [9.0, 8.0, 2.5, 3.0, 2.0, 1.0]
    >>> round(roc_auc_difference(labels, list(zip(perfect, good))), 3)
    0.111
    """
    return _paired_difference(roc_auc, xs, ys)


def _column_swap_p(
    xs: list[float],
    a: list[float],
    b: list[float],
    clusters: list[str] | None,
    n_perm: int,
    estimate: Callable[..., float | None],
) -> tuple[float, float] | None:
    """The swap test of `paired_swap_p` for the scores a and b as they are: its p, and the smallest p it can give."""
    obs = estimate(xs, list(zip(a, b, strict=True)))
    if obs is None:
        return None
    # The rows of one unit are swapped together or not at all, because they are not independent.
    if clusters is None:
        idx_by: dict[str, list[int]] = {str(i): [i] for i in range(len(xs))}
    else:
        idx_by = {}
        for i, c in enumerate(clusters):
            idx_by.setdefault(c, []).append(i)
    if len(idx_by) < 3:
        return None
    # Toss, swap, compute again, and count the differences that are at least as large as the observed one.
    rng = random.Random(SEED + 2)
    hits = done = 0
    for _ in range(n_perm):
        first, second = list(a), list(b)
        for rows in idx_by.values():
            if rng.random() < 0.5:
                for i in rows:
                    first[i], second[i] = b[i], a[i]
        d = estimate(xs, list(zip(first, second, strict=True)))
        if d is None:
            continue
        done += 1
        if as_extreme(d, obs, 0.0):
            hits += 1
    if done < n_perm // 2:
        return None
    # The data as they are count as one more toss, so the p is never 0.
    return ((hits + 1) / (done + 1), 1.0 / (done + 1))


def paired_swap_p(
    pairs: list[tuple[float, tuple[float, float]]],
    clusters: list[str] | None,
    n_perm: int = N_BOOT,
    estimate: Callable[..., float | None] | None = None,
) -> tuple[float, float] | None:
    """Two-sided p for the difference of two scores, made by swapping the two columns at random.

    If the two scores are equally good, they can change places and nobody will notice. So every unit tosses a coin, and
    on heads the two scores of all its rows are swapped. The p says how often a difference as large as the observed one
    comes up that way. `permutation_p` would not do here. It shuffles the scores against the label, which makes both of
    them useless. Useless scores differ by chance more than good ones do, so a real difference between two good scores
    would often be missed.

    A swap puts values of both columns into one column, so both are replaced by their ranks first. If one score has
    many ties and the other has few, the p is only approximate. The verdict on the claim comes from the interval, not
    from this p.

    Parameters
    ----------
    pairs
        `(x, (y, baseline))` for each row.
    clusters
        The unit of each row, or None if every row stands alone.
    n_perm
        How many times all the coins are tossed.
    estimate
        The statistic, by default `roc_auc_difference`. It must stay the same when a column is replaced by its ranks,
        and change its sign when the two columns change places. Nothing here notices if it does not.

    Returns
    -------
    tuple or None
        The p, and the smallest p that this many tosses can give. None with fewer than three units, or when the
        statistic is not defined for the rows as they are or for more than half of the tosses.
    """
    if estimate is None:
        estimate = roc_auc_difference
    xs = [p[0] for p in pairs]
    try:
        a = mid_ranks([float(p[1][0]) for p in pairs])
        b = mid_ranks([float(p[1][1]) for p in pairs])
    except (TypeError, IndexError, ValueError):
        return None
    return _column_swap_p(xs, a, b, clusters, n_perm, estimate)


@functools.lru_cache(maxsize=64)
def _bedroc_weights(n_total: int, alpha: float) -> tuple[float, ...]:
    """The weight of each place in a ranked list, best place first: exp(-alpha * k / N) at place k of N.

    They are kept because the bootstrap asks for the same ones again and again.
    """
    return tuple(math.exp(-alpha * k / n_total) for k in range(1, n_total + 1))


def _bedroc_bounds(n_pos: int, n_total: int, alpha: float) -> tuple[float, float, float] | None:
    """The summed weight of the positives in the worst ranking, in the best one, and in a random one on average.

    None when all places weigh the same, which rounding brings about when alpha is extremely large or small.
    """
    w = _bedroc_weights(n_total, alpha)
    s_min, s_max = math.fsum(w[n_total - n_pos :]), math.fsum(w[:n_pos])
    if not s_max > s_min:
        return None
    return s_min, s_max, n_pos * math.fsum(w) / n_total


def bedroc_random_expectation(n_pos: int, n_total: int, alpha: float) -> float | None:
    """The BEDROC that a random ranking gets on average. This, and not 0, is what a BEDROC is compared with.

    It is always above 0, and it depends mainly on the share of positives and on alpha. None without a positive or
    without a negative, or when alpha is not a positive number.

    Examples
    --------
    >>> round(bedroc_random_expectation(7, 357, 20.0), 4), round(bedroc_random_expectation(178, 357, 20.0), 4)
    (0.0604, 0.4986)
    """
    if not (0 < n_pos < n_total) or not (math.isfinite(alpha) and alpha > 0):
        return None
    b = _bedroc_bounds(n_pos, n_total, alpha)
    if b is None:
        return None
    s_min, s_max, s_random = b
    return (s_random - s_min) / (s_max - s_min)


def bedroc(xs: list[float], ys: list[float], alpha: float) -> float | None:
    """BEDROC: how well a score puts the positives at the very top of the list, from 0 (worst) to 1 (best).

    A screen tests only the top of its list, but for `roc_auc` one place up is worth the same everywhere. Here a
    positive at place k of N weighs exp(-alpha * k / N), so the first places count most. The sum S of these weights is
    then put on a scale from the worst ranking to the best one, (S - S_min) / (S_max - S_min). A random ranking does
    not get 0, see `bedroc_random_expectation`.

    The definition is from Truchon and Bayly, J. Chem. Inf. Model. 2007, 47, 488, https://doi.org/10.1021/ci600426e.
    See also `docs/bedroc.md`.

    Parameters
    ----------
    xs, ys
        The label and the score, read as in `roc_auc`: higher has to mean more likely positive.
    alpha
        How much the top counts. At 20, the first 8% of the list hold 80% of the weight. There is no default, because
        another alpha asks another question.

    Returns
    -------
    float or None
        None without a positive or without a negative, or when alpha is not a positive number.

    Examples
    --------
    Two rankings of 10 actives among 1,000 compounds that `roc_auc` can hardly tell apart. One has half of the actives
    at the very top, the other has all of them a quarter of the way down.

    >>> def ranking(places):
    ...     return [1.0 if k in places else 0.0 for k in range(1, 1001)], [-float(k) for k in range(1, 1001)]
    >>> top, quarter = ranking([1, 2, 3, 4, 5, 496, 497, 498, 499, 500]), ranking(range(248, 258))
    >>> round(roc_auc(*top), 3), round(roc_auc(*quarter), 3)
    (0.753, 0.751)
    >>> round(bedroc(*top, alpha=20), 3), round(bedroc(*quarter, alpha=20), 3)
    (0.525, 0.007)
    """
    if not xs or len(xs) != len(ys):
        return None
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        return None
    n_total = len(xs)
    n_pos = sum(1 for v in xs if v >= 0.5)
    if n_pos == 0 or n_pos == n_total:
        return None
    alpha = float(alpha)
    bounds = _bedroc_bounds(n_pos, n_total, alpha)
    if bounds is None:
        return None
    s_min, s_max, _ = bounds
    w = _bedroc_weights(n_total, alpha)
    # Go down the list, best score first. Compounds with equal scores share the mean weight of the places that they
    # take up together, as if their order were random. Ties are common here, because the bootstrap draws rows more than
    # once.
    order = sorted(range(n_total), key=lambda i: -ys[i])
    parts: list[float] = []
    i = 0
    while i < n_total:
        j = i
        while j + 1 < n_total and ys[order[j + 1]] == ys[order[i]]:
            j += 1
        if j == i:
            if xs[order[i]] >= 0.5:
                parts.append(w[i])
        else:
            in_block = sum(1 for k in range(i, j + 1) if xs[order[k]] >= 0.5)
            if in_block:
                parts.append(in_block * math.fsum(w[i : j + 1]) / (j - i + 1))
        i = j + 1
    # Rounding can take a perfect ranking to 1.0000000000000002.
    return min(1.0, max(0.0, (math.fsum(parts) - s_min) / (s_max - s_min)))


def bedroc_alpha(alpha: float) -> Callable[[list[float], list[float]], float | None]:
    """`bedroc` with alpha filled in, because the bootstrap and the shuffling pass on two columns and nothing else."""

    def estimate(xs: list[float], ys: list[float]) -> float | None:
        return bedroc(xs, ys, alpha)

    return estimate


def _bedroc_needs_alpha(xs: list[float], ys: list[float]) -> float | None:
    """What `METHODS` holds for `bedroc` until a claim says its alpha: without one there is no value."""
    return None


def bedroc_difference(xs: list[float], ys: list[tuple[float, float]], alpha: float) -> float | None:
    """BEDROC of one score minus BEDROC of another on the same rows. Positive if the first score is better.

    It takes the label and the pairs `(y, baseline)` like `roc_auc_difference`, and one alpha for both scores. Two
    equally good scores give 0, although a random ranking has a BEDROC above 0: that value depends only on the rows,
    the label and alpha, so it is the same for both and drops out. None when either BEDROC is not defined. See
    `docs/bedroc_difference.md`.
    """
    return _paired_difference(bedroc_alpha(alpha), xs, ys)


def bedroc_difference_alpha(alpha: float) -> Callable[[list[float], list[tuple[float, float]]], float | None]:
    """`bedroc_difference` with alpha filled in, like `bedroc_alpha`. Both scores get the same one."""

    def estimate(xs: list[float], ys: list[tuple[float, float]]) -> float | None:
        return bedroc_difference(xs, ys, alpha)

    return estimate


def _bedroc_difference_needs_alpha(xs: list[float], ys: list[tuple[float, float]]) -> float | None:
    """What `METHODS` holds for `bedroc_difference` until a claim says its alpha."""
    return None


def spearman_difference(xs: list[float], ys: list[tuple[float, float]]) -> float | None:
    """Spearman's rho of y with x minus the rho of baseline with x, on the same rows. Positive if y has the higher one.

    It lies between -2 and 2. None when either rho is not defined, see `spearman`.
    """
    return _paired_difference(spearman, xs, ys)


def spearman_difference_tie_tol(tol: float) -> Callable[[list[float], list[tuple[float, float]]], float | None]:
    """`spearman_difference` with all three columns rounded to multiples of `tol` first, see `spearman_tie_tol`."""
    one = spearman_tie_tol(tol)

    def estimate(xs: list[float], ys: list[tuple[float, float]]) -> float | None:
        return _paired_difference(one, xs, ys)

    return estimate


def pearson_difference(xs: list[float], ys: list[tuple[float, float]]) -> float | None:
    """Pearson's r of y with x, minus the r of baseline with x, on the same rows. Positive if y has the higher one.

    It lies between -2 and 2. None when either r is not defined, see `pearson`.
    """
    return _paired_difference(pearson, xs, ys)


def _mae(xs: list[float], ys: list[float]) -> float:
    """The mean absolute error of y against x: how far the two are apart on average. There has to be a row."""
    return math.fsum(abs(y - x) for x, y in zip(xs, ys, strict=True)) / len(xs)


def mae_difference(xs: list[float], ys: list[tuple[float, float]]) -> float | None:
    """Mean absolute error of y against x, minus the one of baseline, on the same rows.

    An error is better when it is small, so here a negative result says that y comes closer to x than baseline does. It
    has the unit of the columns. None without rows.

    Examples
    --------
    >>> round(mae_difference([1.0, 2.0], [(1.1, 1.5), (2.1, 2.5)]), 3)
    -0.4
    """
    return _paired_difference(_mae, xs, ys)


def _zscore(vs: list[float]) -> list[float] | None:
    """The column shifted to mean 0 and scaled to standard deviation 1. None if it is empty or holds one value only."""
    n = len(vs)
    if n == 0 or one_value(vs):
        return None
    m = math.fsum(vs) / n
    ss = math.fsum((v - m) ** 2 for v in vs)
    if ss == 0.0:
        return None
    sd = math.sqrt(ss / n)
    return [(v - m) / sd for v in vs]


def paired_raw_swap_p(
    pairs: list[tuple[float, tuple[float, float]]],
    clusters: list[str] | None,
    n_perm: int = N_BOOT,
    estimate: Callable[..., float | None] | None = None,
    standardize: bool = False,
) -> tuple[float, float] | None:
    """Two-sided p for the difference of two scores, like `paired_swap_p`, but on the values and not on their ranks.

    It is for statistics that would change if the values were replaced by ranks. For Pearson's r, `standardize` shifts
    and scales both columns to mean 0 and standard deviation 1 first. That leaves r as it is, and columns on different
    scales can change places. The mean absolute error needs the values as they are, and its columns have one unit
    anyway. Without an `estimate` the result is None.
    """
    if estimate is None:
        return None
    xs = [p[0] for p in pairs]
    try:
        a = [float(p[1][0]) for p in pairs]
        b = [float(p[1][1]) for p in pairs]
    except (TypeError, IndexError, ValueError):
        return None
    if standardize:
        za, zb = _zscore(a), _zscore(b)
        if za is None or zb is None:
            return None
        a, b = za, zb
    return _column_swap_p(xs, a, b, clusters, n_perm, estimate)


def _bedroc_parts(row: dict, xs: list[float], ys: list[float], bs: list[float]) -> dict:
    """What the result shows beside a difference of BEDROCs: both of them, and what a random ranking gets here.

    A BEDROC of 0.10 is hardly better than chance where chance gets 0.06, and much better where chance gets 0.01.
    """
    alpha, n_pos = row["alpha"], sum(1 for v in xs if v >= 0.5)
    expected = bedroc_random_expectation(n_pos, len(xs), alpha)
    return {
        "n_actives": n_pos,
        "bedroc_y": bedroc(xs, ys, alpha),
        "bedroc_baseline": bedroc(xs, bs, alpha),
        "active_fraction": round(n_pos / len(xs), 6),
        "alpha_times_active_fraction": round(alpha * n_pos / len(xs), 6),
        # The share of the weight that the first 8% of a long list hold at this alpha.
        "weight_share_top_8pct": round((1 - math.exp(-alpha * 0.08)) / (1 - math.exp(-alpha)), 6),
        "random_expectation": None if expected is None else round(expected, 6),
        "random_expectation_note": "the BEDROC a random ranking scores at this active fraction and alpha; SHARED BY "
        "BOTH COLUMNS, because it depends only on the rows and alpha, so it cancels in the difference "
        "and the null of the difference is 0. Each of bedroc_y and bedroc_baseline is read "
        "against it, never against 0",
    }


def _spearman_parts(row: dict, xs: list[float], ys: list[float], bs: list[float]) -> dict:
    """What the result shows beside a difference of Spearman's rho: both of them."""
    one = spearman_tie_tol(row["tie_tol"]) if "tie_tol" in row else spearman
    return {"spearman_y": one(xs, ys), "spearman_baseline": one(xs, bs)}


def _mae_parts(row: dict, xs: list[float], ys: list[float], bs: list[float]) -> dict:
    """What the result shows beside a difference of mean absolute errors: both of them."""
    return {"mae_y": _mae(xs, ys), "mae_baseline": _mae(xs, bs)}


def _paired_bootstrap(u: str, both: str, shared: str = "") -> str:
    """The sentence of a result that says how the interval of a difference was made."""
    return (
        f"paired percentile bootstrap over {u}(s): each resample draws whole {u}(s) and recomputes BOTH {both} on the "
        f"drawn rows, so the correlation between the two columns stays in and the cohort variance they share{shared} "
        f"cancels"
    )


#: The fewest units that a class of a two-class statistic (`mean_diff`, `roc_auc`, ...) may have, and the denominator
#: of `recall`, `precision` and `f1`. With fewer, every draw of the bootstrap holds nearly the same units, the interval
#: comes out too narrow, and claims that are true get refuted. The number is our choice, from the table of error rates
#: under `relate` in `docs/REFERENCE.md`.
MIN_UNITS_PER_CLASS = 5


def kendall(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Kendall's tau-b: the share of row pairs that x and y put in the same order, minus the share in opposite order.

    tau-b = (C - D) / sqrt((C + D + Tx) * (C + D + Ty)). C and D count the pairs of rows that x and y put in the same
    and in opposite order, Tx the pairs with equal x only, and Ty the pairs with equal y only. The denominator makes up
    for the ties, so a column with many equal values does not look like disagreement (Kendall, Biometrika 1945, 33,
    239). It is None with fewer than three rows, or when a column holds one value only.

    Examples
    --------
    Five of the six pairs are in the same order and one is not.

    >>> round(kendall([1, 2, 3, 4], [1, 2, 4, 3]), 3)
    0.667
    """
    n = len(xs)
    if n < 3:
        return None
    # Count all pairs, then those with equal x, with equal y, and with both equal.
    n0 = n * (n - 1) // 2
    pairs_tied_x = sum(t * (t - 1) // 2 for t in Counter(xs).values())
    pairs_tied_y = sum(t * (t - 1) // 2 for t in Counter(ys).values())
    pairs_tied_both = sum(t * (t - 1) // 2 for t in Counter(zip(xs, ys, strict=True)).values())
    untied_x, untied_y = n0 - pairs_tied_x, n0 - pairs_tied_y
    if untied_x == 0 or untied_y == 0:
        return None
    # Take the points in the order of x, and in the order of y where x is equal. Then every earlier point with a larger
    # y makes one pair in opposite order. An earlier point with the same y is a tie, so `bisect_right` skips it. The
    # bootstrap calls this thousands of times, and looking at every pair would be far too slow for that.
    seen: list[float] = []
    discordant = 0
    for k, (_, y) in enumerate(sorted(zip(xs, ys, strict=True))):
        discordant += k - bisect.bisect_right(seen, y)
        bisect.insort(seen, y)
    ordered = n0 - pairs_tied_x - pairs_tied_y + pairs_tied_both  # C + D, the pairs without any tie
    return (ordered - 2 * discordant) / math.sqrt(untied_x * untied_y)


# The statistics of a value claim, such as "the mean error is 0.4 kcal/mol". The bootstrap hands every statistic two
# columns, so all of these take two. Mean, median, standard deviation and share look only at y, and a claim about one
# column names it as x and as y.


def _average(vs: list[float]) -> float:
    """The mean of a column with at least one value. If all values are the same it is that value, without rounding."""
    return vs[0] if one_value(vs) else sum(vs) / len(vs)


def _med(v: list[float]) -> float:
    """The median of a column with at least one value: the middle one, which a few very large values do not move."""
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _mean(xs: list[float], ys: list[float]) -> float | None:
    """The mean of y. None without rows."""
    return _average(ys) if ys else None


def _median(xs: list[float], ys: list[float]) -> float | None:
    """The median of y. None without rows."""
    return _med(ys) if ys else None


def _sd(xs: list[float], ys: list[float]) -> float | None:
    """The standard deviation of y, with n - 1 in the denominator. None with fewer than two rows."""
    if len(ys) < 2:
        return None
    if one_value(ys):
        return 0.0
    m = sum(ys) / len(ys)
    return math.sqrt(sum((v - m) ** 2 for v in ys) / (len(ys) - 1))


def _var_share(xs: list[float], ys: list[float]) -> float | None:
    """The variance of y divided by that of x: how much of the spread of a total (x) one part of it (y) carries.

    None with fewer than two rows, or when x does not vary.
    """
    if len(xs) < 2:
        return None
    mx, my = _average(xs), _average(ys)
    vx = sum((v - mx) ** 2 for v in xs)
    return None if vx == 0 else sum((v - my) ** 2 for v in ys) / vx


def _fraction(xs: list[float], ys: list[float]) -> float | None:
    """The share of rows whose y is true, which means 0.5 or more. None without rows."""
    return sum(1.0 for v in ys if v >= 0.5) / len(ys) if ys else None


def _mean_diff(xs: list[float], ys: list[float]) -> float | None:
    """The mean of y where x is 1, minus the mean of y where x is 0: the difference between two groups of rows.

    None when one of the groups is empty, which can also happen in a single draw of the bootstrap. A row with any other
    x would be left out here without a word, so such a claim is refused before it gets this far.
    """
    a = [y for x, y in zip(xs, ys, strict=True) if x == 1.0]
    b = [y for x, y in zip(xs, ys, strict=True) if x == 0.0]
    if not a or not b:
        return None
    return _average(a) - _average(b)


def _confusion_counts(xs: list[float], ys: list[float]) -> dict[str, int | float | None]:
    """How often a yes/no prediction (x) agrees with the truth (y), and the usual rates. A value from 0.5 on is a yes.

    `fp` counts the false alarms and `fn` the hits that were missed. A rate that would divide by zero is None.
    """
    tp = fp = fn = tn = 0
    for predicted, actual in zip(xs, ys, strict=True):
        p, a = predicted >= 0.5, actual >= 0.5
        if p and a:
            tp += 1
        elif p and not a:
            fp += 1
        elif a and not p:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "fpr": fpr,
    }


def _f1(xs: list[float], ys: list[float]) -> float | None:
    """F1 of a yes/no prediction (x) against the truth (y): 2 TP / (2 TP + FP + FN).

    It is 1 when the prediction picks all hits and nothing else, and every miss and every false alarm makes it smaller.
    None when neither column has a yes. Where a score is cut into yes and no is a choice, so the project makes it in
    its table.
    """
    if not ys or len(xs) != len(ys):
        return None
    counts = _confusion_counts(xs, ys)
    tp = int(counts["tp"] or 0)
    fp = int(counts["fp"] or 0)
    fn = int(counts["fn"] or 0)
    denominator = 2 * tp + fp + fn
    return None if denominator == 0 else (2.0 * tp) / denominator


def _precision(xs: list[float], ys: list[float]) -> float | None:
    """The share of the rows picked by the prediction (x) that are really hits (y). None when it picks none."""
    if not ys or len(xs) != len(ys):
        return None
    val = _confusion_counts(xs, ys)["precision"]
    return None if val is None else float(val)


def _recall(xs: list[float], ys: list[float]) -> float | None:
    """The share of the real hits (y) that the prediction (x) picks. None when there are no hits."""
    if not ys or len(xs) != len(ys):
        return None
    val = _confusion_counts(xs, ys)["recall"]
    return None if val is None else float(val)


def _sign_fraction(xs: list[float], ys: list[float]) -> float | None:
    """The share of units with a +1 among the +1 and -1 that `_sign_units` makes."""
    return sum(1.0 for v in ys if v > 0) / len(ys) if ys else None


#: Up to this many units `sign_test_p` adds up whole numbers, which is exact. The numbers get longer with every unit,
#: and for tens of thousands of units that takes minutes, so above the limit it adds up rounded ones. The limit is our
#: choice.
SIGN_TEST_EXACT_MAX_N = 2000


def _sign_test_p_large(k: int, n: int) -> float:
    """The p of `sign_test_p` for many units, from logarithms.

    Only the smaller tail is added up. The other one is at least one half, so twice the smaller one is the p.
    """
    log_half_n = -n * math.log(2.0)
    if k <= n - k:
        terms = range(0, k + 1)
    else:
        terms = range(k, n + 1)
    total = 0.0
    for i in terms:
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n)
    return min(1.0, 2.0 * total)


def sign_test_p(k: int, n: int) -> float | None:
    """The p of a sign test: how unusual k of n is when both signs are equally likely.

    It is the exact two-sided binomial p against one half, which is twice the smaller tail and at most 1. None when n
    is 0 or k does not lie between 0 and n.

    Examples
    --------
    >>> sign_test_p(9, 10) == 22 / 1024
    True
    >>> sign_test_p(5, 10)
    1.0
    """
    if n < 1 or not 0 <= k <= n:
        return None
    if n > SIGN_TEST_EXACT_MAX_N:
        return _sign_test_p_large(k, n)
    # Both tails are kept as whole numbers, 2**n times too large, and divided only at the end.
    lower = sum(math.comb(n, i) for i in range(k + 1))
    upper = sum(math.comb(n, i) for i in range(k, n + 1))
    return min(1.0, 2 * min(lower, upper) / 2**n)


#: Words that are read as yes, as no, and as a missing value in a yes/no column, compared in lower case. Programs such
#: as pandas and R write them.
_TRUE_WORDS = {"true", "t", "yes", "y"}
_FALSE_WORDS = {"false", "f", "no", "n"}
_MISSING_WORDS = {"", "na", "nan", "none", "null"}


def _cell_value(raw: Any) -> float | str | None:
    """One cell as a number, 1 for a yes and 0 for a no. Any other text comes back as it is.

    None if the value is missing or infinite.
    """
    text = str(raw).strip() if raw is not None else ""
    low = text.lower()
    if low in _MISSING_WORDS:
        return None
    if low in _TRUE_WORDS:
        return 1.0
    if low in _FALSE_WORDS:
        return 0.0
    try:
        v = float(text)
    except ValueError:
        return text
    return v if math.isfinite(v) else None


#: What a sign test can count: the rows that are true, or the rows above zero.
SIGN_EVENTS = ("true", "positive")


def _sign_units(
    rows: list[dict], y: str, unit: str | None, event: str | None
) -> tuple[list[tuple[float, float]], list[str] | None, dict]:
    """The +1 or -1 of every unit for a sign test, the label of each unit, and a record of what was left out.

    If the column cannot be used, the record says why under `refused` and there are no units.
    """
    # Read every cell as a number. Missing values are counted and left out. Any other text stops the claim.
    info: dict = {"refused": None}
    parsed: list[tuple[float, str]] = []
    dropped = 0
    for i, r in enumerate(rows):
        v = _cell_value(r.get(y))
        if v is None:
            dropped += 1
            continue
        if isinstance(v, str):
            info["refused"] = (
                f"column {y!r} is neither boolean nor numeric: row {i + 1} holds {v!r}, which a sign test cannot read "
                f"as an event. Accepted: true/false, yes/no, 0/1, or a signed number"
            )
            return [], None, info
        parsed.append((v, unit_label(r, unit) if unit else str(i)))
    # If the claim does not say what it counts, a column of only 0 and 1 is read as yes and no, and any other column by
    # its sign. A column of differences can hold nothing but zeros by chance, and they would then count as "no" and not
    # as ties. A claim about such a column should declare `event = "positive"`.
    if event is None:
        event = "true" if all(v in (0.0, 1.0) for v, _ in parsed) else "positive"
        info["event_source"] = "detected"
    else:
        info["event_source"] = "declared"
    info["event"] = event
    # +1 for the event, -1 against it. An exact zero in a signed column is a tie: it is counted and left out.
    signs: list[tuple[int, str]] = []
    n_ties = 0
    for v, c in parsed:
        s = (1 if v >= 0.5 else -1) if event == "true" else (1 if v > 0 else -1 if v < 0 else 0)
        if s == 0:
            n_ties += 1
            continue
        signs.append((s, c))
    info["refused"] = no_label_refusal(sum(not c for _, c in signs), len(signs), unit)
    if info["refused"]:
        return [], None, info
    # A unit counts once, with the sign of most of its rows. A unit that is split evenly is a tie as well.
    by: dict[str, list[int]] = {}
    for s, c in signs:
        by.setdefault(c, []).append(s)
    units: list[tuple[float, float]] = []
    labels: list[str] = []
    n_unit_ties = 0
    for c, ss in by.items():
        total = sum(ss)
        if total == 0:
            n_unit_ties += 1
            continue
        units.append((float(1 if total > 0 else -1),) * 2)
        labels.append(c)
    most = max((len(ss) for ss in by.values()), default=0)
    info |= {
        "n_rows": len(parsed),
        "dropped": dropped,
        "n_ties_dropped": n_ties,
        "n_unit_ties_dropped": n_unit_ties,
        "n_success": sum(1 for u in units if u[1] > 0),
        "n_units": len(units),
        "unit_value": (
            "the row's own sign, one row per unit"
            if most <= 1
            else f"the majority sign over a unit's rows (up to {most} rows per unit); equal counts make the unit a "
            f"tie and it is dropped"
        ),
    }
    return units, (labels if unit else None), info


#: What programs write for a missing label. Here upper and lower case count: `Na` is sodium.
_NO_LABEL = frozenset({"NA", "N/A", "<NA>", "NaN", "nan", "None", "NULL", "null"})


def unit_label(row: dict, unit: str) -> str:
    """The unit that a row belongs to, without the spaces around the name, or "" when the cell is empty or missing."""
    raw = row.get(unit)
    label = "" if raw is None else str(raw).strip()
    return "" if label in _NO_LABEL else label


def no_label_refusal(blank: int, n: int, unit: str | None) -> str | None:
    """Why a claim cannot be judged when some of its rows have no unit label. None when every row has one.

    `blank` of the `n` rows that the claim would use have no label in the column `unit`. Nothing says which unit they
    belong to, and leaving them out can hide a failure: 40 passes with a label and 10 failures without one would come
    out as "all of them pass".
    """
    if not blank:
        return None
    if blank < n:
        return (
            f"{blank} of {n} usable row(s) have no {unit!r} label, so nothing says which unit they belong to, and "
            f"dropping them could hide what they show. Label them (a case that belongs to no group is a group of its "
            f"own), or leave them out of the file on purpose"
        )
    return (
        f"resampling unit {unit!r} is a column of the data but is EMPTY "
        f"in all {n} usable row(s), so there is nothing to "
        f"cluster on. The unit was declared and the file does not carry "
        f"it -- which is a different problem from having too few groups, "
        f"and is not fixed by collecting more rows"
    )


def _mistake(verdict: Callable[..., dict], key: str, why: str) -> dict:
    """The refusal of a claim that has a mistake in `key`.

    Nobody compared it with the data, so its `unverifiable` is no answer of theirs. The mark `spec_error` says so, and
    with it `relate` ends with exit status 1.
    """
    return verdict(UNVERIFIABLE, why, spec_error=True, spec_error_key=key)


def _sign_test(
    rel: dict, row: dict, rows: list[dict], x: str, y: str, unit: str | None, verdict: Callable[..., dict]
) -> dict:
    """Judge a `sign_test` claim, such as "the correction lowers the error for most targets".

    Every unit counts once, as better or as worse. The estimate is the share of better ones with its bootstrap
    interval, and the p asks how unusual that share is when both are equally likely.
    """
    event = rel.get("event")
    if event is not None and event not in SIGN_EVENTS:
        return _mistake(verdict, "event", f"event = {event!r} is not one of {', '.join(SIGN_EVENTS)}")
    # One sign for each unit has to be made here, because the bootstrap passes on values without their labels.
    pairs, clusters, sign = _sign_units(rows, y, unit, event)
    row |= {k: v for k, v in sign.items() if k != "refused"}
    if sign["refused"]:
        return verdict(UNVERIFIABLE, sign["refused"])
    if sign["n_units"] == 0:
        return verdict(
            UNVERIFIABLE,
            f"no {unit or 'row'} is left to count: of {sign['n_rows']} usable row(s), {sign['n_ties_dropped']} "
            f"are ties (exact zeros) and {sign['n_unit_ties_dropped']} {unit or 'row'}(s) split evenly, so "
            f"n_units is 0 and the sign test has nothing to test",
        )
    row["p_value"] = sign_test_p(sign["n_success"], sign["n_units"])
    row["null_value"] = 0.5
    row["p_method"] = f"exact two-sided binomial against 0.5 over {sign['n_units']} {unit or 'row'}(s)"
    count = (
        f" ({sign['n_success']} of {sign['n_units']} {unit or 'row'}(s) count as yes, exact two-sided binomial "
        f"p = {row['p_value']:.3g} against 0.5)"
    )
    share = _sign_fraction([p[0] for p in pairs], [p[1] for p in pairs])
    assert share is not None  # there is at least one unit
    return _judge(rel, row, share, _sign_fraction, pairs, clusters, [], unit, verdict, count=count)


# Pooled standard deviation. How much do repeated runs scatter? Three runs of one ligand hardly say: the 95% interval
# of their standard deviation reaches from half of the measured value to six times it. If all ligands scatter alike,
# their runs can be taken together, with n_g runs and the standard deviation s_g in group g:
#
#     pooled sd = sqrt( sum (n_g - 1) s_g^2 / sum (n_g - 1) )
#
# With three runs each of eight ligands the interval is 0.75 to 1.5 times the measured value. Whether the groups do
# scatter alike is tested too (`pooling_trigger`). That is shown beside the result and changes no verdict, unless a
# claim asks for this very test with the method `pool_check`. See `docs/pooled_sd.md`.

#: From this many groups on, the interval comes from drawing the groups again (bootstrap); with fewer, it is the
#: chi-square interval. A claim can choose with `interval`. Drawing from a few groups gives an interval that is too
#: narrow. For the mean of a skewed distribution, Hesterberg (2015, arXiv 1411.5279) finds that the textbook t interval
#: is better up to 34 values. That the same number serves for a pooled standard deviation is our choice.
POOL_BOOTSTRAP_MIN_GROUPS = 35
#: The F-max test can confirm equal scatter only if every group has this many degrees of freedom, which takes three
#: runs. With two runs in each of 8 groups it would let one group scatter 215 times as much as another. The number is
#: our choice.
POOL_FMAX_MIN_DF = 2
#: How often the F-max test may fail groups that do scatter alike: 5%, as in Hartley's table (Biometrika 1950, 37,
#: 308).
POOL_FMAX_ALPHA = 0.05
#: The Brown-Forsythe test passes with a p above this. It is 0.10 and not the usual 0.05 because with three runs per
#: group the test hardly ever notices anything, and passing it must not come too cheap. The number is our choice.
POOL_BF_P_MIN = 0.10


# Distribution functions. claimcheck needs nothing but Python itself, so the few that it uses are written out here. The
# tests compare them with tables and with scipy.


def _gammainc_p(a: float, x: float) -> float:
    """The regularised lower incomplete gamma function P(a, x), which gives the chi-square distribution.

    The method is from Numerical Recipes, section 6.2.
    """
    if x <= 0.0:
        return 0.0
    lg = math.lgamma(a)
    # For small x add up a series until the next term changes nothing.
    if x < a + 1.0:
        term = total = 1.0 / a
        ap = a
        for _ in range(5000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return min(1.0, total * math.exp(-x + a * math.log(x) - lg))
    # For large x a continued fraction gets there faster. `tiny` stands in for a zero that would end up in a
    # denominator.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 5000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return max(0.0, 1.0 - math.exp(-x + a * math.log(x) - lg) * h)


def chi2_cdf(x: float, df: float) -> float:
    """The probability that a chi-square variable with `df` degrees of freedom is at most x."""
    return _gammainc_p(df / 2.0, x / 2.0)


def chi2_ppf(p: float, df: float) -> float:
    """The value that a chi-square variable with `df` degrees of freedom stays below with probability p.

    Examples
    --------
    >>> round(chi2_ppf(0.975, 16), 3)
    28.845
    """
    if not (0.0 < p < 1.0) or df <= 0:
        raise ValueError(f"chi2_ppf needs 0 < p < 1 and df > 0, got p = {p}, df = {df}")
    # Find an upper end that is large enough, then halve the range until it cannot get smaller.
    lo, hi = 0.0, max(2.0 * df, 1.0)
    while chi2_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return 0.5 * (lo + hi)


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction inside the incomplete beta function, from Numerical Recipes, section 6.4."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, 5000):
        # Each turn takes two steps of the fraction, an even and an odd one.
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """The regularised incomplete beta function I_x(a, b), which gives the F and the binomial distribution."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # Below about -745 the exponential function returns 0.
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = 0.0 if log_bt < -745.0 else math.exp(log_bt)
    # The continued fraction is quick for small x only. For the rest, I_x(a, b) = 1 - I_(1-x)(b, a).
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """The value that a beta variable with the parameters a and b stays below with probability q.

    Examples
    --------
    >>> round(beta_ppf(0.025, 8, 1), 6)
    0.630583
    """
    if not 0.0 < q < 1.0:
        return 0.0 if q <= 0.0 else 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15:
            break
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float] | None:
    """The exact interval of a share: which true shares go together with k hits in n independent tries.

    Whatever the true share is, the interval holds it at least as often as `level` says (Clopper and Pearson,
    Biometrika 1934, 26, 404). The bootstrap cannot promise that: after 8 hits in 8 tries every draw is 8 of 8 again,
    and its interval would be 100% to 100%. None without tries, or if k does not lie between 0 and n.

    Examples
    --------
    >>> low, high = clopper_pearson(8, 8)
    >>> round(low, 3), high
    (0.631, 1.0)
    """
    if n < 1 or not 0 <= k <= n:
        return None
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else beta_ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta_ppf(1.0 - a, k + 1, n - k)
    return lo, hi


def binomial_p(k: int, n: int, p0: float = 0.5) -> float | None:
    """The exact two-sided p for k hits in n independent tries, if each try succeeds with probability p0.

    It is twice the smaller tail and at most 1, so it is below 0.05 when p0 lies outside the 95% interval of
    `clopper_pearson`. None without tries, or if k or p0 is out of range.

    Examples
    --------
    >>> round(binomial_p(8, 8, p0=0.7), 3)
    0.115
    """
    if n < 1 or not 0 <= k <= n or not (0.0 <= p0 <= 1.0) or not math.isfinite(p0):
        return None
    if p0 == 0.5:
        return sign_test_p(k, n)
    if p0 == 0.0:
        return 1.0 if k == 0 else 0.0
    if p0 == 1.0:
        return 1.0 if k == n else 0.0
    # Both tails of the binomial distribution are values of the incomplete beta function.
    lo_tail = 1.0 if k == n else _betainc(n - k, k + 1, 1.0 - p0)
    hi_tail = 1.0 if k == 0 else _betainc(k, n - k + 1, p0)
    return min(1.0, 2.0 * min(lo_tail, hi_tail))


def _count_units(rows: list[dict], y: str, unit: str | None) -> dict:
    """How many units there are and how many of them pass, for a `binomial_count` claim.

    If the column cannot be counted, the reason stands under `refused` and there are no counts.
    """
    # Read every cell as yes or no. Missing values are counted and left out. Any other number would need a cut-off, and
    # nobody has declared one.
    info: dict = {"refused": None}
    vals: list[tuple[int, str]] = []
    dropped = 0
    for i, r in enumerate(rows):
        v = _cell_value(r.get(y))
        if v is None:
            dropped += 1
            continue
        if isinstance(v, str):
            info["refused"] = (
                f"column {y!r} is not an indicator: row {i + 1} holds {v!r}. A binomial count reads 0/1, true/false "
                f"or yes/no"
            )
            return info
        if v not in (0.0, 1.0):
            info["refused"] = (
                f"column {y!r} is not an indicator: row {i + 1} holds {str(r[y]).strip()!r}, which is neither 0 nor "
                f"1. A binomial count does not threshold a number; write the 0/1 column in the rule that makes the "
                f"table"
            )
            return info
        vals.append((int(v), unit_label(r, unit) if unit else str(i)))
    info["refused"] = no_label_refusal(sum(not c for _, c in vals), len(vals), unit)
    if info["refused"]:
        return info
    # The count needs independent tries, and several rows of one unit are not. How to make one answer out of them is a
    # question about the science, so the table has to answer it.
    if unit:
        per = Counter(c for _, c in vals)
        many = sorted(c for c, m in per.items() if m > 1)
        if many:
            info["refused"] = (
                f"{len(many)} {unit}(s) carry more than one row "
                f"({', '.join(many[:5])}{', ...' if len(many) > 5 else ''}; up to {max(per.values())} rows each). A "
                f"binomial count takes one independent trial per {unit}; rows within a {unit} are not independent "
                f"trials, and how to collapse them to one is a choice for the rule that writes the table"
            )
            return info
    info |= {"n_rows": len(vals), "dropped": dropped, "n_success": sum(v for v, _ in vals), "n_units": len(vals)}
    return info


def _binomial_count(
    rel: dict, row: dict, rows: list[dict], x: str, y: str, unit: str | None, verdict: Callable[..., dict]
) -> dict:
    """Judge a `binomial_count` claim, such as "at least half of the compounds pass the filter".

    The estimate is the share of units that pass, with the exact interval of `clopper_pearson` and the exact p of
    `binomial_p`. Nothing is drawn at random.
    """
    if row["x"] != row["y"]:
        return _mistake(
            verdict,
            "x_or_y",
            f"binomial_count is a one-column method: write x = y (x = {rel['x']!r}, y = {rel['y']!r})",
        )
    info = _count_units(rows, y, unit)
    row |= {k: v for k, v in info.items() if k != "refused"}
    if info["refused"]:
        return verdict(UNVERIFIABLE, info["refused"])
    n_pass, n = info["n_success"], info["n_units"]
    if n == 0:
        return verdict(
            UNVERIFIABLE,
            f"no {unit or 'row'} has a usable value ({info['dropped']} dropped as missing or not finite), "
            f"so there is no count to bound",
        )
    interval = clopper_pearson(n_pass, n)
    assert interval is not None  # there is at least one unit
    lo, hi = interval
    share = n_pass / n
    # The p compares the count with `p_null` if the claim names one, else with the claimed share, and with one half if
    # the claim is a range or says 0 or 1.
    claimed = rel.get("claimed")
    p_null = 0.5
    if rel.get("p_null") is not None:
        p_null = float(rel["p_null"])
    elif claimed is not None and 0.0 < claimed < 1.0:
        p_null = float(claimed)
    p_value = binomial_p(n_pass, n, p_null)
    row |= {
        "estimate": round(share, 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "ci_level": 0.95,
        "n_units": n,
        "ci_width": round(hi - lo, 6),
        "interval": "clopper_pearson",
        "interval_source": "exact binomial (Clopper and Pearson 1934); assumes the units are independent trials",
        "p_value": p_value,
        "p_null": p_null,
        "null_value": p_null,
        "p_method": f"exact two-sided binomial against {p_null:.4g} over {n} {unit or 'row'}(s)",
    }
    where = (
        f"the exact 95% Clopper-Pearson CI [{lo:.4g}, {hi:.4g}] for the share = {share:.4g} ({n_pass} of {n} "
        f"{unit or 'row'}(s) pass, {row['dropped']} dropped as missing; exact two-sided binomial p = {p_value:.3g} "
        f"against {p_null:.4g}), {n} independent {unit or 'row'}(s), nothing resampled"
    )
    return _value_verdict(rel, row, share, lo, hi, n, unit, verdict, where=where)


# Recovery in the top N. A screen puts 3 of its 7 actives among the first 50 of 357 compounds. Is that more than luck?
# The actives compete for the 50 places, so they are not independent tries, and the binomial distribution does not fit.
# With a random ranking the count follows the hypergeometric distribution: 50 compounds are taken out of the library,
# and none is put back. See `docs/topn_recovery.md`.


def hypergeom_tails(k: int, n_marked: int, n_drawn: int, n_total: int) -> tuple[float, float] | None:
    """The chance that a random draw holds at most k marked items, and the chance that it holds at least k.

    Of `n_total` items (the library) `n_marked` are marked (the actives), and `n_drawn` are drawn (the shortlist). Both
    numbers are exact, and the second one is the one-sided p of Fisher's exact test. None if no such draw can hold k
    marked items.

    Examples
    --------
    The chance to find 3 or more of 7 actives among the first 50 of 357 compounds without any skill:

    >>> round(hypergeom_tails(3, 7, 50, 357)[1], 4)
    0.0602
    """
    if not (0 <= n_marked <= n_total and 0 <= n_drawn <= n_total and n_total >= 1):
        return None
    k_min, k_max = max(0, n_drawn - (n_total - n_marked)), min(n_marked, n_drawn)
    if not k_min <= k <= k_max:
        return None
    ways = {i: math.comb(n_marked, i) * math.comb(n_total - n_marked, n_drawn - i) for i in range(k_min, k_max + 1)}
    total = math.comb(n_total, n_drawn)
    return (sum(v for i, v in ways.items() if i <= k) / total, sum(v for i, v in ways.items() if i >= k) / total)


def _indicator(raw: Any) -> int | str | None:
    """One cell of a yes/no column: 1, 0, or None if the value is missing. Any other content comes back as its text."""
    v = _cell_value(raw)
    if v is None or isinstance(v, str):
        return v
    return int(v) if v in (0.0, 1.0) else str(raw).strip()


def _topn_recovery_share(xs: list[float], ys: list[float]) -> float | None:
    """The share of the actives (x) that are on the shortlist (y). None without actives."""
    hit = [y for x, y in zip(xs, ys, strict=True) if x >= 0.5]
    return sum(1.0 for v in hit if v >= 0.5) / len(hit) if hit else None


def _topn_units(rows: list[dict], x: str, y: str, unit: str | None) -> dict:
    """The size of the library, of the actives, of the shortlist, and how many actives are on the shortlist.

    All four are counted from the table of the whole library, so a claim cannot state them wrongly. If the table cannot
    be used, the reason stands under `refused` and there are no counts.
    """
    # Read both columns of every row. A row without one of the values is counted and left out. A number other than 0
    # and 1 stops the claim, because nobody has declared a cut-off.
    info: dict = {"refused": None}
    vals: list[tuple[int, int, str]] = []
    dropped = 0
    for i, r in enumerate(rows):
        a, b = _indicator(r.get(x)), _indicator(r.get(y))
        for col, v in ((x, a), (y, b)):
            if isinstance(v, str):
                info["refused"] = (
                    f"column {col!r} is not an indicator: row {i + 1} holds {v!r}. topn_recovery reads 0/1, "
                    f"true/false or yes/no in both columns; the shortlist is cut by the rule that writes the table, "
                    f"never thresholded here"
                )
                return info
        if a is None or b is None:
            dropped += 1
            continue
        assert isinstance(a, int) and isinstance(b, int)
        vals.append((a, b, unit_label(r, unit) if unit else str(i)))
    info["refused"] = no_label_refusal(sum(not c for _, _, c in vals), len(vals), unit)
    if info["refused"]:
        return info
    # Several poses of one compound are not several compounds. Which of them puts it on the shortlist is for the table
    # to say.
    if unit:
        per = Counter(c for _, _, c in vals)
        many = sorted(c for c, m in per.items() if m > 1)
        if many:
            info["refused"] = (
                f"{len(many)} {unit}(s) carry more than one row "
                f"({', '.join(many[:5])}{', ...' if len(many) > 5 else ''}; up to {max(per.values())} rows each). "
                f"topn_recovery counts compounds: one row per {unit}, the whole library, and how several rows of one "
                f"{unit} become one is a choice for the rule that writes the table"
            )
            return info
    info |= {
        "n_rows": len(vals),
        "dropped": dropped,
        "n_library": len(vals),
        "n_actives": sum(a for a, _, _ in vals),
        "n_shortlist": sum(b for _, b, _ in vals),
        "n_success": sum(1 for a, b, _ in vals if a and b),
    }
    return info


def _topn_recovery(
    rel: dict, row: dict, rows: list[dict], x: str, y: str, unit: str | None, verdict: Callable[..., dict]
) -> dict:
    """Judge a `topn_recovery` claim, such as "the first 50 compounds hold at least 3 of the 7 actives".

    The estimate is the share of the actives on the shortlist, with the interval of `clopper_pearson` and the p of
    `hypergeom_tails`. Nothing is drawn at random.
    """
    if row["x"] == row["y"]:
        return _mistake(
            verdict,
            "x_or_y",
            f"topn_recovery is a two-column method: x is the label and y the shortlist indicator "
            f"(x = y = {rel['x']!r})",
        )
    info = _topn_units(rows, x, y, unit)
    row |= {k: v for k, v in info.items() if k != "refused"}
    if info["refused"]:
        return verdict(UNVERIFIABLE, info["refused"])
    # Without actives, or when the count is the same whatever the score says, there is nothing to judge.
    n_hit, n_act, n_short, n_lib = info["n_success"], info["n_actives"], info["n_shortlist"], info["n_library"]
    if n_act == 0:
        return verdict(
            UNVERIFIABLE,
            f"no {unit or 'row'} is labelled active among {n_lib} usable ({info['dropped']} dropped as "
            f"missing), so there is nothing to recover",
        )
    if n_short == 0 or n_short == n_lib or n_act == n_lib:
        return verdict(
            UNVERIFIABLE,
            f"the table cannot show recovery: {n_short} of {n_lib} {unit or 'row'}(s) are shortlisted and "
            f"{n_act} are active. A shortlist that holds nothing or everything, or a library with no "
            f"inactive, fixes the count whatever the score does",
        )
    tails = hypergeom_tails(n_hit, n_act, n_short, n_lib)
    assert tails is not None  # all four counts come from one table, so they fit together
    p_lower, p_upper = tails
    interval = clopper_pearson(n_hit, n_act)
    assert interval is not None  # there is at least one active
    lo, hi = interval
    share = n_hit / n_act
    # A random ranking puts the same share of the actives on the shortlist as of all compounds.
    p_null = n_short / n_lib
    row |= {
        "estimate": round(share, 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "ci_level": 0.95,
        "n_units": n_act,
        "ci_width": round(hi - lo, 6),
        "interval": "clopper_pearson",
        "interval_source": "exact binomial (Clopper and Pearson 1934) on k of the actives, treating them as "
        "independent trials. They compete for the shortlist, which makes the count less variable than a binomial, so "
        "the interval is conservative: measured coverage 0.959 to 1.000 of the expected share recovered, over 25 "
        "designs (docs/screening_metrics_study.md)",
        "p_null": round(p_null, 6),
        "null_value": p_null,
        "enrichment_factor": round(share / p_null, 6),
        "max_share": round(min(1.0, n_short / n_act), 6),
        "p_enrichment": p_upper,
        "p_depletion": p_lower,
        "p_value": min(1.0, 2 * min(p_lower, p_upper)),
        "p_method": f"exact hypergeometric: {n_act} actives and {n_short} shortlist places among {n_lib} "
        f"{unit or 'row'}(s); p_enrichment is P(X >= k), Fisher's exact test one-sided; p_value is twice the smaller "
        f"tail, capped at 1",
    }
    where = (
        f"the 95% Clopper-Pearson CI [{lo:.4g}, {hi:.4g}] for the share of actives recovered = {share:.4g} ({n_hit} "
        f"of {n_act} actives are among the {n_short} shortlisted of {n_lib} {unit or 'row'}(s), {row['dropped']} "
        f"dropped as missing; chance share {row['p_null']:.4g}; exact hypergeometric P(at least {n_hit}) = "
        f"{p_upper:.3g}, two-sided p = {row['p_value']:.3g}), {n_act} actives treated as independent trials "
        f"(conservative when they compete for places), nothing resampled"
    )
    return _value_verdict(rel, row, share, lo, hi, n_act, unit, verdict, where=where)


def f_sf(f: float, d1: float, d2: float) -> float:
    """The probability that an F variable with d1 and d2 degrees of freedom is larger than f: the p of an F test.

    Examples
    --------
    >>> round(f_sf(39.0, 2, 2), 3)
    0.025
    """
    if f <= 0.0:
        return 1.0
    return _betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))


def _chi2_pdf(x: float, df: float) -> float:
    """The density of the chi-square distribution with `df` degrees of freedom at x."""
    return math.exp((df / 2.0 - 1.0) * math.log(x) - x / 2.0 - (df / 2.0) * math.log(2.0) - math.lgamma(df / 2.0))


#: The critical values that `fmax_critical` has worked out so far. Each takes a tenth of a second or more, and the same
#: group sizes come back from claim to claim.
_FMAX_CACHE: dict[tuple, float] = {}


def fmax_critical(dfs: Sequence[int], alpha: float = POOL_FMAX_ALPHA) -> float:
    """How many times larger than the smallest one the largest group variance may be if all groups scatter alike.

    This is the critical value of Hartley's F-max test. With few runs per group it is huge, because the variance of two
    or three runs is often tiny by chance.

    Parameters
    ----------
    dfs
        The degrees of freedom of each group, which is one less than its number of runs.
    alpha
        How often groups that do scatter alike may exceed the value.

    Notes
    -----
    Hartley's table (Biometrika 1950, 37, 308) is for groups of one size. For groups of any size the value follows from
    the definition: one group has the smallest variance s, and all others lie between s and r s. So

        P(max / min <= r) = sum_i integral f_i(s) prod_(j != i) [F_j(r s) - F_j(s)] ds

    where f_j and F_j are the density and the distribution function of chi-square(d_j) / d_j.

    Examples
    --------
    >>> round(fmax_critical([2, 2]), 1), round(fmax_critical([2] * 8), 1)
    (39.0, 403.1)
    """
    # Groups of the same size are alike, so it is enough to know how many there are of each.
    sizes = sorted(Counter(int(d) for d in dfs).items())
    k = sum(m for _, m in sizes)
    if k < 2 or sizes[0][0] < 1 or not (0.0 < alpha < 1.0):
        raise ValueError(
            f"fmax_critical needs 2 or more groups on 1 or more degrees of freedom and 0 < alpha < 1, got {sizes} "
            f"(df, groups), alpha = {alpha}"
        )
    key = (tuple(sizes), float(alpha))
    if key in _FMAX_CACHE:
        return _FMAX_CACHE[key]
    # The integral runs over ln(s), because variances spread over many powers of ten. The two ends are so far out that
    # some variance lies beyond them with a probability of about 1e-11.
    ulo = min(math.log(chi2_ppf(1e-11 / k, d) / d) for d, _ in sizes)
    uhi = max(math.log(chi2_ppf(1.0 - 1e-13, d) / d) for d, _ in sizes)
    # The steps have to be small compared with the narrowest density. With d degrees of freedom the standard deviation
    # of ln(s) is about sqrt(2 / d), and a step is at most half of that for the largest group.
    n = max(500, math.ceil((uhi - ulo) / (0.5 * math.sqrt(2.0 / sizes[-1][0]))))
    h = (uhi - ulo) / n
    ss = [math.exp(ulo + (i + 0.5) * h) for i in range(n)]
    # The density at each step, times the number of groups of that size, and times s because the integral is over
    # ln(s).
    dens = [[m * d * _chi2_pdf(d * s, d) * s for d, m in sizes] for s in ss]
    cdf1 = [[chi2_cdf(d * s, d) for d, _ in sizes] for s in ss]

    # The probability above, for r = exp(log_r). One group sits at s, so its factor is taken out of the product again.
    def prob(log_r: float) -> float:
        r, tot = math.exp(log_r), 0.0
        for fs, c1s, s in zip(dens, cdf1, ss, strict=True):
            between = [chi2_cdf(d * r * s, d) - c1 for (d, _), c1 in zip(sizes, c1s, strict=True)]
            if min(between) > 0.0:
                every = math.prod(b**m for b, (_, m) in zip(between, sizes, strict=True))
                tot += every * sum(f / b for f, b in zip(fs, between, strict=True))
        return tot * h

    # Go up until the probability is high enough, then halve the range.
    lo, hi = 0.0, 1.0
    while prob(hi) < 1.0 - alpha:
        lo, hi = hi, hi * 2.0
    while hi - lo > 1e-10:
        mid = 0.5 * (lo + hi)
        if prob(mid) < 1.0 - alpha:
            lo = mid
        else:
            hi = mid
    _FMAX_CACHE[key] = math.exp(0.5 * (lo + hi))
    return _FMAX_CACHE[key]


def brown_forsythe(groups: list[list[float]]) -> dict:
    """The Brown-Forsythe test: do all groups scatter alike?

    Each value is replaced by its distance from the median of its group, and an F test asks whether these distances are
    larger in some groups than in others (Brown and Forsythe, J. Am. Stat. Assoc. 1974, 69, 364). Groups of two values
    are left out, because both always lie equally far from their median, and at least three groups have to remain. With
    three values per group one distance is always 0, and the test hardly ever notices anything.

    Returns
    -------
    dict
        `n_groups`, the groups that were used, with `statistic`, `p_value`, `df1` and `df2`, or with the reason why
        there is no p under `not_computed`.
    """
    gs = [list(g) for g in groups if len(g) >= 3]
    k = len(gs)
    if k < 3:
        return {
            "n_groups": k,
            "not_computed": f"needs at least 3 groups of 3 or more values, has {k} (the deviations of 2 values have "
            f"no within-group spread)",
        }
    # The distances, and how much they differ between the groups (ssb) and within them (ssw).
    zs = [[abs(v - _med(g)) for v in g] for g in gs]
    n = sum(len(z) for z in zs)
    zbars = [math.fsum(z) / len(z) for z in zs]
    zbar = math.fsum(v for z in zs for v in z) / n
    ssb = math.fsum(len(z) * (zb - zbar) ** 2 for z, zb in zip(zs, zbars, strict=True))
    ssw = math.fsum((v - zb) ** 2 for z, zb in zip(zs, zbars, strict=True) for v in z)
    # Distances that should be equal can differ in the last digit. So the spread within the groups counts as none when
    # it is tiny compared with the distances themselves.
    zmax = max(max(z) for z in zs)
    if ssw <= n * (1e-9 * zmax) ** 2:
        return {
            "n_groups": k,
            "not_computed": "the absolute deviations from the group medians have no within-group spread (they are all "
            "equal in each group), so the F statistic is undefined",
        }
    f = (ssb / (k - 1)) / (ssw / (n - k))
    return {"n_groups": k, "statistic": f, "p_value": f_sf(f, k - 1, n - k), "df1": k - 1, "df2": n - k}


def pooled_chi2_interval(sd: float, df: int, level: float = 0.95) -> tuple[float, float]:
    """The interval of a standard deviation that was estimated with `df` degrees of freedom.

    It runs from sd * sqrt(df / chi2_(1-a/2)) to sd * sqrt(df / chi2_(a/2)), with a = 1 - level (NIST/SEMATECH
    e-Handbook, section 1.3.5.8). It is exact if the values are normally distributed and scatter alike in all groups.

    Examples
    --------
    >>> low, high = pooled_chi2_interval(1.0, 16)
    >>> round(low, 3), round(high, 3)
    (0.745, 1.522)
    """
    a = (1.0 - level) / 2.0
    return sd * math.sqrt(df / chi2_ppf(1.0 - a, df)), sd * math.sqrt(df / chi2_ppf(a, df))


def pooling_trigger(group_sds: dict, group_dfs: dict, bf: dict, protocols: list | None = None) -> dict:
    """Whether anything speaks against pooling these groups.

    Three tests look at that, and each one passes, fails or cannot be computed. The reasons behind them are in
    `docs/pooled_sd.md`.

    * `fmax`: the largest group variance is not larger than the smallest one times `fmax_critical`.
    * `bf`: the p of `brown_forsythe` is above `POOL_BF_P_MIN`.
    * `protocol`: all rows have the same value in the column that the claim names with `protocol`, such as the time
      step. The measured numbers cannot show that runs were made in different ways.

    Parameters
    ----------
    group_sds, group_dfs
        The standard deviation and the degrees of freedom of each group, by the name of the group.
    bf
        What `brown_forsythe` returned.
    protocols
        The values of the protocol column, or None if the claim names no such column.

    Returns
    -------
    dict
        `pool_justified` is true if no test failed, even if none could be computed. `pool_failed` and `pool_unchecked`
        name the tests that failed and the ones that could not be computed, and `pool_criteria` holds each test with
        its numbers and its threshold.
    """
    crit: dict = {}
    # The F-max test. When a group has less than `POOL_FMAX_MIN_DF` it is not `informative`: a pass says nothing then,
    # but a failure still counts.
    sds = [group_sds[g] for g in group_sds]
    dfs = [group_dfs[g] for g in group_sds]
    k = len(sds)
    if k < 2:
        crit["fmax"] = {"result": "not_computed", "reason": "fewer than 2 groups"}
    elif max(sds) == 0.0:
        crit["fmax"] = {"result": "not_computed", "reason": "every group sd is 0"}
    else:
        crit_value = fmax_critical(dfs, POOL_FMAX_ALPHA)
        lo = min(sds)
        ratio = None if lo == 0.0 else max(sds) / lo
        var_ratio = None if ratio is None else ratio**2
        ok = var_ratio is not None and var_ratio <= crit_value
        crit["fmax"] = {
            "result": "pass" if ok else "fail",
            "sd_ratio_max_min": ratio,
            "variance_ratio": var_ratio,
            "threshold": crit_value,
            "k": k,
            "df_used": dfs[0] if len(set(dfs)) == 1 else None,
            "alpha": POOL_FMAX_ALPHA,
            "informative": min(dfs) >= POOL_FMAX_MIN_DF,
            **({"reason": "the smallest group sd is 0, so the ratio is infinite"} if ratio is None else {}),
        }
    crit["fmax"]["source"] = (
        "Hartley 1950 (statistic and 5% level); the bound is computed from its definition, with the degrees of "
        f"freedom of each group; the {POOL_FMAX_MIN_DF}-df floor for confirming is our choice, no source"
    )
    # The Brown-Forsythe test. It leaves out groups of two, and a pass that did not look at every group confirms
    # nothing.
    if "p_value" in bf:
        crit["bf"] = {
            "result": "pass" if bf["p_value"] > POOL_BF_P_MIN else "fail",
            "p_value": bf["p_value"],
            "threshold": POOL_BF_P_MIN,
            "informative": bf["n_groups"] == k,
        }
    else:
        crit["bf"] = {"result": "not_computed", "reason": bf.get("not_computed", "not computed"), "informative": False}
    crit["bf"]["source"] = "Brown and Forsythe 1974 (the test); the threshold 0.10 is our choice, no source"
    # The protocol.
    if protocols is None:
        crit["protocol"] = {"result": "not_computed", "reason": "the claim declares no `protocol` column"}
    else:
        distinct = sorted(set(protocols))
        crit["protocol"] = {
            "result": "pass" if len(distinct) <= 1 else "fail",
            "distinct_values": distinct[:10],
            "n_distinct": len(distinct),
        }
    crit["protocol"]["source"] = "our choice, no source (docs/pooled_sd.md gives the reasons)"
    failed = [n for n, c in crit.items() if c["result"] == "fail"]
    return {
        "pool_justified": not failed,
        "pool_failed": failed,
        "pool_unchecked": [n for n, c in crit.items() if c["result"] == "not_computed"],
        "pool_criteria": crit,
    }


def pool_check_outcome(crit: dict) -> tuple[str, float | None, str]:
    """The answer to a `pool_check` claim, which says that these groups may be pooled: verdict, estimate, and why.

    One failed test refutes it. It holds if `fmax` or `bf` passed and looked at every group with enough runs to notice
    something. Otherwise the answer is open: two runs per group can refute the claim but never confirm it. `crit` is
    the `pool_criteria` of `pooling_trigger`. The estimate is 0 if a test failed, 1 if none did, and None if none could
    be computed.
    """
    # Name every test that failed, with its number and its threshold.
    failed = [n for n, c in crit.items() if c["result"] == "fail"]
    if failed:
        parts = []
        for n in failed:
            c = crit[n]
            if n == "fmax":
                parts.append(
                    "fmax: variance ratio "
                    + (
                        f"{c['variance_ratio']:.4g}"
                        if c.get("variance_ratio") is not None
                        else "infinite (smallest group sd is 0)"
                    )
                    + f" exceeds the F-max bound {c['threshold']:.4g} (5%, k = {c['k']}, df "
                    f"{c['df_used'] or 'of each group'})"
                )
            elif n == "bf":
                parts.append(
                    f"bf: Brown-Forsythe p = {c['p_value']:.3g} is not above {c['threshold']} (groups of 3 or more "
                    f"runs)"
                )
            else:
                parts.append(f"protocol: {c['n_distinct']} distinct values {c['distinct_values']} in the groups used")
        return REFUTED, 0.0, "pooling is NOT justified, " + "; ".join(parts)
    # The protocol alone cannot confirm the claim, because it says how the runs were made and not how much they
    # scatter.
    computed = [n for n, c in crit.items() if c["result"] != "not_computed"]
    can_confirm = [n for n in ("fmax", "bf") if crit[n]["result"] == "pass" and crit[n].get("informative")]
    unchecked = [n for n, c in crit.items() if c["result"] == "not_computed"]
    tail = f" (not computed: {', '.join(unchecked)})" if unchecked else ""
    if can_confirm:
        return (
            AGREES,
            1.0,
            f"no computed criterion failed ({', '.join(computed)}); confirmed by {', '.join(can_confirm)}{tail}",
        )
    if computed:
        return (
            UNVERIFIABLE,
            1.0,
            (
                "no computed criterion failed, but none that can confirm equal variances was computed "
                f"({', '.join(computed)} passed; Brown-Forsythe needs 3 or more runs in every group and at least 3 "
                f"groups, F-max {POOL_FMAX_MIN_DF} or more degrees of freedom in every group), so pooling can be "
                f"refuted here but not confirmed{tail}"
            ),
        )
    return UNVERIFIABLE, None, f"no criterion could be computed{tail}"


def _failed_runs_refusal(y: str, bad: dict[str, int], n_nonfinite: int, n_not_number: int) -> str:
    """Why a pooled claim is refused when some runs have no number. `bad` says how many there are in each group."""
    shown = ", ".join(f"{g} ({n})" for g, n in sorted(bad.items())[:10])
    if len(bad) > 10:
        shown += f", and {len(bad) - 10} more groups"
    kinds = []
    if n_nonfinite:
        kinds.append(f"{n_nonfinite} non-finite (NaN or inf)")
    if n_not_number:
        kinds.append(f"{n_not_number} blank or not a number")
    return (
        f"column {y!r} holds {', '.join(kinds)} value(s), in groups {shown}. A non-finite value is a failed cell with "
        f"a reason, never a number, and dropping it would shrink the group it came from, so no pooled value is "
        f"computed. Record the failed cells with their reasons in the rule that writes the table and leave them out "
        f"of it"
    )


def _pooled_groups(
    rows: list[dict], y: str, group: str, protocol: str | None
) -> tuple[list[tuple[float, float]], dict]:
    """The runs of each group boiled down to two numbers, its degrees of freedom and its sum of squares, with a record.

    The record holds what the result shows about the groups and what `pooling_trigger` needs. If the column cannot be
    used, the reason stands there under `refused` and there are no pairs.
    """
    # Collect the values of each group, and count the cells that do not hold a number.
    by: dict[str, list[float]] = {}
    protos: dict[str, set] = {}
    bad: Counter[str] = Counter()
    n_nonfinite = n_not_number = 0
    for r in rows:
        label = unit_label(r, group)
        try:
            v = float(r[y])
        except (ValueError, KeyError, TypeError):
            n_not_number += 1
            bad[label or "(no group)"] += 1
            continue
        if not math.isfinite(v):
            n_nonfinite += 1
            bad[label or "(no group)"] += 1
            continue
        by.setdefault(label, []).append(v)
        if protocol:
            protos.setdefault(label, set()).add(str(r.get(protocol, "")))
    n_blank = len(by.pop("", []))
    info: dict = {
        "refused": None,
        "n_nonfinite": n_nonfinite,
        "n_not_a_number": n_not_number,
        "n_rows": sum(len(v) for v in by.values()),
    }
    # A cell without a number is a run that failed. Leaving it out would make its group smaller without a word, so the
    # claim stops here.
    if bad:
        info["refused"] = _failed_runs_refusal(y, bad, n_nonfinite, n_not_number)
        return [], info
    info["refused"] = no_label_refusal(n_blank, len(rows), group)
    if info["refused"]:
        return [], info
    # A single value has no scatter, so its group is counted and left out. Every other group becomes one pair, and the
    # bootstrap draws these pairs and never the runs. A group that is drawn twice then counts twice with its own
    # scatter, and not as one group with twice as many runs.
    used = {g: v for g, v in by.items() if len(v) >= 2}
    singles = [g for g, v in by.items() if len(v) < 2]
    pairs: list[tuple[float, float]] = []
    sds: dict[str, float] = {}
    dfs: dict[str, int] = {}
    for g, vals in used.items():
        m = math.fsum(vals) / len(vals)
        ss = 0.0 if one_value(vals) else math.fsum((x - m) ** 2 for x in vals)
        pairs.append((float(len(vals) - 1), ss))
        dfs[g] = len(vals) - 1
        sds[g] = math.sqrt(ss / (len(vals) - 1))
    info |= {
        "group": group,
        "n_groups_used": len(used),
        "n_groups_dropped": len(singles),
        "groups_dropped": sorted(singles),
        "df": sum(dfs.values()),
        "n_rows_used": sum(len(v) for v in used.values()),
        "group_n": {g: len(v) for g, v in used.items()},
        "group_sd": {g: stored(s, "pooled_sd") for g, s in sds.items()},
        # The means are shown too, because scatter that grows with the mean speaks against pooling.
        "group_mean": {g: stored(math.fsum(v) / len(v), "mean") for g, v in used.items()},
        "mean_replicates": (sum(len(v) for v in used.values()) / len(used)) if used else None,
        "harmonic_replicates": (len(used) / sum(1.0 / len(v) for v in used.values())) if used else None,
        # Names with an underscore are for the next steps and do not go into the result.
        "_values": list(used.values()),
        "_sds": sds,
        "_dfs": dfs,
        "_protocols": ([p for g in used for p in protos.get(g, set())] if protocol else None),
    }
    return pairs, info


def _pooled_sd(xs: list[float], ys: list[float]) -> float | None:
    """The pooled standard deviation, from the degrees of freedom (xs) and the sum of squares (ys) of each group."""
    df = sum(xs)
    return math.sqrt(sum(ys) / df) if df > 0 else None


#: What a claim can write for `replicate_mean`, see `effective_replicates`.
REPLICATE_MEANS = ("harmonic", "arithmetic")
#: What a claim can write for `interval`, see `POOL_BOOTSTRAP_MIN_GROUPS`.
INTERVALS = ("chi2", "bootstrap")


def effective_replicates(dfs: list[float], how: str = "harmonic") -> float:
    """The number of runs per group that turns a pooled standard deviation into the standard error of a group mean.

    If all groups have the same number of runs, it is that number. If not, the mean of a group of n runs has the
    variance sigma^2 / n, and the average of these over the groups is sigma^2 divided by the harmonic mean of the n
    (compare Laurencelle, Quant. Methods Psychol. 2017, 13, 95). The arithmetic mean is larger and makes the standard
    error smaller. `dfs` holds one less than the number of runs of each group.

    Examples
    --------
    One group of two runs and one of four:

    >>> round(effective_replicates([1, 3]), 3), effective_replicates([1, 3], "arithmetic")
    (2.667, 3.0)
    """
    ns = [d + 1.0 for d in dfs]
    return len(ns) / sum(1.0 / n for n in ns) if how == "harmonic" else sum(ns) / len(ns)


def _pooled_se_with(how: str) -> Callable[[list[float], list[float]], float | None]:
    """A function for the pooled standard error: `_pooled_sd` over the square root of `effective_replicates`."""

    def estimate(xs: list[float], ys: list[float]) -> float | None:
        df = sum(xs)
        if df <= 0 or not xs:
            return None
        return math.sqrt(sum(ys) / df) / math.sqrt(effective_replicates(xs, how))

    return estimate


_pooled_se = _pooled_se_with("harmonic")
_pooled_se_arithmetic = _pooled_se_with("arithmetic")


def _pool_check_placeholder(xs: list[float], ys: list[float]) -> float | None:
    """What `METHODS` holds for `pool_check`. Nothing is computed with it: `_pooled` answers from three tests."""
    return None


def _pooled_diagnostics(info: dict, method: str, est: float, how: str = "harmonic") -> dict:
    """What the result shows beside a pooled estimate: the chi-square intervals, and whether pooling is in order."""
    df = info["df"]
    sds, dfs = info["_sds"], info["_dfs"]
    # A standard error is the standard deviation divided by a fixed number, so the same factors give its interval.
    lo, hi = pooled_chi2_interval(est, df)
    out: dict = {
        "ci_chi2_lo": stored(lo, method),
        "ci_chi2_hi": stored(hi, method),
        "ci_chi2_note": "exact chi-square 95% interval on `df` degrees of freedom; assumes normal replicates with one "
        "common variance",
    }
    c = 1.0
    if method == "pooled_se":
        c = math.sqrt(effective_replicates(list(dfs.values()), how))
        out |= {
            "pooled_sd": stored(est * c, method),
            "replicate_mean": how,
            "effective_replicates": round(c * c, 6),
            "pooled_note": f"pooled se = pooled sd / sqrt({how} mean of the replicates per group over the groups "
            f"used)",
        }
    else:
        out["pooled_note"] = (
            "pooled sd = sqrt(sum (n_g - 1) s_g^2 / sum (n_g - 1)) over the groups with 2 or more values"
        )
    # Groups that do not scatter alike are worth fewer degrees of freedom (Satterthwaite, Biometrics Bull. 1946, 2,
    # 110). The interval for that number is shown, and it never decides.
    var = (est * c) ** 2
    denom = sum((sds[g] ** 2 * dfs[g] / df) ** 2 / dfs[g] for g in sds)
    out["df_satterthwaite"] = round(var**2 / denom, 4) if denom > 0 else None
    if out["df_satterthwaite"]:
        slo, shi = pooled_chi2_interval(est, out["df_satterthwaite"])
        out |= {
            "ci_satterthwaite_lo": stored(slo, method),
            "ci_satterthwaite_hi": stored(shi, method),
            "ci_satterthwaite_note": "the chi-square interval on the Satterthwaite effective df (Satterthwaite 1946), "
            "for groups whose variances differ; approximate, and the weights use the sample variances; reported, "
            "never used for the verdict",
        }
    lo_sd, hi_sd = min(sds.values()), max(sds.values())
    out["sd_ratio_max_min"] = None if lo_sd == 0.0 else round(hi_sd / lo_sd, 6)
    bf = brown_forsythe(info["_values"])
    out["brown_forsythe"] = bf | {
        "low_power_note": "at 3 replicates per group this test has almost no power: a large p is not evidence of "
        "equal variance"
    }
    out |= pooling_trigger(sds, dfs, bf, info["_protocols"])
    return out


def _pooled_keys(rel: dict, row: dict, verdict: Callable[..., dict]) -> dict | None:
    """Check the keys of a pooled claim and note the group on its row. Returns a refusal if a key is wrong."""
    # `group` says which runs belong together. It is the unit of the bootstrap as well, because the groups are
    # independent of each other and the runs within one are not.
    group = rel.get("group")
    if not isinstance(group, str) or not group:
        return _mistake(
            verdict,
            "group",
            f'{rel["method"]} needs `group = "<column>"`, the column within which the replicates sit '
            f"(for example the ligand); none is declared",
        )
    if row["resampling_unit"] and row["resampling_unit"] != group:
        return _mistake(
            verdict,
            "resampling_unit",
            f"{rel['method']} resamples groups, so `resampling_unit` must be the group column: group = {group!r}, and "
            f"this claim or its dataset declares resampling_unit = {row['resampling_unit']!r}",
        )
    row["resampling_unit"] = group
    row["group"] = group
    # The claim can name a `pool_check` claim. Its answer is added when all claims are judged (`_link_pool_checks`).
    if rel["method"] != "pool_check" and rel.get("pool_check"):
        row["pool_check"] = str(rel["pool_check"])
    if row["x"] != row["y"]:
        return _mistake(
            verdict,
            "x_or_y",
            f"{rel['method']} is a one-column method: write x = y (x = {rel['x']!r}, y = {rel['y']!r})",
        )
    # The optional keys. A misspelt value must not turn into the default without a word.
    if rel["method"] != "pool_check" and rel.get("interval") is not None and rel["interval"] not in INTERVALS:
        return _mistake(verdict, "interval", f"interval = {rel['interval']!r} is not one of {', '.join(INTERVALS)}")
    if (
        rel["method"] == "pooled_se"
        and rel.get("replicate_mean") is not None
        and rel["replicate_mean"] not in REPLICATE_MEANS
    ):
        return _mistake(
            verdict,
            "replicate_mean",
            f"replicate_mean = {rel['replicate_mean']!r} is not one of {', '.join(REPLICATE_MEANS)}",
        )
    if rel["method"] == "pool_check" and (
        isinstance(rel.get("claimed"), bool) or rel.get("claimed") not in (None, 1, 1.0)
    ):
        return _mistake(
            verdict,
            "claimed",
            f"pool_check claims that pooling is justified, claimed = 1; claimed = {rel['claimed']!r} is not accepted "
            f"(a claim that pooling is NOT justified is not a pool_check claim)",
        )
    if rel["method"] == "pool_check" and rel.get("claimed_range") is not None:
        why = "pool_check is deterministic and takes claimed = 1, not claimed_range"
        return _mistake(verdict, "claimed_range", why)
    return None


def _judge_pool_check(row: dict, info: dict, verdict: Callable[..., dict]) -> dict:
    """The answer to a `pool_check` claim. It comes from the tests of `pooling_trigger`, and there is no interval."""
    sds, group = info["_sds"], row["group"]
    bf = brown_forsythe(info["_values"])
    trigger = pooling_trigger(sds, info["_dfs"], bf, info["_protocols"])
    row |= {
        "brown_forsythe": bf,
        "n_units": info["n_groups_used"],
        "r_squared": None,
        "p_value": None,
        "p_method": "not applicable: pool_check is deterministic",
        "claimed": 1.0,
        **trigger,
    }
    lo_sd, hi_sd = min(sds.values()), max(sds.values())
    row["sd_ratio_max_min"] = None if lo_sd == 0.0 else round(hi_sd / lo_sd, 6)
    outcome, estimate, why = pool_check_outcome(trigger["pool_criteria"])
    if estimate is not None:
        row["estimate"] = estimate
    alone = f", {info['n_groups_dropped']} left out for a single value," if info["n_groups_dropped"] else ""
    return verdict(
        outcome,
        f"pool_check over {info['n_groups_used']} {group}(s){alone} on {info['df']} degrees of freedom: {why}",
    )


def _deciding_interval(
    rel: dict, pairs: list[tuple[float, float]], info: dict, est: float, estimate: Callable[..., float | None]
) -> tuple[dict, tuple[float, float] | None]:
    """What the row says about the bootstrap interval and the choice of an interval, and the bounds that were chosen.

    The bounds are None if the claim asks for the bootstrap and there are fewer than three groups to draw from.
    """
    method, n_groups = rel["method"], info["n_groups_used"]
    boot = bootstrap_ci(pairs, None, estimate=estimate)
    # The claim can say which interval decides. If it does not, it is the chi-square interval for a few groups and the
    # bootstrap for many.
    declared = rel.get("interval")
    use = declared or ("bootstrap" if n_groups >= POOL_BOOTSTRAP_MIN_GROUPS else "chi2")
    shown = {
        "ci_bootstrap_lo": stored(boot[0], method) if boot else None,
        "ci_bootstrap_hi": stored(boot[1], method) if boot else None,
        "ci_bootstrap_note": (
            "percentile bootstrap over the groups, 2000 resamples; too narrow with few groups (Hesterberg 2015); "
            "measured 0.85 coverage at 8 groups of 3 runs"
            if boot
            else "needs at least 3 groups"
        ),
        "interval": use,
        "interval_source": (
            "declared in the claim"
            if declared
            else f"default: {n_groups} groups, {'at or above' if use == 'bootstrap' else 'below'} "
            f"{POOL_BOOTSTRAP_MIN_GROUPS}"
        ),
    }
    # The bounds as they are. The ones on the row are rounded, and the verdict must not depend on that.
    if use == "chi2":
        return shown, pooled_chi2_interval(est, info["df"])
    if boot is None:
        return shown, None
    return shown, (boot[0], boot[1])


def _pooled_sentence(row: dict, method: str, est: float, lo: float, hi: float) -> str:
    """The sentence of a pooled result: which interval decides, what the other one is, and if pooling is in order."""
    use, group, n_groups = row["interval"], row["group"], row["n_units"]
    if use == "chi2":
        other, other_lo, other_hi = "bootstrap", row["ci_bootstrap_lo"], row["ci_bootstrap_hi"]
    else:
        other, other_lo, other_hi = "chi-square", row["ci_chi2_lo"], row["ci_chi2_hi"]
    other_text = "not available (fewer than 3 groups)" if other_lo is None else f"[{other_lo:.4g}, {other_hi:.4g}]"
    flag = (
        "the trigger rule says pooling is justified"
        if row["pool_justified"]
        else f"the trigger rule says pooling is NOT justified (failed: {', '.join(row['pool_failed'])}); the verdict "
        f"is unchanged"
    )
    unchecked = f"; not computed: {', '.join(row['pool_unchecked'])}" if row["pool_unchecked"] else ""
    return (
        f"the 95% {use} CI [{lo:.4g}, {hi:.4g}] for {method} = {est:.4g} (pooled over {n_groups} {group}(s) on "
        f"{row['df']} degrees of freedom, {row['n_groups_dropped']} dropped for a single value; the {use} interval "
        f"decides ({row['interval_source']}); the {other} interval is {other_text}; {flag}{unchecked}), {n_groups} "
        f"{group}(s)"
    )


def _pooled(
    rel: dict, row: dict, rows: list[dict], x: str, y: str, unit: str | None, verdict: Callable[..., dict]
) -> dict:
    """Judge a `pooled_sd`, a `pooled_se` or a `pool_check` claim.

    The first two say how much repeated runs scatter, "0.3 kcal/mol from run to run". The third says that the groups
    may be pooled.
    """
    method, group = rel["method"], row["group"]
    protocol = rel.get("protocol")
    if protocol is not None and (not isinstance(protocol, str) or protocol not in columns_of(rows)):
        return _mistake(
            verdict,
            "protocol",
            f"protocol = {protocol!r} is not a column of the data, so whether the groups share one protocol cannot be "
            f"checked",
        )
    pairs, info = _pooled_groups(rows, y, group, protocol)
    row |= {k: v for k, v in info.items() if k != "refused" and not k.startswith("_")}
    if info["refused"]:
        return verdict(UNVERIFIABLE, info["refused"])
    n_groups = info["n_groups_used"]
    if n_groups < 2:
        return verdict(
            UNVERIFIABLE,
            f"fewer than 2 {group} groups have 2 or more values ({n_groups} do, {info['n_groups_dropped']} "
            f"have a single value and are dropped), so there is no within-group spread to pool",
        )
    if method == "pool_check":
        return _judge_pool_check(row, info, verdict)
    # The estimate. If no group scatters at all it is 0, and neither interval means anything.
    how = rel.get("replicate_mean") or "harmonic"
    estimate = METHODS[method].estimate
    if method == "pooled_se" and how == "arithmetic":
        estimate = _pooled_se_arithmetic
    est = estimate([p[0] for p in pairs], [p[1] for p in pairs])
    if est is None or not math.isfinite(est):
        return verdict(UNVERIFIABLE, "the pooled estimate is undefined on these groups")
    if est == 0.0:
        row["estimate"] = 0.0
        return verdict(
            UNVERIFIABLE,
            f"every value is identical within every one of the {n_groups} groups, so the pooled "
            f"{'sd' if method == 'pooled_sd' else 'se'} is exactly 0; that is a finding about the "
            f"values (or about a rounded column), but a zero-variance sample gives no interval to judge a claim by",
        )
    row["estimate"] = stored(est, method)
    row |= _pooled_diagnostics(info, method, est, how)
    # Both intervals are shown, and one of them decides.
    shown, bounds = _deciding_interval(rel, pairs, info, est, estimate)
    row |= shown
    if bounds is None:
        return verdict(
            UNVERIFIABLE,
            f"fewer than 3 independent units to resample over {group}, so no bootstrap interval exists "
            f"(the chi-square interval is [{row['ci_chi2_lo']:.4g}, {row['ci_chi2_hi']:.4g}]; "
            f'declare interval = "chi2" to use it)',
        )
    lo, hi = bounds
    row |= {
        "ci_lo": stored(lo, method),
        "ci_hi": stored(hi, method),
        "ci_level": 0.95,
        "n_units": n_groups,
        "ci_width": stored(hi - lo, method),
    }
    where = _pooled_sentence(row, method, est, lo, hi)
    return _value_verdict(rel, row, est, lo, hi, n_groups, group, verdict, where=where)


# A free energy over two wells. A calculation that turns a state A into a state B often stays in one conformation of A,
# and then its result holds for that conformation only. Call the conformations well 0 and well 1. The free energy of
# well W is dF_W = -kT ln(Z_B,W / Z_A,W), and the whole state weighs each well by the share p_W of frames that a plain
# simulation of A spends in it: dF = -kT ln(sum_W p_W exp(-dF_W / kT)). Only frames in one of the two wells count. Call
# p the share of well 1 among them, and delta the difference dF_1 - dF_0. Then
#
#     dF - dF_0 = -kT ln(1 - p + p exp(-delta / kT))
#
# The shift is 0 if well 1 is empty and delta if all these frames are in it. p and delta come from two experiments, and
# each has independent units of its own. So they stay in two tables that are never joined, and every draw of the
# bootstrap draws from both. The result also shows the interval from each one alone, which tells where more data would
# help.


def stratified_shift(p: float, delta: float, kT: float) -> float:
    """How far a free energy moves when a second well is taken into account: -kT ln(1 - p + p exp(-delta / kT)).

    p is the share of the second well among the frames that are in one of the two, and delta is the free energy of the
    second well minus the one of the first, in the unit of `kT`. The shift lies between 0 and delta.

    Examples
    --------
    >>> round(stratified_shift(0.5, 1.0, 0.593), 3), stratified_shift(1.0, 1.0, 0.593)
    (0.31, 1.0)
    """
    if not (0.0 <= p <= 1.0) or not (kT > 0) or not math.isfinite(delta):
        raise ValueError(f"p = {p!r} must lie in [0, 1], kT = {kT!r} must be positive, delta = {delta!r} finite")
    # The sum below can come out as 3e-17 here, and that would refute a claim of exactly 0.
    if delta == 0.0:
        return 0.0
    # Take the largest term out of the sum, so that a large delta cannot overflow.
    terms = []
    if p < 1.0:
        terms.append(math.log1p(-p))
    if p > 0.0:
        terms.append(math.log(p) - delta / kT)
    m = max(terms)
    return -kT * (m + math.log(sum(math.exp(t - m) for t in terms)))


def _constant_offset(rows: list[dict], column: str) -> tuple[float | None, str | None]:
    """The one number that an offset column holds in every row, or None and the reason why it cannot be used."""
    if column not in columns_of(rows):
        return None, f"offset = {column!r} is not a column of y's dataset"
    try:
        vals = {float(r[column]) for r in rows}
    except (ValueError, TypeError, KeyError):
        return None, f"offset column {column!r} holds a non-numeric value"
    if len(vals) != 1 or not all(math.isfinite(v) for v in vals):
        return None, (
            f"offset column {column!r} must hold one finite value on every row; it holds {len(vals)} distinct value(s)"
        )
    return vals.pop(), None


def _stratified_inputs(
    xrows: list[dict], x: str, xunit: str | None, yrows: list[dict], y: str, yunit: str | None, offset: str | None
) -> dict:
    """The frames in each well for every unit of x, the deltas for every unit of y, the offset, and what was counted.

    If there can be no estimate, the reason stands under `refused`.
    """
    # Count the frames of each unit that are in the first well (0), in the second (1), and in neither.
    info: dict = {"refused": None}
    xu: dict[str, list[int]] = {}
    for i, r in enumerate(xrows):
        u = unit_label(r, xunit) if xunit else f"row{i}"
        c = xu.setdefault(u, [0, 0, 0])
        try:
            v = float(r[x])
        except (ValueError, TypeError, KeyError):
            c[2] += 1
            continue
        if v == 1.0:
            c[1] += 1
        elif v == 0.0:
            c[0] += 1
        else:
            c[2] += 1
    # Collect the deltas of each unit.
    yu: dict[str, list[float]] = {}
    bad = []
    for i, r in enumerate(yrows):
        u = unit_label(r, yunit) if yunit else f"row{i}"
        try:
            v = float(r[y])
        except (ValueError, TypeError, KeyError):
            v = float("nan")
        if not math.isfinite(v):
            bad.append(u or f"(no {yunit})")
            continue
        yu.setdefault(u, []).append(v)
    n_first, n_second, n_other = (sum(c[well] for c in xu.values()) for well in range(3))
    blank, blank_y = xu.pop("", [0, 0, 0]), yu.pop("", [])
    info |= {
        "_xu": xu,
        "_yu": yu,
        "n_rows": len(xrows),
        "n_first_well": n_first,
        "n_second_well": n_second,
        "n_other": n_other,
        "share_other": round(n_other / len(xrows), 6) if xrows else None,
        "n_units": len(xu),
        "n_units_y": len(yu),
        "n_rows_y": len(yrows),
    }
    # A delta that is not a number is an estimate that failed. Leaving it out would change the answer without a word.
    if bad:
        info["refused"] = (
            f"{len(bad)} value(s) of {y} are blank, non-numeric or non-finite (in {', '.join(sorted(set(bad))[:5])}): "
            f"a delta that failed is a failed cell with a reason, not a value, and dropping it would change the "
            f"estimate"
        )
        return info
    # A frame in neither well is not used, so it does not matter if its label is missing.
    info["refused"] = no_label_refusal(blank[0] + blank[1], n_first + n_second, xunit) or no_label_refusal(
        len(blank_y), len(yrows), yunit
    )
    if info["refused"]:
        return info
    if n_first + n_second == 0:
        info["refused"] = f"no row of {x} is 0 or 1, so neither well is populated and p is undefined"
        return info
    # The offset is one number that is added to the shift, such as the free energy of the first well. It stands in a
    # column of the second table and has to be the same in every row.
    if offset is None:
        info["offset"] = 0.0
        return info
    value, info["refused"] = _constant_offset(yrows, offset)
    if value is not None:
        info["offset"] = value
    return info


def stratified_bootstrap(xu: dict, yu: dict, kT: float, offset: float, level: float = 0.95) -> dict | None:
    """The interval of offset + `stratified_shift`, from drawing the units of both tables again.

    Parameters
    ----------
    xu
        For each unit of the first table, its frames in the first well, in the second, and in neither.
    yu
        For each unit of the second table, its values of delta.
    kT, offset
        The thermal energy, and the number that is added to every shift.
    level
        The level of the intervals.

    Returns
    -------
    dict or None
        `p` and `delta` as they were measured, the interval `ci`, the same with only one table drawn again
        (`ci_population_only`, `ci_delta_only`), the intervals `ci_p` and `ci_delta`, and `n_draws`, the number of
        draws that could be used. None with fewer than three units in either table, or when more than half of the
        draws have no frame in either well.
    """
    xs, ys = list(xu.values()), list(yu.values())
    if len(xs) < 3 or len(ys) < 3:
        return None
    n0 = sum(c[0] for c in xs)
    n1 = sum(c[1] for c in xs)
    flat = [v for vs in ys for v in vs]
    p0, d0 = n1 / (n0 + n1), sum(flat) / len(flat)
    rng = random.Random(SEED)
    both, ponly, donly, ps, ds = [], [], [], [], []
    for _ in range(N_BOOT):
        # Draw units of frames and count the two wells.
        a = b = 0
        for _ in range(len(xs)):
            c = rng.choice(xs)
            a += c[0]
            b += c[1]
        # Draw units of deltas and take the mean of all their values.
        s = n = 0.0
        for _ in range(len(ys)):
            vs = rng.choice(ys)
            s += sum(vs)
            n += len(vs)
        d = s / n
        ds.append(d)
        donly.append(offset + stratified_shift(p0, d, kT))
        # Without a frame in either well this draw has no p.
        if a + b == 0:
            continue
        p = b / (a + b)
        ps.append(p)
        both.append(offset + stratified_shift(p, d, kT))
        ponly.append(offset + stratified_shift(p, d0, kT))
    if len(both) < N_BOOT // 2:
        return None
    alpha = (1 - level) / 2

    def pct(v: list[float]) -> tuple[float, float]:
        v = sorted(v)
        return v[int(alpha * len(v))], v[min(int((1 - alpha) * len(v)), len(v) - 1)]

    return {
        "p": p0,
        "delta": d0,
        "ci": pct(both),
        "ci_population_only": pct(ponly),
        "ci_delta_only": pct(donly),
        "ci_p": pct(ps),
        "ci_delta": pct(ds),
        "n_draws": len(both),
    }


def _stratified_placeholder(xs: list[float], ys: list[float]) -> float | None:
    """What `METHODS` holds for `stratified_dF`. It is never called, because `_stratified` reads two tables."""
    return None


def _no_unit(columns: list[str]) -> str:
    """What to tell the user about columns without a declared unit."""
    return (
        f"no unit declared for {', '.join(dict.fromkeys(columns))}. Add a `unit` to the [[variables]] block of each "
        f'in context.toml, or unit = "1" for a number without a unit'
    )


def _stratified_refusal(
    rel: dict, row: dict, x: str, y: str, sets: dict, columns: dict, declared: dict, verdict: Callable[..., dict]
) -> dict | None:
    """The refusal of a `stratified_dF` claim whose keys, columns or units are wrong. None if they are in order."""
    xd, yd, unit = row["x_dataset"], row["y_dataset"], row["resampling_unit"]
    kT, yunit, off = row["kT"], row["y_resampling_unit"], row["offset_column"]
    # First the keys of the claim.
    if not isinstance(kT, (int, float)) or isinstance(kT, bool) or not math.isfinite(kT) or kT <= 0:
        why = f"stratified_dF needs `kT`, a positive number in the unit of y ({rel['y']}); got {kT!r}"
        return _mistake(verdict, "kT", why)
    if xd == yd:
        return _mistake(
            verdict,
            "x_or_y",
            "stratified_dF reads the well labels and the deltas from two different datasets (frames of the end state, "
            "and per-unit estimates of the difference between two ladders); x and y name one dataset",
        )
    # Then the tables. They need rows, and every column that the claim names. A table without rows has no columns
    # either, so its columns are not called missing.
    xrows, yrows = sets[xd]["rows"], sets[yd]["rows"]
    missing = []
    if xrows and x not in columns[xd]:
        missing.append(f"{xd}.{x}")
    if yrows and y not in columns[yd]:
        missing.append(f"{yd}.{y}")
    if unit and xrows and unit not in columns[xd]:
        missing.append(f"{xd}.{unit} (resampling_unit)")
    if yunit and yrows and (not isinstance(yunit, str) or yunit not in columns[yd]):
        missing.append(f"{yd}.{yunit} (y_resampling_unit)")
    if missing:
        return _mistake(verdict, "x_or_y", f"the data has no column {', '.join(missing)}")
    if off is not None and yrows and (not isinstance(off, str) or off not in columns[yd]):
        return _mistake(verdict, "offset", f"offset = {off!r} is not a column of y's dataset ({yd})")
    if not xrows or not yrows:
        return verdict(
            UNVERIFIABLE, f"the data has no rows in {', '.join(d for d, r in ((xd, xrows), (yd, yrows)) if not r)}"
        )
    # Then the units. The offset is added to a free energy, so the two must not have different ones.
    undeclared = [c for (d_, c) in ((xd, x), (yd, y)) if declared.get((d_, c), {}).get("unit") is None]
    if undeclared:
        return verdict(UNVERIFIABLE, _no_unit(undeclared))
    off_unit = declared.get((yd, off), {}).get("unit") if off else None
    if off_unit is not None and off_unit != row["y_unit"]:
        return verdict(
            UNVERIFIABLE,
            f"offset = {off!r} is added to y, so the two must share one declared unit (got offset: "
            f"{off_unit!r}, y {rel['y']!r}: {row['y_unit']!r})",
        )
    return None


def _stratified(rel: dict, row: dict, sets: dict, columns: dict, declared: dict, verdict: Callable[..., dict]) -> dict:
    """Judge a `stratified_dF` claim, the free energy of a state with two conformations (see the comment above).

    x holds the well of each frame, and y, in another dataset, the estimates of the difference between the two wells.
    """
    method, xd, yd, unit = rel["method"], row["x_dataset"], row["y_dataset"], row["resampling_unit"]
    x, y = row["x"].removeprefix(f"{xd}."), row["y"].removeprefix(f"{yd}.")
    yunit = rel.get("y_resampling_unit") or sets[yd]["spec"].get("resampling_unit")
    row |= {"kT": rel.get("kT"), "y_resampling_unit": yunit, "offset_column": rel.get("offset")}
    refusal = _stratified_refusal(rel, row, x, y, sets, columns, declared, verdict)
    if refusal:
        return refusal
    info = _stratified_inputs(sets[xd]["rows"], x, unit, sets[yd]["rows"], y, yunit, row["offset_column"])
    row |= {k: v for k, v in info.items() if k != "refused" and not k.startswith("_")}
    if info["refused"]:
        return verdict(UNVERIFIABLE, info["refused"])
    # The interval comes from the draws, and the estimate from the data as they are.
    kT, offset = float(row["kT"]), info["offset"]
    drawn = stratified_bootstrap(info["_xu"], info["_yu"], kT, offset)
    p = info["n_second_well"] / (info["n_first_well"] + info["n_second_well"])
    deltas = [v for vs in info["_yu"].values() for v in vs]
    delta = sum(deltas) / len(deltas)
    est = offset + stratified_shift(p, delta, kT)
    row |= {
        "estimate": stored(est, method),
        "p_second_well": round(p, 6),
        "delta": stored(delta, method),
        "shift": stored(est - offset, method),
        "offset": offset,
    }
    if drawn is None:
        return verdict(
            UNVERIFIABLE,
            f"fewer than 3 independent units to resample (x: {info['n_units']} {unit or 'row'}(s), "
            f"y: {info['n_units_y']} {yunit or 'row'}(s)), so no interval exists",
        )
    lo, hi = drawn["ci"]
    row |= {
        "ci_lo": stored(lo, method),
        "ci_hi": stored(hi, method),
        "ci_level": 0.95,
        "ci_width": stored(hi - lo, method),
        "n_units": info["n_units"],
        "n_draws": drawn["n_draws"],
        "ci_population_only": [stored(v, method) for v in drawn["ci_population_only"]],
        "ci_delta_only": [stored(v, method) for v in drawn["ci_delta_only"]],
        "ci_p_second_well": [round(v, 6) for v in drawn["ci_p"]],
        "ci_delta": [stored(v, method) for v in drawn["ci_delta"]],
        "interval_source": f"percentile bootstrap, each draw resampling {info['n_units']} {unit or 'row'}(s) of {xd} "
        f"and {info['n_units_y']} {yunit or 'row'}(s) of {yd}",
    }
    po, do = row["ci_population_only"], row["ci_delta_only"]
    count = (
        f" (p of the second well {row['p_second_well']:.4g} over {row['n_first_well'] + row['n_second_well']} rows in "
        f"the two wells, {row['n_other']} in neither; delta {row['delta']:.4g} over {row['n_units_y']} "
        f"{yunit or 'row'}(s); shift {row['shift']:.4g}; the population alone gives [{po[0]:.4g}, {po[1]:.4g}], delta "
        f"alone [{do[0]:.4g}, {do[1]:.4g}])"
    )
    return _value_verdict(rel, row, est, lo, hi, info["n_units"], unit, verdict, count=count)


def _snap(vs: list[float], tol: float) -> list[int]:
    """The number of the nearest multiple of `tol` for each value, so that rounding noise does not order equal values.

    Two values on either side of the middle between two multiples get different numbers, however close they are.
    """
    return [math.floor(v / tol + 0.5) for v in vs]


def spearman_tie_tol(tol: float) -> Callable[[list[float], list[float]], float | None]:
    """`spearman` with the values rounded to multiples of `tol` first, for a claim that declares `tie_tol`.

    Results that should be equal, such as one free energy from eight seeds, often differ in the ninth digit. Without
    the rounding their ranks would follow that noise.
    """

    def estimate(xs: list[float], ys: list[float]) -> float | None:
        return spearman(_snap(xs, tol), _snap(ys, tol))

    return estimate


def kendall_tie_tol(tol: float) -> Callable[[list[float], list[float]], float | None]:
    """`kendall` with the values rounded to multiples of `tol` first, see `spearman_tie_tol`."""

    def estimate(xs: list[float], ys: list[float]) -> float | None:
        return kendall(_snap(xs, tol), _snap(ys, tol))

    return estimate


class Difference(NamedTuple):
    """The extra fields of a method that compares two scores on the same rows.

    Such a claim names a third column, `baseline`. The result is the statistic of `y` minus that of `baseline`.
    """

    # What is left when a claim declares no `baseline`, for the message that says so: "one AUROC".
    one: str
    # True when the difference has the unit of x, as an error has. The three columns must then declare the same unit.
    same_unit: bool
    # (row, xs, ys, baselines) -> keys for the row: the two scores that are subtracted, and what helps to read them.
    parts: Callable[..., dict]
    # (pairs, clusters, estimate, n_perm) -> the p value and the smallest one possible, or None. The two columns change
    # places within a whole unit.
    swap_p: Callable[..., tuple | None]
    # (row, unit) -> how the interval was made, in words.
    interval: Callable[[dict, str], str]
    # (row, unit, draws) -> how the p value was made, in words.
    p_method: Callable[[dict, str, int], str]
    # Why the difference can be undefined, in words.
    undefined: str = "a column among {x}, {y} and {baseline} is constant or fewer than 3 rows remain"
    # What the sentence of the verdict calls the statistic, and its number format there.
    shown_as: tuple[str, str] = ("r", ".3f")


class Method(NamedTuple):
    """One statistic that a claim can name in its key `method`.

    To add a statistic, write a function that computes it and give it an entry in `METHODS`. The fields without a
    default have to be decided for each method, because a silent default would make its verdicts wrong.

    Examples
    --------
    >>> METHODS["median"].kind, METHODS["median"].estimate([], [1.0, 2.0, 9.0])
    ('value', 2.0)
    """

    # (xs, ys) -> the statistic, or None where it is undefined.
    estimate: Callable[..., float | None]
    # A correlation says how two columns go together, and it has a p value. A value is one number, such as a mean.
    kind: Literal["correlation", "value"]
    # The lowest and the highest number it can give, with None for an open end. `pool_check` has no interval, so no
    # span.
    span: tuple[float | None, float | None] | None
    # What a correlation gives when there is no effect. The p value is measured from there. None for a value, and for
    # bedroc, where it depends on the data.
    null: float | None
    # Which rows have to come from at least MIN_UNITS_PER_CLASS independent units before there is an interval. "both
    # classes" are the rows with x >= 0.5 and the others. A share gives the rule for its denominator, and the same rule
    # in words: 200 compounds with 3 hits are 3 units for recall.
    units_in: Literal["both classes"] | tuple[Callable[[Any], bool], str] | None
    # The claim keys that this method reads and most others do not. `_read_keys` or the function that does the method
    # checks them. `baseline` is not listed, because it comes with `difference`.
    keys: tuple[str, ...] = ()
    # The number that the claim gives as `tie_tol` or `alpha` -> the estimate function that uses it.
    bind: Callable[[float], Callable] | None = None
    # What R squared was computed on, as the row says it. None where it is not reported.
    r_squared_is_on: str | None = None
    # Why R squared is not reported, or how to read it.
    r_squared_note: str | None = None
    # (rel, row, rows, x, y, unit, verdict) -> the finished row, for a method that turns the rows into numbers in its
    # own way, such as one sign per unit. The others go through `_by_row`, except `stratified_dF`, whose x and
    # y do not come in pairs.
    own: Callable[..., dict] | None = None
    # Only for a method that compares two scores on the same rows.
    difference: Difference | None = None


# Why a difference of two AUROCs or two BEDROCs can be undefined.
_ONE_CLASS = (
    "either every row is labelled the same way, or one of {y} and {baseline} is unreadable on every row that the "
    "other is readable on"
)


#: Every statistic that a claim can name. The table "Methods" in docs/REFERENCE.md says what x and y are for each one.
METHODS: dict[str, Method] = {
    "pearson": Method(pearson, "correlation", span=(-1.0, 1.0), null=0.0, units_in=None, r_squared_is_on="values"),
    "spearman": Method(
        spearman,
        "correlation",
        span=(-1.0, 1.0),
        null=0.0,
        units_in=None,
        keys=("tie_tol",),
        bind=spearman_tie_tol,
        r_squared_is_on="ranks",
    ),
    # Kendall's tau-b, a rank correlation that corrects for ties. Its square is no share of variance; the row says so.
    "kendall": Method(
        kendall,
        "correlation",
        span=(-1.0, 1.0),
        null=0.0,
        units_in=None,
        keys=("tie_tol",),
        bind=kendall_tie_tol,
        r_squared_is_on="tau-b",
        r_squared_note="tau-b squared, a squared rank correlation; not a share of variance",
    ),
    # How well a score puts the hits before the rest: x is the label, 1 for a hit, and y the score, which has to be
    # higher for the better compounds. A score that says nothing gives 0.5, so the p value is measured from there.
    "roc_auc": Method(
        roc_auc,
        "correlation",
        span=(0.0, 1.0),
        null=0.5,
        units_in="both classes",
        r_squared_note="not reported: AUC is a probability of correct ordering, not a correlation",
    ),
    # Like roc_auc, but the top of the list counts most: a hit at place k of N weighs exp(-alpha * k / N). A claim has
    # to state `alpha`, so the estimate here gives None until `_by_row` binds one. What a random order scores depends
    # on `alpha` and on the share of hits, so `_judge` works it out from the data.
    "bedroc": Method(
        _bedroc_needs_alpha,
        "correlation",
        span=(0.0, 1.0),
        null=None,
        units_in="both classes",
        keys=("alpha",),
        bind=bedroc_alpha,
        r_squared_note="not reported: BEDROC is a weighted early-recognition score, not a correlation",
    ),
    # The differences ask whether score y does better than the score `baseline` on the same rows. Both scores of a row
    # are always drawn together, so whatever makes a compound easy or hard for both of them cancels. This first one
    # asks which score puts the hits before the rest more often. A positive number says that y does.
    "roc_auc_difference": Method(
        roc_auc_difference,
        "correlation",
        span=(-1.0, 1.0),
        null=0.0,
        units_in="both classes",
        r_squared_note=(
            "not reported: this is a difference of two probabilities of correct ordering, and its "
            "square is not a share of anything"
        ),
        difference=Difference(
            one="one AUROC",
            same_unit=False,
            swap_p=paired_swap_p,
            parts=lambda row, xs, ys, bs: {
                "n_actives": sum(1 for v in xs if v >= 0.5),
                "auc_y": roc_auc(xs, ys),
                "auc_baseline": roc_auc(xs, bs),
            },
            interval=lambda row, u: _paired_bootstrap(u, "AUROCs"),
            undefined=_ONE_CLASS,
            p_method=lambda row, u, draws: (
                f"two-sided paired randomisation over {row['n_units']} {u}(s), {draws} draws: the two "
                f"score columns are swapped within a whole {u} on a fair coin, both on mid-ranks "
                f"over the table (AUROC is invariant under that map). THE NULL IS THAT THE TWO COLUMNS ARE "
                f"INTERCHANGEABLE, not that either reads the label. Two columns rarely share a tie structure, "
                f"so the exchangeability is approximate and the verdict does not depend on this p"
            ),
        ),
    ),
    # Which score puts more of the hits at the very top. Both use the same `alpha`. A random order scores the same for
    # both, because the rows are the same, so it cancels and the null is 0.
    "bedroc_difference": Method(
        _bedroc_difference_needs_alpha,
        "correlation",
        span=(-1.0, 1.0),
        null=0.0,
        units_in="both classes",
        keys=("alpha",),
        bind=bedroc_difference_alpha,
        r_squared_note=(
            "not reported: this is a difference of two weighted early-recognition scores, and its square is "
            "not a share of anything"
        ),
        difference=Difference(
            one="one BEDROC",
            same_unit=False,
            swap_p=paired_swap_p,
            parts=_bedroc_parts,
            interval=lambda row, u: _paired_bootstrap(
                u, f"BEDROCs at alpha = {row['alpha']:g}", ", S_min, S_max and the random expectation among it,"
            ),
            undefined=_ONE_CLASS,
            p_method=lambda row, u, draws: (
                f"two-sided paired randomisation over {row['n_units']} {u}(s), {draws} draws: the two score "
                f"columns are swapped within a whole {u} on a fair coin, both on mid-ranks over the "
                f"table (BEDROC reads only the order and the ties, so it is invariant under that map). THE NULL IS "
                f"THAT THE TWO COLUMNS ARE INTERCHANGEABLE, not that either reads the label, and it is CENTRED ON 0 "
                f"although neither BEDROC is centred on a constant: the random expectation "
                f"{row.get('random_expectation')} is a property of these rows and alpha = {row['alpha']:g}, so both "
                f"columns carry it and it cancels in every draw of the difference. Two columns rarely share a tie "
                f"structure, and at alpha = {row['alpha']:g} the mismatch falls where "
                f"{row['weight_share_top_8pct']:g} of the weight sits (the first 8% of the list), so the "
                f"exchangeability is approximate and the verdict does not depend on this p"
            ),
        ),
    ),
    # Which score follows x more closely, by rank or by value. Correlations of -1 and 1 differ by 2, hence the span.
    "spearman_difference": Method(
        spearman_difference,
        "correlation",
        span=(-2.0, 2.0),
        null=0.0,
        units_in=None,
        keys=("tie_tol",),
        bind=spearman_difference_tie_tol,
        r_squared_note=(
            "not reported: this is a difference of two Spearman rank correlations, and its "
            "square is not a share of anything"
        ),
        difference=Difference(
            one="one Spearman correlation",
            same_unit=False,
            swap_p=paired_swap_p,
            parts=_spearman_parts,
            interval=lambda row, u: _paired_bootstrap(u, "Spearman correlations"),
            p_method=lambda row, u, draws: (
                f"two-sided paired randomisation over {row['n_units']} {u}(s), {draws} draws: the two "
                f"columns are swapped within a whole {u} on a fair coin, both on mid-ranks "
                f"over the table (Spearman is invariant under that map). THE NULL IS THAT THE TWO COLUMNS ARE "
                f"INTERCHANGEABLE, not that either reads x. Two columns rarely share a tie structure, "
                f"so the exchangeability is approximate and the verdict does not depend on this p"
            ),
        ),
    ),
    "pearson_difference": Method(
        pearson_difference,
        "correlation",
        span=(-2.0, 2.0),
        null=0.0,
        units_in=None,
        r_squared_note=(
            "not reported: this is a difference of two Pearson correlations, and its square is not a share of anything"
        ),
        difference=Difference(
            one="one Pearson correlation",
            same_unit=False,
            swap_p=functools.partial(paired_raw_swap_p, standardize=True),
            parts=lambda row, xs, ys, bs: {"pearson_y": pearson(xs, ys), "pearson_baseline": pearson(xs, bs)},
            interval=lambda row, u: _paired_bootstrap(u, "Pearson correlations"),
            p_method=lambda row, u, draws: (
                f"two-sided paired randomisation over {row['n_units']} {u}(s), {draws} draws: the two "
                f"columns are standardized (z-scored) independently and swapped within a whole "
                f"{u} on a fair coin (Pearson is invariant to positive affine scaling). THE NULL IS "
                f"THAT THE TWO COLUMNS ARE INTERCHANGEABLE, not that either reads x, and the verdict does "
                f"not depend on this p"
            ),
        ),
    ),
    # Which prediction is closer to x: the mean absolute error of y minus that of `baseline`. Here a negative number
    # says that y does better. An error has the unit of the column and no largest value, so the span is open.
    "mae_difference": Method(
        mae_difference,
        "correlation",
        span=(None, None),
        null=0.0,
        units_in=None,
        r_squared_note=(
            "not reported: this is a difference of two mean absolute errors, and its square is not a share of anything"
        ),
        difference=Difference(
            one="one MAE",
            same_unit=True,
            swap_p=functools.partial(paired_raw_swap_p, standardize=False),
            parts=_mae_parts,
            interval=lambda row, u: _paired_bootstrap(u, "mean absolute errors"),
            shown_as=("mae_difference", ".4g"),
            p_method=lambda row, u, draws: (
                f"two-sided paired randomisation over {row['n_units']} {u}(s), {draws} draws: the two "
                f"prediction columns (in unit {row.get('x_unit')}) are swapped raw within a whole "
                f"{u} on a fair coin. THE NULL IS THAT THE TWO COLUMNS ARE INTERCHANGEABLE, "
                f"not that either predicts x, and the verdict does not depend on this p"
            ),
        ),
    ),
    # From here on a claim is about one number and not about how two columns go together, so there is no R squared and
    # mostly no p value. A method that needs one column reads y; the claim names the same column as x. `var_share` is
    # the variance of y divided by that of x.
    "mean": Method(_mean, "value", span=(None, None), null=None, units_in=None),
    "median": Method(_median, "value", span=(None, None), null=None, units_in=None),
    "sd": Method(_sd, "value", span=(0.0, None), null=None, units_in=None),
    "var_share": Method(_var_share, "value", span=(0.0, None), null=None, units_in=None),
    "fraction": Method(_fraction, "value", span=(0.0, 1.0), null=None, units_in=None),
    # F1, precision and recall compare a prediction x with the truth y, both read as true from 0.5 on. They need a yes
    # or no for each row, so where to cut a score is decided by whatever writes the table, not here. Without any row in
    # the denominator the share is undefined, which is not the same as 0.
    "f1": Method(
        _f1, "value", span=(0.0, 1.0), null=None, units_in=(lambda p: p[0] >= 0.5 or p[1] >= 0.5, "with x or y true")
    ),
    "precision": Method(
        _precision, "value", span=(0.0, 1.0), null=None, units_in=(lambda p: p[0] >= 0.5, "with x true")
    ),
    "recall": Method(_recall, "value", span=(0.0, 1.0), null=None, units_in=(lambda p: p[1] >= 0.5, "with y true")),
    # "The correction lowers the error for most ligands": every unit gives one +1 or -1, and the estimate is the share
    # of units with +1. The row also gets the exact p value against one half.
    "sign_test": Method(
        _sign_fraction, "value", span=(0.0, 1.0), null=None, units_in=None, keys=("event",), own=_sign_test
    ),
    # "k of n units pass", from one row of 0 or 1 per unit, with the exact Clopper-Pearson interval. Resampling is no
    # help when 8 of 8 pass: every resample gives 1 and the interval would be [1, 1], where the exact one goes from
    # 0.631 to 1. The p value is measured against the share `p_null`. Without that key it is the claimed share, or one
    # half where the claim gives none between 0 and 1.
    "binomial_count": Method(
        _fraction, "value", span=(0.0, 1.0), null=None, units_in=None, keys=("p_null",), own=_binomial_count
    ),
    # "k of the K actives are among the N compounds that we picked", from a table of the whole library: x is the label
    # and y says whether the compound was picked. The places are limited, so whether one active gets in depends on the
    # others. The p value is therefore the exact hypergeometric one, from the chance to pick so many or so few blindly.
    "topn_recovery": Method(
        _topn_recovery_share, "value", span=(0.0, 1.0), null=None, units_in=None, own=_topn_recovery
    ),
    # How much repeats scatter, taken over many groups that have only a few repeats each. `group` names the column that
    # says what was repeated. Below 35 groups the chi-square interval decides, and from there on a bootstrap that draws
    # whole groups, unless the claim names one of them in `interval`. pooled_se is the error of a mean of such repeats.
    "pooled_sd": Method(
        _pooled_sd,
        "value",
        span=(0.0, None),
        null=None,
        units_in=None,
        keys=("group", "protocol", "interval", "pool_check"),
        own=_pooled,
    ),
    "pooled_se": Method(
        _pooled_se,
        "value",
        span=(0.0, None),
        null=None,
        units_in=None,
        own=_pooled,
        keys=("group", "protocol", "interval", "pool_check", "replicate_mean"),
    ),
    # Whether it is right to pool the groups, as a claim of its own. It gives 1 when none of its criteria fails and 0
    # when one does. Nothing is resampled, so there is no interval.
    "pool_check": Method(
        _pool_check_placeholder, "value", span=None, null=None, units_in=None, keys=("group", "protocol"), own=_pooled
    ),
    # The mean of y where x is 1 minus the mean where x is 0. To claim that two halves of a run agree, give the largest
    # difference that is fine as a `claimed_range` around 0.
    "mean_diff": Method(_mean_diff, "value", span=(None, None), null=None, units_in="both classes"),
    # A free energy that combines two conformations, weighted by how often each occurs. x and y are in two tables that
    # are never joined, each with its own independent units, so `_adjudicate` hands the claim to `_stratified`.
    "stratified_dF": Method(
        _stratified_placeholder,
        "value",
        span=(None, None),
        null=None,
        units_in=None,
        keys=("kT", "y_resampling_unit", "offset"),
    ),
}

# What other modules read about the methods. It is all made from METHODS, so a new method is in it by itself.

#: The function of each method, and the kind of claim it is for.
ESTIMATORS: dict[str, tuple] = {name: (m.estimate, m.kind) for name, m in METHODS.items()}
#: The span of each statistic. `pool_check` has none and is not in it.
METHOD_RANGE: dict[str, tuple[float | None, float | None]] = {
    name: m.span for name, m in METHODS.items() if m.span is not None
}
#: The methods that compare the rows with x >= 0.5 to the others.
TWO_CLASS_METHODS = frozenset(name for name, m in METHODS.items() if m.units_in == "both classes")
#: The methods that are a share of some of the rows: the rule for those rows, and the same rule in words.
DENOMINATORS: dict[str, tuple[Callable[[Any], bool], str]] = {
    name: m.units_in for name, m in METHODS.items() if isinstance(m.units_in, tuple)
}
#: The methods that compare two scores on the same rows: all of them, those that need a label as x, and the others.
ALL_PAIRED_DIFFERENCE_METHODS = frozenset(name for name, m in METHODS.items() if m.difference)
PAIRED_DIFFERENCE_METHODS = ALL_PAIRED_DIFFERENCE_METHODS & TWO_CLASS_METHODS
PAIRED_METRIC_DIFFERENCE_METHODS = ALL_PAIRED_DIFFERENCE_METHODS - TWO_CLASS_METHODS
#: The methods that read `tie_tol`, `alpha`, `group` and `kT`.
TIE_TOL_METHODS, ALPHA_METHODS, POOLED_METHODS, STRATIFIED_METHODS = (
    tuple(name for name, m in METHODS.items() if key in m.keys) for key in ("tie_tol", "alpha", "group", "kT")
)


#: Every key of a claim that means something here. `claimcheck.validate` looks for near misses of them, such as
#: `max_ci_widht`. Any other key is allowed, because a project may keep its own notes in a claim. A test fails when the
#: code reads a key that is missing here.
RELATIONSHIP_KEYS: frozenset[str] = frozenset(
    {
        # What is claimed, about which columns, by which method.
        "id",
        "x",
        "y",
        "kind",
        "method",
        "claimed",
        "claimed_range",
        "baseline",
        "join",
        "level",
        "evidence",
        # How it is resampled, and when an interval is too wide.
        "resampling_unit",
        "max_ci_width",
        "n_perm",
        *(key for m in METHODS.values() for key in m.keys),
        # Families of claims.
        "family",
        "claimed_family_alpha",
        "family_method",
        # The figure of the claim (`claimcheck.figures`).
        "figure",
        "plot",
        "group_labels",
    }
)


def default_width_limit(method: str) -> float | None:
    """The widest interval that a claimed number may agree with when the claim sets no `max_ci_width`.

    It is half of what the statistic can span. A statistic with an open end, such as a mean, has no such limit, because
    in the user's own unit no width is too wide by itself. `claimcheck.scrutiny` warns when a claim agrees without one.

    Parameters
    ----------
    method
        A name in `METHODS`.

    Returns
    -------
    float or None
        The limit, or None when there is none.

    Examples
    --------
    >>> default_width_limit("pearson"), default_width_limit("fraction"), default_width_limit("mean")
    (1.0, 0.5, None)
    """
    lo, hi = METHOD_RANGE.get(method, (None, None))
    return None if lo is None or hi is None else MAX_INFORMATIVE_WIDTH * (hi - lo) / 2


def stored(v: float, method: str) -> float:
    """`v` rounded as claims.json keeps it. The verdict is decided before this, on the unrounded number.

    A statistic with two fixed ends, such as a correlation, gets six decimals. Any other may be in the user's unit,
    where six decimals of a Kd of 3.4e-8 mol/L are 0. It gets six decimals or ten significant figures, whichever is
    closer.

    Examples
    --------
    >>> stored(0.123456789, "pearson"), stored(3.4567e-8, "mean"), stored(-1234567.1234, "mean")
    (0.123457, 3.4567e-08, -1234567.1234)
    """
    six = round(v, 6)
    if default_width_limit(method) is not None:
        return six
    return min(six, float(f"{v:.10g}"), key=lambda near: abs(near - v))


def permutation_p(
    pairs: list[tuple[float, float]],
    clusters: list[str] | None,
    estimate: Callable[..., float | None] = pearson,
    n_perm: int = N_BOOT,
    centre: float = 0.0,
    null_out: list | None = None,
) -> tuple[float, float] | None:
    """The p value of a statistic: how often chance alone gets at least as far from `centre` as the data do.

    The usual formulas for a p value take every row as an independent sample. Rows of one unit are not, so here whole
    units are shuffled, as `bootstrap_ci` draws whole units. In each draw a unit keeps its own x and gets the y values
    of another unit, or by chance its own. Units differ in size, so each row draws one of those values at random, and
    a value can come twice even when the sizes are equal. With one row per unit this is a plain shuffle of y.

    Parameters
    ----------
    pairs
        One (x, y) for each row.
    clusters
        The unit of each row. None makes every row a unit of its own.
    estimate
        (xs, ys) -> the statistic, or None where it is undefined.
    n_perm
        How many draws to make.
    centre
        What the statistic is when there is no effect: 0 for a correlation, 0.5 for a ROC AUC.
    null_out
        A list that receives the distance from `centre` in each draw, or NaN where the statistic is undefined. Claims
        on the same rows and units get the same shuffles, so their lists can be read draw by draw (see `maxT_adjust`).

    Returns
    -------
    (p, floor) or None
        The two-sided p value, and the smallest one that this many draws can give. A p value at its floor means that
        there were too few draws to say more, not that the effect is huge. None with fewer than 3 units, or when the
        statistic is undefined for the data or in more than half of the draws.
    """
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    obs = estimate(xs, ys)
    if obs is None:
        return None
    # Which rows belong to which unit.
    if clusters is None:
        idx_by: dict[str, list[int]] = {str(i): [i] for i in range(len(pairs))}
    else:
        idx_by = {}
        for i, c in enumerate(clusters):
            idx_by.setdefault(c, []).append(i)
    keys = list(idx_by)
    if len(keys) < 3:
        return None
    # The seed is fixed, so the same data always give the same p value.
    rng = random.Random(SEED + 1)
    hits = done = 0
    for _ in range(n_perm):
        sigma = keys[:]
        rng.shuffle(sigma)
        # Each unit keeps its own places in the table. Its rows need not stand next to each other, and values laid down
        # unit after unit would meet the x of other rows. The p value would then come out too small.
        trial = list(ys)
        for recip, donor in zip(keys, sigma, strict=True):
            src = [ys[j] for j in idx_by[donor]]
            for pos in idx_by[recip]:
                trial[pos] = rng.choice(src)
        r = estimate(xs, trial)
        if r is None:
            # An undefined draw does not count, but it keeps its place in the list, so that the lists stay aligned.
            if null_out is not None:
                null_out.append(math.nan)
            continue
        if null_out is not None:
            null_out.append(abs(r - centre))
        done += 1
        # A tie counts as at least as far, also one that rounding has moved a little.
        if as_extreme(r, obs, centre):
            hits += 1
    if done < n_perm // 2:
        return None
    # The data themselves count as one more draw. That is why the p value is never 0.
    return ((hits + 1) / (done + 1), 1.0 / (done + 1))


# Many claims at once. When twenty claims without any effect are tested at 0.05 each, at least one of them passes in
# about two cases out of three. Claims can therefore be put into a family with `family = "<name>"`, and each member
# gets two p values that are corrected for the size of the family:
#
#   p_holm (Holm 1979, Scand. J. Statist. 6:65-70) needs only the p values and holds however the tests hang together.
#   p_maxT (Westfall and Young 1993, Resampling-Based Multiple Testing, Wiley) uses that the tests go up and down
#   together and corrects less where they do. It needs one shuffle for all claims at once, and what chance does to one
#   claim must not depend on whether another claim is true ("subset pivotality", section 2.8 there).
#
# A family gives its members a verdict of their own beside the verdict of the claim, which it never changes.

#: The two corrections that a family can be judged by. A family that names none is judged by Holm.
FAMILY_METHODS = ("holm", "maxT")


def holm_adjust(ps: list[float | None]) -> list[float | None]:
    """Correct p values for the number of tests, after Holm (1979).

    The smallest p value is multiplied by the number of tests, the next one by one less, and so on. No result is above
    1, and none is below the result for a smaller p value.

    Parameters
    ----------
    ps
        The p values, in any order. None stands for a test that gave none. It still counts as a test, so that a claim
        that turns out to be untestable does not make it easier for the others. This is our choice.

    Returns
    -------
    list
        The corrected p values in the same order, with None where there was none.

    Examples
    --------
    >>> holm_adjust([0.01, 0.04, 0.03, 0.005])
    [0.03, 0.06, 0.06, 0.02]
    >>> holm_adjust([0.01, None])
    [0.02, None]
    """
    m = len(ps)
    order = sorted(range(m), key=lambda i: (1.0 if ps[i] is None else ps[i], i))
    out: list[float | None] = [None] * m
    running = 0.0
    for rank, i in enumerate(order):
        p = ps[i]
        if p is None:
            continue
        running = max(running, min(1.0, (m - rank) * p))
        out[i] = running
    return out


def maxT_adjust(observed: list[float], nulls: list[list[float]]) -> tuple[list[float], int]:
    """Correct the p values of claims that were shuffled together, after Westfall and Young (1993).

    In each draw only the claim that chance carries furthest from its null counts. The corrected p value of a claim is
    how often that one gets at least as far as the claim does with the real data. A claim on its own keeps its p value.

    Parameters
    ----------
    observed
        How far the statistic of each claim is from its null.
    nulls
        For each claim the same distance in every draw, as `permutation_p` puts it into `null_out`. Each draw has to be
        the same shuffle for all claims.

    Returns
    -------
    (list, int)
        The corrected p values, and how many draws counted. A draw counts when every claim is defined in it.

    Examples
    --------
    >>> maxT_adjust([0.6, 0.25], [[0.5, 0.9, 0.1, 0.7], [0.2, float("nan"), 0.2, 0.3]])
    ([0.5, 0.75], 3)
    """
    n_draws = min(len(v) for v in nulls)
    maxima = []
    for d in range(n_draws):
        col = [v[d] for v in nulls]
        # NaN, which marks an undefined statistic, is the only number that is not equal to itself.
        if any(c != c for c in col):
            continue
        maxima.append(max(col))
    maxima.sort()
    n = len(maxima)
    # As in `permutation_p`, a tie counts and the data themselves are one more draw.
    return [(1 + n - bisect.bisect_left(maxima, t - PERMUTATION_TIE_TOL)) / (n + 1) for t in observed], n


def _predicted_side(rel: dict, null: float) -> int | None:
    """Which side of `null` a claim predicts: 1 above, -1 below, 0 for the null itself, None when it names no side.

    A row prints the null with six decimals and people copy it from there, so a claimed 0.333333 means the null when
    that is 1/3.
    """

    def exact(v: float) -> float:
        return null if v == round(null, 6) else v

    rng = rel.get("claimed_range")
    if rng is not None:
        lo, hi = map(exact, rng)
        if lo == hi == null:
            return 0
        # A range that starts at the null still names a side: [0.5, 1.0] for a sign test says "more than half".
        if lo >= null:
            return 1
        if hi <= null:
            return -1
        return None
    c = rel.get("claimed")
    if c is None:
        return None
    c = exact(c)
    return 0 if c == null else (1 if c > null else -1)


def _p_within_blocks(rows: list[dict], ps: list[float | None]) -> tuple[list[float | None], list[int], list[int], int]:
    """The maxT p values of a family, corrected block by block.

    maxT needs claims that got the same shuffles, so the members are sorted into blocks that did. The result holds, for
    each member, the p value within its block, the size of the block and the draws that counted in it. Last comes the
    number of blocks.
    """
    # `_judge` left on each row, as `_null`, what this takes: what the shuffles depend on, the distance from the null
    # in each draw, and that of the data.
    blocks: dict[tuple, list[int]] = {}
    for k, r in enumerate(rows):
        nul = r.get("_null")
        if nul is not None and ps[k] is not None:
            blocks.setdefault(nul[0], []).append(k)
    p_within: list[float | None] = [None] * len(rows)
    block_size = [0] * len(rows)
    block_draws = [0] * len(rows)
    for ks in blocks.values():
        adj, n_counted = maxT_adjust([rows[k]["_null"][2] for k in ks], [rows[k]["_null"][1] for k in ks])
        for k, a in zip(ks, adj, strict=True):
            p_within[k], block_size[k], block_draws[k] = a, len(ks), n_counted
    # A member without shuffles, such as a sign test, is a block of its own.
    n_blocks = len(blocks) + block_size.count(0)
    return p_within, block_size, block_draws, n_blocks


def _distinct(values: Iterable[Any]) -> list[Any]:
    """The different values, without None. Not as a set, because `[0.05]` is a mistake to report and fits in none."""
    found: list[Any] = []
    for v in values:
        if v is not None and v not in found:
            found.append(v)
    return found


def _family_rule(name: str, rels: list[dict]) -> tuple[Any, str, str | None]:
    """The alpha and the method that a family is judged by, and what is wrong with them, if anything.

    The members `rels` have to agree on both. If they do not, that is what each family verdict says.
    """
    alphas = _distinct(rel.get("claimed_family_alpha") for rel in rels)
    methods = _distinct(rel.get("family_method") for rel in rels)
    alpha = alphas[0] if len(alphas) == 1 else None
    method = str(methods[0]) if len(methods) == 1 else "holm"
    problem = None
    if len(alphas) > 1:
        problem = (
            f"members of family {name!r} declare different claimed_family_alpha values {sorted(alphas, key=repr)}"
        )
    elif len(methods) > 1:
        problem = f"members of family {name!r} declare different family_method values {sorted(methods, key=repr)}"
    elif alpha is not None and (isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1):
        problem = f"claimed_family_alpha = {alpha!r} is not a number between 0 and 1"
    elif method not in FAMILY_METHODS:
        problem = f"family_method = {method!r} is not one of {', '.join(FAMILY_METHODS)}"
    return alpha, method, problem


def family_adjust(out: list[dict], rels: list[dict]) -> dict:
    """Give each member of a family its corrected p values and its family verdict.

    The rows are changed in place. A claim that is in no family is left alone, and no claim's own verdict changes.

    Parameters
    ----------
    out
        The row of each claim, with its verdict already on it.
    rels
        The claims as declared, in the same order.

    Returns
    -------
    dict
        A summary for each family, by its name.
    """
    # The members of each family, by their place in the two lists.
    fams: dict[str, list[int]] = {}
    for i, rel in enumerate(rels):
        if isinstance(rel.get("family"), str) and rel["family"]:
            fams.setdefault(rel["family"], []).append(i)
    summary: dict[str, dict] = {}
    for name, idx in fams.items():
        rows = [out[i] for i in idx]
        m = len(idx)
        ps = [r.get("p_value") if isinstance(r.get("p_value"), (int, float)) else None for r in rows]
        holm = holm_adjust(ps)
        # When the members were not all shuffled together, the p value from a block is multiplied below by the number
        # of blocks (Bonferroni). This is our choice. It keeps the chance of a false find in the family at or below
        # alpha.
        p_within, block_size, block_draws, n_blocks = _p_within_blocks(rows, ps)
        alpha, method, problem = _family_rule(name, [rels[i] for i in idx])
        n_tested = sum(p is not None for p in ps)

        # Write the results on the row of every member, and count the nulls that are rejected.
        n_rejected = 0
        for k, r in enumerate(rows):
            pw, ph = p_within[k], holm[k]
            pm = None if pw is None else min(1.0, pw * n_blocks)
            r["family"] = name
            r["family_size"] = m
            r["family_n_tested"] = n_tested
            r["p_holm"] = None if ph is None else round(ph, 6)
            r["p_maxT"] = None if pm is None else round(pm, 6)
            r["p_maxT_within_block"] = None if pw is None else round(pw, 6)
            r["maxT_block_size"] = block_size[k]
            r["maxT_n_blocks"] = n_blocks
            r["maxT_draws"] = block_draws[k]
            r["family_method"] = method
            r["claimed_family_alpha"] = alpha
            if ps[k] is not None and p_within[k] is None:
                r["p_maxT_note"] = (
                    "no permutation null for this claim's p (maxT needs one), so only Holm applies to it"
                )
            fv, fwhy = _family_verdict(rels[idx[k]], r, name, m, n_tested, alpha, method, problem, holm[k], pm)
            r["family_verdict"], r["family_why"] = fv, fwhy
            p_adj = holm[k] if method == "holm" else pm
            if problem is None and alpha is not None and m >= 2 and p_adj is not None and p_adj <= alpha:
                n_rejected += 1
        summary[name] = {
            "family_size": m,
            "n_tested": n_tested,
            "maxT_n_blocks": n_blocks,
            "family_method": method,
            "claimed_family_alpha": alpha,
            "n_null_rejected": n_rejected if alpha is not None and problem is None else None,
            "members": [r["id"] or f"{r['x']} ~ {r['y']}" for r in rows],
            "problem": problem,
        }
    return summary


def _family_verdict(
    rel: dict,
    row: dict,
    name: str,
    m: int,
    n_tested: int,
    alpha: Any,
    method: str,
    problem: str | None,
    p_holm: float | None,
    p_maxT: float | None,
) -> tuple[str, str]:
    """The family verdict of one member and the reason for it: does the claim still hold after the correction?

    If the null of "no effect" is rejected on the side that the claim predicts, the claim agrees. If it is rejected on
    the other side, or if the claim is the null itself, the claim is refuted. If it is not rejected the answer is
    `unverifiable` and never `agrees`, because not finding an effect does not show that there is none. A claim that
    names no side is `unverifiable` too. The papers give the p values. This way to read them is ours.
    """
    if problem:
        return UNVERIFIABLE, problem
    if m < 2:
        return (
            UNVERIFIABLE,
            f"family {name!r} has one member, so there is no multiplicity to adjust for and no family verdict",
        )
    if n_tested == 0:
        return UNVERIFIABLE, f"no member of family {name!r} has a p value, so nothing in it can be adjusted"
    if alpha is None:
        return (
            UNVERIFIABLE,
            "no claimed_family_alpha is declared, so the adjusted p values are reported and no family verdict is made",
        )
    p_adj = p_holm if method == "holm" else p_maxT
    if p_adj is None:
        why = (
            "this claim has no p value"
            if p_holm is None
            else 'this claim has no permutation null, so it has no maxT p (family_method = "holm" would adjudicate it)'
        )
        return UNVERIFIABLE, why
    tag = f"{method} p = {p_adj:.4g} over a family of {m} at family-wise alpha {alpha}"
    if p_adj > alpha:
        return UNVERIFIABLE, f"{tag}: the null of no association is not rejected, which does not show that it holds"
    # The null that the p value was measured from is on the row, unrounded.
    null = row["null_value"]
    est = row.get("estimate")
    side = _predicted_side(rel, null)
    seen = 0 if not isinstance(est, (int, float)) or est == null else (1 if est > null else -1)
    if side is None:
        return UNVERIFIABLE, f"{tag}: the null is rejected, but the claim does not predict a side of {null:g}"
    if side == 0:
        return REFUTED, f"{tag}: the null of no association, which this claim predicts, is rejected"
    if seen == side:
        return AGREES, f"{tag}: the null is rejected, on the side of {null:g} the claim predicts"
    return REFUTED, f"{tag}: the null is rejected, on the other side of {null:g} from the one the claim predicts"


def units_with(pairs: Sequence[Any], clusters: list[str] | None, counts: Callable[[Any], bool]) -> int:
    """How many independent units have a pair for which `counts` is true.

    Without `clusters` every pair is a unit. A unit can have rows in both classes, and then it counts in both.
    """
    ids: Sequence[object] = clusters if clusters is not None else range(len(pairs))
    return len({c for p, c in zip(pairs, ids, strict=True) if counts(p)})


def bootstrap_ci(
    pairs: list[tuple[float, float]],
    clusters: list[str] | None,
    level: float = 0.95,
    estimate: Callable[..., float | None] = pearson,
) -> tuple[float, float, int] | None:
    """The interval of a statistic: which values it could have had with other units of the same kind.

    This is the percentile bootstrap. Draw as many units as there are, at random, so that some come twice and some not
    at all. Compute the statistic on all their rows, and repeat that `N_BOOT` times. The middle 95% of the results is
    the interval. Units are drawn whole because the rows of one unit are not independent: drawing single rows would
    make the interval too narrow. With few units it is a bit too narrow all the same (docs/REFERENCE.md says how much).

    Parameters
    ----------
    pairs
        One (x, y) for each row.
    clusters
        The unit of each row. None makes every row a unit of its own.
    level
        Which share of the results the interval holds.
    estimate
        (xs, ys) -> the statistic, or None where it is undefined.

    Returns
    -------
    (lo, hi, n_units) or None
        The two ends, and how many units there were to draw from. None with fewer than 3 units, or when the statistic
        is undefined in more than half of the resamples.

    Examples
    --------
    >>> pairs = [(x, 2 * x + x % 3) for x in range(20)]
    >>> lo, hi, n_units = bootstrap_ci(pairs, None)
    >>> 0.9 < lo < hi <= 1.0, n_units
    (True, 20)
    """
    # The seed is fixed, so the same data always give the same interval.
    rng = random.Random(SEED)
    # The rows of each unit.
    if clusters is None:
        groups = [[p] for p in pairs]
    else:
        by: dict[str, list[tuple[float, float]]] = {}
        for p, c in zip(pairs, clusters, strict=True):
            by.setdefault(c, []).append(p)
        groups = list(by.values())
    if len(groups) < 3:
        return None
    stats = []
    for _ in range(N_BOOT):
        drawn: list[tuple[float, float]] = []
        for _ in range(len(groups)):
            drawn.extend(rng.choice(groups))
        r = estimate([p[0] for p in drawn], [p[1] for p in drawn])
        if r is not None:
            stats.append(r)
    if len(stats) < N_BOOT // 2:
        return None
    stats.sort()
    # Cut the same share off both ends.
    a = (1 - level) / 2
    return (stats[int(a * len(stats))], stats[min(int((1 - a) * len(stats)), len(stats) - 1)], len(groups))


def _ref(text: str, only: str | None) -> tuple[str, str]:
    """Split `dataset.column` into its two names.

    A column alone is enough when the project has one dataset, `only`. With several, nothing says which one is meant,
    and that is an error and not a guess.
    """
    if "." in text:
        did, _, col = text.partition(".")
        return did, col
    if only is None:
        raise DatasetError(
            f"{text!r} does not say which dataset it is in. With more than one "
            f"dataset a bare column name is ambiguous; write `dataset.column`."
        )
    return only, text


def _is_num(val: Any) -> TypeGuard[int | float]:
    """Whether the value is a number. Python counts True and False as numbers too, but here they are not."""
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _usable(v: Any) -> float | None:
    """`v` as a number, or None when it is empty, unreadable, infinite or NaN."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f or abs(f) == float("inf") else f


def columns_of(rows: Iterable[dict]) -> set[str]:
    """The names of all columns of a table.

    The first row does not have them all: a dataset may list several files with different headers.
    """
    names: set[str] = set()
    return names.union(*rows)


def joined_rows(pairs: Iterable[tuple[dict, dict]], unit: str | None) -> list[dict]:
    """Make one row out of each pair of rows that a join has matched.

    Where both tables have a column, the value of the left one stays. Only a unit label that is blank there comes from
    the right one.
    """
    return [
        {**right, **left} | ({unit: right[unit]} if unit and unit in right and not unit_label(left, unit) else {})
        for left, right in pairs
    ]


def join_collision(shared: set[str], key: str, y: str, baseline: str | None = None) -> tuple[str, str] | None:
    """Find the column of a claim that a join would hide, as (claim key, column), or None.

    A joined row keeps one value under a name, the one of the left table. `calc.dG ~ exp.dG` would therefore compare
    calc.dG with itself. So `y` and `baseline` must not be columns of both tables. The join key may, because it is
    equal in both.
    """
    return next(((k, c) for k, c in (("y", y), ("baseline", baseline)) if c and c != key and c in shared), None)


def join_collision_message(column: str, left: str, right: str) -> str:
    """What to tell the user about a column that `join_collision` has found."""
    return (
        f"{column!r} is a column of {left} as well as of {right}, and a joined row keeps one value under a name, the "
        f"one from {left}, so {right}.{column} cannot be read. Rename one of the two in the rule that writes its table"
    )


def _paired(
    rows: list[dict], x: str, y: str, unit: str | None, second: str | None = None, kept: list[int] | None = None
) -> tuple[list, list[str] | None, int]:
    """The pair (x, y) of every row that has both, the unit of each pair, and how many rows were left out.

    A row counts as a whole or not at all, because x of one row beside y of another says nothing. With `second`, the
    third column of a paired difference, a pair is (x, (y, second)). Whatever resamples the pairs does not look inside
    them, so the two scores of a row always stay together. `kept` receives the index of every row that is used, which
    is how `family_adjust` knows that two claims use the same rows.
    """
    pairs, clusters, dropped = [], [], 0
    for i, r in enumerate(rows):
        if x not in r or y not in r or (second is not None and second not in r):
            dropped += 1
            continue
        a, b = _usable(r[x]), _usable(r[y])
        c = _usable(r[second]) if second is not None else 0.0
        if a is None or b is None or c is None:
            dropped += 1
            continue
        pairs.append((a, b) if second is None else (a, (b, c)))
        if kept is not None:
            kept.append(i)
        if unit:
            clusters.append(unit_label(r, unit))
    return pairs, (clusters if unit else None), dropped


# From the interval to the verdict. The interval holds the values that the data leave open.
#
# A claimed number outside it is refuted, however wide the interval is. A claimed number inside it agrees only when the
# interval is narrow enough to rule something out. An interval of [-0.3, 0.9] for a correlation holds -0.2 and 0.8, two
# claims that contradict each other, so it cannot confirm either. That is `unverifiable`, and it is never a pass.
#
# Too wide means wider than the `max_ci_width` of the claim or, when there is none, than `default_width_limit`. A
# number in the user's own unit has no default, so such a claim agrees at any width and `claimcheck.scrutiny` warns.
#
# A claimed range agrees when the whole interval lies inside it, is refuted when the whole interval lies outside, and
# is `unverifiable` when the interval crosses one of its ends. It needs no limit, because an interval that is too wide
# to say anything does not fit into a range that says something.
#
# From here on `rel` is a claim as context.toml declares it, `row` is what claims.json will say about it, and
# `verdict(word, why)` gives the finished row.


def _hidden_gap(gap: float, bigger: str, smaller: str) -> float | None:
    """How far outside a claim is, when the printed numbers hide it. None when they show it.

    A verdict is decided on unrounded numbers and printed with rounded ones. A true refutation can therefore read
    "claimed 1.0 lies OUTSIDE [1.000, 1.000]". `gap` is the unrounded distance. `bigger` and `smaller` are the two
    numbers as printed, in the order that should show it.
    """
    if not (gap > 0) or not math.isfinite(gap):
        return None
    try:
        if float(bigger) > float(smaller):
            return None  # the printed line already shows it
    except ValueError:
        return None
    return gap


def _margin_text(gap: float, claimed: float, estimate: float | None = None) -> str:
    """The sentence that says how far outside a claim is, for when the printed numbers hide it.

    A correlation of exactly 1 or -1 may be claimed with a small allowance, `KNOWN_ANSWER_TOL`. Then the sentence also
    says how far the claim is from the estimate, because the allowance is about that distance and not about the
    interval. `estimate` is None where there is no allowance.
    """
    text = (
        f" The printed numbers are rounded and this refutation is real: the claimed value is "
        f"{gap:.3g} outside the nearer bound at full precision."
    )
    if estimate is not None and abs(claimed) == 1.0:
        off = abs(claimed - estimate)
        text += (
            f" A known answer of {claimed:g} is allowed {KNOWN_ANSWER_TOL:.0e} for the agreement of two "
            f"independent computations at numerical precision, measured against the estimate; "
            f"|{claimed:g} - r| = {off:.3g}, which is {off / KNOWN_ANSWER_TOL:.3g} times that allowance."
        )
    return text


def _range_verdict(
    rng: Any,
    lo: float,
    hi: float,
    where: str,
    verdict: Callable[..., dict],
    printed: tuple[str, str] | None = None,
) -> dict:
    """The verdict on a `claimed_range`: is the interval [lo, hi] inside it, outside it or across one of its ends?

    `where` is the sentence about the interval, and `printed` are its two ends as that sentence prints them.
    """
    a, b = float(rng[0]), float(rng[1])
    text = f"[{a:g}, {b:g}]"
    if a <= lo and hi <= b:
        return verdict(AGREES, f"{where} lies within the claimed range {text}")
    if hi < a or lo > b:
        # Between the range and the interval there is a gap. Say how large it is when the printed numbers hide it.
        gap, bigger, smaller = (
            (a - hi, f"{a:g}", (printed or ("", ""))[1]) if hi < a else (lo - b, (printed or ("", ""))[0], f"{b:g}")
        )
        hidden = _hidden_gap(gap, bigger, smaller) if printed else None
        tail = (
            ""
            if hidden is None
            else f" The printed numbers are rounded and this refutation is real: the interval lies "
            f"{hidden:.3g} outside the nearer bound of the range at full precision."
        )
        return verdict(REFUTED, f"{where} lies OUTSIDE the claimed range {text}{tail}")
    # Across an end of the range the data do not say on which side the value is.
    return verdict(
        UNVERIFIABLE,
        f"{where} straddles a bound of the claimed range {text}; the data cannot tell which side the value is on",
    )


def _claimed_refusal(rel: dict, verdict: Callable[..., dict]) -> dict | None:
    """The refusal of a claim whose `claimed`, `claimed_range` or `max_ci_width` cannot be used, else None."""
    claimed, rng, limit = rel.get("claimed"), rel.get("claimed_range"), rel.get("max_ci_width")
    if claimed is not None and not (_is_num(claimed) and math.isfinite(claimed)):
        return _mistake(
            verdict,
            "claimed",
            f"claimed = {claimed!r} is not a finite number (use `claimed_range = [lo, hi]` for an interval)",
        )
    if claimed is not None and rng is not None:
        return _mistake(verdict, "claimed_range", "the claim has both `claimed` and `claimed_range`. Keep only one")
    # An open side is -inf or inf, because TOML has no null. NaN is refused here: every comparison with it is false, so
    # the claim would end as if the interval crossed an end of the range.
    if rng is not None and not (
        isinstance(rng, list) and len(rng) == 2 and all(map(_is_num, rng)) and rng[0] <= rng[1]
    ):
        why = f"claimed_range {rng!r} is not [lo, hi] with -inf or inf for an open side"
        return _mistake(verdict, "claimed_range", why)
    if limit is not None and not (_is_num(limit) and limit >= 0):
        return _mistake(verdict, "max_ci_width", f"max_ci_width = {limit!r} is not a non-negative number")
    return None


def _value_verdict(
    rel: dict,
    row: dict,
    v: float,
    lo: float,
    hi: float,
    n_eff: int,
    unit: str | None,
    verdict: Callable[..., dict],
    count: str = "",
    where: str | None = None,
) -> dict:
    """The verdict on a claim about one number, such as a mean or a share, from its interval [lo, hi].

    `count` is a remark for the usual sentence about the interval. A method that makes its own interval gives the whole
    sentence as `where`. A value has no R squared and mostly no p value. If there is a p value on the row already, such
    as the exact one of a sign test, it stays.
    """
    row["r_squared"] = None
    row.setdefault("p_value", None)
    row.setdefault("p_method", "not applicable to a value claim")
    where = (
        where
        or f"the 95% CI [{lo:.4g}, {hi:.4g}] for {rel['method']} = {v:.4g}{count}, "
        f"resampling {n_eff} {unit or 'row'}(s)"
    )
    # The two ends as `where` prints them.
    shown = (f"{lo:.4g}", f"{hi:.4g}")
    if rel.get("claimed_range") is not None:
        return _range_verdict(rel["claimed_range"], lo, hi, where, verdict, printed=shown)
    claimed = rel.get("claimed")
    if claimed is None:
        return verdict(UNVERIFIABLE, "a value claim states neither `claimed` nor `claimed_range`")
    # How wide the interval may be. The claim says it, or else there may be a default for the method.
    declared = "max_ci_width" in rel
    limit = rel["max_ci_width"] if declared else default_width_limit(rel["method"])
    # The limit that was used. None says that there was none, and `claimcheck.scrutiny` looks for that.
    row["max_ci_width"] = limit
    if not (lo <= claimed <= hi):
        # Refuted, at any width. Say how far outside when the printed numbers hide it.
        gap, bigger, smaller = (
            (claimed - hi, f"{claimed:g}", shown[1]) if claimed > hi else (lo - claimed, shown[0], f"{claimed:g}")
        )
        hidden = _hidden_gap(gap, bigger, smaller)
        tail = "" if hidden is None else _margin_text(hidden, float(claimed))
        return verdict(REFUTED, f"claimed {claimed} lies OUTSIDE {where}{tail}")
    # Inside, but too wide to rule much out. The tiny allowance is for a share, whose ends are fractions: to a computer
    # 0.8 - 0.2 is 0.6000000000000001, which is not wider than 0.6.
    if limit is not None and hi - lo > limit * (1 + 1e-9):
        whose = (
            f"wider than the claim's max_ci_width {limit}"
            if declared
            else f"{hi - lo:.4g} wide, over the {limit:g} that is half of what {rel['method']} can span, so it holds "
            f"claims that contradict each other. The data cannot tell, which is not the same as the claim holding; "
            f"max_ci_width sets another limit"
        )
        return verdict(UNVERIFIABLE, f"claimed {claimed} lies within {where}, but the interval is {whose}")
    allowed = f"; that is {hi - lo:.4g} wide, and the claim allows {limit:g}" if declared else ""
    return verdict(AGREES, f"claimed {claimed} lies within {where}{allowed}")


def declared_unit(rel: dict, x_spec: dict, y_spec: dict) -> str | None:
    """The column that says which rows belong to the same independent unit, or None.

    A claim can name it itself. Otherwise it is the one of the dataset of x, or else the one of the dataset of y,
    because a joined row has the columns of both. A `stratified_dF` joins nothing, and its y has a unit of its own.
    """
    own = rel.get("resampling_unit") or x_spec.get("resampling_unit")
    return own or (None if rel.get("method") in STRATIFIED_METHODS else y_spec.get("resampling_unit"))


def _correlation_verdict(
    rel: dict, row: dict, r: float, lo: float, hi: float, unit: str | None, verdict: Callable[..., dict]
) -> dict:
    """The verdict on a claim about two columns, from its interval [lo, hi]. `_value_verdict` does this for one number.

    What is different here is a claim of exactly 1 or -1. It says that two computations give the same answer, and those
    seldom agree to the last digit, so it gets a small allowance (`KNOWN_ANSWER_TOL`).
    """
    m, width = METHODS[rel["method"]], hi - lo
    # A difference of errors has the unit of the column. Three decimals of it could all be zeros, so it has a format of
    # its own.
    est_label, fmt = m.difference.shown_as if m.difference else ("r", ".3f")
    where = (
        f"the 95% CI [{lo:{fmt}}, {hi:{fmt}}] for {est_label} = {r:{fmt}}, "
        f"resampling {row['n_units']} {unit or 'row'}(s)"
    )
    # The two ends as `where` prints them.
    shown = (f"{lo:{fmt}}", f"{hi:{fmt}}")
    if rel.get("claimed_range") is not None:
        return _range_verdict(rel["claimed_range"], lo, hi, where, verdict, printed=shown)
    raw_claimed = rel.get("claimed")
    if raw_claimed is None:
        return verdict(UNVERIFIABLE, "a correlation claim states neither `claimed` nor `claimed_range`")
    # How wide the interval may be. The claim says it, or else there may be a default for the method.
    limit = rel["max_ci_width"] if "max_ci_width" in rel else default_width_limit(rel["method"])
    # The limit that was used. None says that there was none, and `claimcheck.scrutiny` looks for that.
    row["max_ci_width"] = limit
    inside = lo <= raw_claimed <= hi
    # A claim of exactly 1 or -1 also counts as inside when the estimate is as good as equal to it.
    known = not inside and abs(raw_claimed) == 1.0 and abs(raw_claimed - r) <= KNOWN_ANSWER_TOL
    inside = inside or known
    if known:
        where += (
            f"; |r - {raw_claimed}| = {abs(raw_claimed - r):.1e}, within the "
            f"{KNOWN_ANSWER_TOL:.0e} allowed a known answer at numerical precision"
        )
    if not inside:
        # Refuted, at any width. Say how far outside when the printed numbers hide it.
        claimed = float(raw_claimed)
        gap, bigger, smaller = (
            (claimed - hi, f"{claimed:g}", shown[1]) if claimed > hi else (lo - claimed, shown[0], f"{claimed:g}")
        )
        hidden = _hidden_gap(gap, bigger, smaller)
        tail = "" if hidden is None else _margin_text(hidden, claimed, estimate=r)
        return verdict(REFUTED, f"claimed {raw_claimed} lies OUTSIDE {where}{tail}")
    elif limit is not None and width > limit:
        return verdict(
            UNVERIFIABLE,
            f"claimed {raw_claimed} lies within {where} — but that "
            f"interval is {width:{fmt}} wide, over the {limit} at which it "
            f"stops discriminating. The data cannot tell, which is not the "
            f"same as the claim holding",
        )
    else:
        allowed = f"; that is {width:{fmt}} wide, and the claim allows {limit:g}" if "max_ci_width" in rel else ""
        return verdict(AGREES, f"claimed {raw_claimed} lies within {where}{allowed}")


def _judge(
    rel: dict,
    row: dict,
    r: float,
    estimate: Callable,
    pairs: list,
    clusters: list[str] | None,
    kept: list[int],
    unit: str | None,
    verdict: Callable[..., dict],
    count: str = "",
) -> dict:
    """From the estimate `r` to the verdict: the interval and, for a correlation, R squared and the p value.

    `pairs` are the numbers behind the estimate, `clusters` their units and `kept` the rows they come from.
    """
    m, u = METHODS[rel["method"]], unit or "row"
    row["estimate"] = stored(r, rel["method"])
    n_eff = row["n_units"] = len(set(clusters)) if clusters is not None else len(pairs)
    # Are there enough units in each class, or in the denominator of a share? Resamples of a few units keep drawing the
    # same ones, and the interval would come out too narrow, so then there is none. `too_few` says why.
    too_few = ""
    if (
        rel["method"] in TWO_CLASS_METHODS
        and min(row["n_units_group_1"], row["n_units_group_0"]) < MIN_UNITS_PER_CLASS
    ):
        too_few = (
            f"{rel['method']} compares two classes, of {row['n_units_group_1']} {u}(s) with x = 1 and "
            f"{row['n_units_group_0']} with x = 0. Each needs at least {MIN_UNITS_PER_CLASS} independent units: with "
            f"fewer, the interval would leave out the spread of that class"
        )
    elif rel["method"] in DENOMINATORS and row["n_units_denominator"] < MIN_UNITS_PER_CLASS:
        too_few = (
            f"{rel['method']} = {r:.4g} is a share of {row['n_units_denominator']} of the {n_eff} {u}(s), those "
            f"{DENOMINATORS[rel['method']][1]}, and needs at least {MIN_UNITS_PER_CLASS} of them: with fewer, all "
            f"giving the same answer is likely whatever the share is"
        )
    # A value ends here. A correlation goes on, because its p value has no such minimum.
    if too_few and m.kind == "value":
        return verdict(UNVERIFIABLE, too_few)
    if not too_few:
        ci = bootstrap_ci(pairs, clusters, estimate=estimate)
        # Without an interval there is nothing to compare the claim with.
        if ci is None:
            return verdict(
                UNVERIFIABLE,
                (
                    f"fewer than 3 independent units to resample{f' over {unit}' if unit else ''}"
                    if n_eff < 3
                    else f"{rel['method']} is undefined in more than half of the {N_BOOT} resamples of {n_eff} "
                    f"{u}(s), because a few of them carry all of the variation"
                )
                + ", so no interval exists",
            )
        # The interval goes on the row rounded. What is claimed is compared with the unrounded one.
        lo, hi, _ = ci
        width = hi - lo
        row |= {
            "ci_lo": stored(lo, rel["method"]),
            "ci_hi": stored(hi, rel["method"]),
            "ci_level": 0.95,
            "ci_width": stored(width, rel["method"]),
        }
        # For a value the interval is all there is to judge.
        if m.kind == "value":
            if rel["method"] in DENOMINATORS:
                count = (
                    f" (a share of {row['n_units_denominator']} of the {n_eff} {u}(s), "
                    f"those {DENOMINATORS[rel['method']][1]})"
                )
            return _value_verdict(rel, row, r, lo, hi, n_eff, unit, verdict, count=count)
    # R squared is the share of the variance that the relationship explains. It is there because a correlation of 0.3
    # sounds like a third and explains nine percent. A rank method explains the variance of the ranks and not that of
    # the values, so the row says what R squared was computed on.
    row["r_squared"] = round(r * r, 6) if m.r_squared_is_on else None
    row |= {k: v for k, v in (("r_squared_is_on", m.r_squared_is_on), ("r_squared_note", m.r_squared_note)) if v}
    if m.difference:
        row["interval_source"] = m.difference.interval(row, u)
    # What the statistic is when there is no effect. The p value is measured from there.
    null_centre, skew = m.null, ""
    if rel["method"] == "bedroc":
        # A random order does not score 0 in BEDROC. What it scores goes on the row, to compare the estimate with, and
        # so does the share of the weight that the first 8% of the list has (0.798 at alpha = 20).
        n_pos = sum(1 for p in pairs if p[0] >= 0.5)
        centre = bedroc_random_expectation(n_pos, len(pairs), row["alpha"])
        row |= {
            "n_actives": n_pos,
            "active_fraction": round(n_pos / len(pairs), 6),
            "alpha_times_active_fraction": round(row["alpha"] * n_pos / len(pairs), 6),
            "random_expectation": None if centre is None else round(centre, 6),
            "weight_share_top_8pct": round((1 - math.exp(-row["alpha"] * 0.08)) / (1 - math.exp(-row["alpha"])), 6),
        }
        # Unrounded, unlike the number on the row.
        null_centre = centre if centre is not None else 0.0
        # With few hits a random order scores little more than the worst order there is. A score worse than random is
        # then never far from it, so this p value finds hits at the top and hardly anything else. For an inverted score
        # there is roc_auc.
        skew = (
            f"; distance from the random-ranking expectation {null_centre:.4f}. The floor of BEDROC is only "
            f"that far below it, so where the expectation is small this p detects enrichment and has "
            f"almost no power against a score worse than random"
        )
    # A correlation that has no `null` in METHODS works it out above, as bedroc does.
    assert null_centre is not None
    # Unrounded, because `_family_verdict` asks on which side of it the estimate is.
    row["null_value"] = null_centre
    draws = row.get("n_perm", N_BOOT)
    # maxT needs the distance of every draw (see `family_adjust`). Only `permutation_p` gives them, so a paired
    # difference in a family has Holm alone.
    null: list[float] | None = [] if "family" in row and not m.difference else None
    if m.difference:
        # Here the question is whether the two scores could change places, so the two columns are swapped within a
        # whole unit. Shuffling y against x answers another question. It would move both scores together and cut both
        # loose from x, and so compare them with two scores that say nothing about x.
        swapped, one = pairs, estimate
        # `tie_tol` rounds the values. That has to happen before the swap, which works on ranks.
        if "tie_tol" in row:
            tol, one = row["tie_tol"], m.estimate
            swapped = [
                (
                    float(math.floor(p[0] / tol + 0.5)),
                    (float(math.floor(p[1][0] / tol + 0.5)), float(math.floor(p[1][1] / tol + 0.5))),
                )
                for p in pairs
            ]
        pp = m.difference.swap_p(swapped, clusters, estimate=one, n_perm=draws)
    else:
        pp = permutation_p(pairs, clusters, estimate=estimate, n_perm=draws, centre=null_centre, null_out=null)
    if pp is None:
        row |= {"p_value": None, "p_method": "permutation undefined on these pairs"}
    else:
        p_val, p_floor = pp
        how = (
            m.difference.p_method(row, u, draws)
            if m.difference
            else f"two-sided permutation of {n_eff} {unit}(s), {draws} draws"
            if unit
            else f"two-sided permutation of {n_eff} rows, {draws} draws (NO resampling unit declared, "
            f"so this p assumes the rows are independent)"
        )
        row |= {
            "p_value": round(p_val, 6),
            "p_floor": round(p_floor, 6),
            "p_at_floor": bool(p_val <= p_floor + 1e-12),
            "p_method": how + skew,
        }
        if null is not None:
            # Only for `family_adjust`; `check` takes it off again. First what the shuffles depend on: two claims for
            # which all of it is equal got the same ones. Then the distance from the null in each draw and in the data.
            block = (
                row["x_dataset"],
                row["y_dataset"],
                str(rel.get("join", "")),
                unit or "",
                rel["method"],
                row.get("tie_tol"),
                draws,
                tuple(kept),
                tuple(clusters) if clusters is not None else None,
            )
            row["_null"] = (block, null, abs(r - null_centre))
    if too_few:
        # There is no interval, so the row must not say how it was made.
        row.pop("interval_source", None)
        p_too = (
            "" if row["p_value"] is None else f". Its p = {row['p_value']:.3g} needs no such minimum and is reported"
        )
        return verdict(UNVERIFIABLE, too_few + p_too)
    return _correlation_verdict(rel, row, r, lo, hi, unit, verdict)


def _unusable_cell(rows: list[dict], columns: Iterable[str]) -> str:
    """The first cell of these columns that holds something else than a number, as an example. Else, an empty one."""
    cells = [(c, str(r.get(c) or "").strip()) for r in rows for c in columns if _usable(r.get(c)) is None]
    column, text = max(cells, key=lambda cell: cell[1] != "")
    return f"{column} = {text!r}" if text else f"{column} is empty"


def _by_row(
    rel: dict,
    row: dict,
    rows: list[dict],
    x: str,
    y: str,
    second: str | None,
    unit: str | None,
    verdict: Callable[..., dict],
) -> dict:
    """The usual way from the rows to the verdict: one pair (x, y) for each usable row, one statistic of all pairs."""
    m = METHODS[rel["method"]]
    # The usable rows. `second` is the column `baseline` of a paired difference and None for every other method.
    kept: list[int] = []
    pairs, clusters, dropped = _paired(rows, x, y, unit, second=second, kept=kept)
    # A row without a unit label stops the claim, because leaving it out could hide a failure. A unit column that is
    # empty everywhere gets its own message. It would otherwise look like too few units, as if more data would help.
    refused = no_label_refusal((clusters or []).count(""), len(pairs), unit)
    if refused:
        return verdict(UNVERIFIABLE, refused)
    row |= {"n_rows": len(pairs), "dropped": dropped}
    if dropped:
        # Only for `_name_rows_left_out`, which takes it off again.
        row["_unusable"] = _unusable_cell(rows, [c for c in (x, y, second) if c])
    # What some methods need to know about their pairs before the statistic is computed.
    if rel["method"] == "mean_diff":
        # A 2 or a 0.5 would be in neither group and vanish without a word.
        other = sum(1 for p in pairs if p[0] not in (0.0, 1.0))
        if other:
            return verdict(
                UNVERIFIABLE,
                f"mean_diff needs x = 0 or 1 on every row (the group); {other} row(s) of {x} hold another value",
            )
        row |= {"n_group_1": sum(1 for p in pairs if p[0] == 1.0), "n_group_0": sum(1 for p in pairs if p[0] == 0.0)}
    # `fraction` takes values other than 0 and 1 and reads 0.5 or more as true. The verdict line says how many it had.
    if rel["method"] == "fraction" and (other := sum(1 for p in pairs if p[1] not in (0.0, 1.0))):
        row["n_not_0_or_1"] = other
    # The units behind each class, or behind the denominator of a share. `_judge` asks whether there are enough.
    if rel["method"] in TWO_CLASS_METHODS:
        row |= {
            "n_units_group_1": units_with(pairs, clusters, lambda p: p[0] >= 0.5),
            "n_units_group_0": units_with(pairs, clusters, lambda p: p[0] < 0.5),
        }
    if rel["method"] in DENOMINATORS:
        row |= _confusion_counts([p[0] for p in pairs], [p[1] for p in pairs])
        row["n_units_denominator"] = units_with(pairs, clusters, DENOMINATORS[rel["method"]][0])
    # `tie_tol` and `alpha` are part of the statistic, so the estimate function is made for this claim.
    bound = row.get("tie_tol", row.get("alpha"))
    estimate = m.bind(bound) if m.bind and bound is not None else m.estimate
    r = estimate([p[0] for p in pairs], [p[1] for p in pairs])
    # Undefined is not 0. A column that never changes, for example, has no correlation with anything.
    if r is None:
        detail = f" ({m.difference.undefined.format(x=x, y=y, baseline=second)})" if m.difference else ""
        return verdict(
            UNVERIFIABLE,
            f"{'r' if m.kind == 'correlation' else rel['method']} is undefined on {len(pairs)} "
            f"usable {'pair' if x != y else 'value'}(s){detail}",
        )
    # The two scores go on the row beside their difference.
    if m.difference:
        row |= m.difference.parts(row, [p[0] for p in pairs], [p[1][0] for p in pairs], [p[1][1] for p in pairs])
    return _judge(rel, row, r, estimate, pairs, clusters, kept, unit, verdict)


def _malformed(rel: dict, bad_req: str, root: Path, sets: dict, declared: dict, only: str | None) -> dict:
    """The row of a claim in which `bad_req`, a key that every claim needs, is missing, blank or not a string.

    It has the fields that a row always has, filled with whatever can be read.
    """
    # The dataset and the column of x and y, as far as they are there. A bare column belongs to the one dataset, if
    # there is only one.
    raw_x, raw_y = rel.get("x"), rel.get("y")
    xd = raw_x.partition(".")[0] if isinstance(raw_x, str) and "." in raw_x else (only or "")
    x = (
        raw_x.partition(".")[2]
        if isinstance(raw_x, str) and "." in raw_x
        else (raw_x if isinstance(raw_x, str) else "")
    )
    yd = raw_y.partition(".")[0] if isinstance(raw_y, str) and "." in raw_y else (only or "")
    y = (
        raw_y.partition(".")[2]
        if isinstance(raw_y, str) and "." in raw_y
        else (raw_y if isinstance(raw_y, str) else "")
    )
    unit = declared_unit(rel, sets.get(xd, {}).get("spec", {}), sets.get(yd, {}).get("spec", {}))
    level = canonical_level(rel.get("level")) or sets.get(xd, {}).get("level") or sets.get(yd, {}).get("level")
    return {
        "id": str(rel.get("id", "") or ""),
        "figure": str(rel.get("figure", "") or ""),
        "declared_figure_exists": bool(rel.get("figure") and (root / str(rel["figure"])).is_file()),
        "x": f"{xd}.{x}" if xd and x else str(raw_x or ""),
        "y": f"{yd}.{y}" if yd and y else str(raw_y or ""),
        "x_dataset": xd,
        "y_dataset": yd,
        "cross_dataset": bool(xd and yd and xd != yd),
        "kind": str(rel.get("kind") or ""),
        "method": str(rel.get("method") or ""),
        "claimed": rel.get("claimed"),
        "claimed_range": rel.get("claimed_range"),
        "evidence": rel.get("evidence", {}),
        "x_unit": declared.get((xd, x), {}).get("unit"),
        "y_unit": declared.get((yd, y), {}).get("unit"),
        "resampling_unit": unit,
        "level": level,
        "verdict": UNVERIFIABLE,
        "status": STATUS[UNVERIFIABLE],
        "why": (
            f"relationship is missing required key {bad_req!r}"
            if bad_req not in rel or rel.get(bad_req) is None
            else f"{bad_req} = {rel.get(bad_req)!r} must be a non-empty string"
        ),
        "spec_error": True,
        "spec_error_key": bad_req,
    }


def _read_keys(
    rel: dict, row: dict, m: Method, declared: dict, only: str | None, verdict: Callable[..., dict]
) -> dict | None:
    """Check the keys that not every claim has, and put them on the row.

    The result is the refusal of the first key that is wrong, or None when all are fine. A wrong key is never skipped,
    because the claim would then fall back to a default without a word. `tie_tol`, `baseline` and `p_null` are also
    refused where the method does not read them, because they would look as if they had an effect.
    """
    # `tie_tol`: values are rounded to a multiple of it before they are ranked, so that noise in the last digits does
    # not put them in an order.
    tie_tol = rel.get("tie_tol")
    if tie_tol is not None:
        ok = (
            isinstance(tie_tol, (int, float))
            and not isinstance(tie_tol, bool)
            and math.isfinite(tie_tol)
            and tie_tol > 0
        )
        if "tie_tol" not in m.keys or not ok:
            *others, last = map(repr, TIE_TOL_METHODS)
            return _mistake(
                verdict,
                "tie_tol",
                f"tie_tol = {tie_tol!r} is not accepted: it must be a positive number and applies to methods "
                f"{', '.join(others)} and {last} only (this claim's method is {rel['method']!r})",
            )
        row["tie_tol"] = float(tie_tol)

    # `n_perm`: how many draws the p value gets. `family`: the claims that are corrected together with this one.
    n_perm = rel.get("n_perm")
    if n_perm is not None:
        if isinstance(n_perm, bool) or not isinstance(n_perm, int) or n_perm < 1:
            return _mistake(
                verdict,
                "n_perm",
                f"n_perm = {n_perm!r} is not accepted: it must be a whole number of permutation draws, 1 or more",
            )
        row["n_perm"] = n_perm
    fam = rel.get("family")
    if fam is not None:
        if not isinstance(fam, str) or not fam:
            return _mistake(verdict, "family", f"family = {fam!r} is not accepted: it must be a non-empty name")
        row["family"] = fam

    # `alpha`: how strongly bedroc prefers the top of the list. Its result means nothing without this number, so there
    # is no default. The other methods do not look at the key.
    if "alpha" in m.keys:
        alpha = rel.get("alpha")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
            return _mistake(
                verdict,
                "alpha",
                (
                    f"{rel['method']} needs `alpha = <positive number>` and none is declared"
                    if alpha is None
                    else f"alpha = {alpha!r} is not accepted: {rel['method']} needs a positive finite number"
                )
                + ". There is no default: alpha decides what share of the weight the top of the list carries "
                "(0.798 in the first 8% at alpha = 20), so the claim states it"
                + (
                    ". It is applied identically to both score columns, so one alpha governs the difference"
                    if m.difference
                    else ""
                ),
            )
        row["alpha"] = float(alpha)

    # `baseline`: the column that y is compared with. It has to be in the table of y, because both scores must come
    # from the same rows.
    if m.difference:
        (xd, x), (yd, y) = _ref(rel["x"], only), _ref(rel["y"], only)
        base_ref = rel.get("baseline")
        if not isinstance(base_ref, str) or not base_ref:
            return _mistake(
                verdict,
                "baseline",
                f'{rel["method"]} needs `baseline = "<dataset>.<column>"`, the score column `y` is '
                f"compared against; none is declared. It is the whole claim: without it there is "
                f"{m.difference.one} and nothing to subtract",
            )
        bd, second = _ref(base_ref, only)
        if bd != yd:
            return _mistake(
                verdict,
                "baseline",
                f"baseline {base_ref!r} is in dataset {bd!r} and `y` is in {yd!r}. The two scores must be "
                f"columns of ONE table, written there by the rule that computed them: a paired difference is "
                f"a statement about identical rows, and `join` lines up two datasets, not three",
            )
        if rel["method"] in PAIRED_DIFFERENCE_METHODS and x == y and xd == yd:
            return _mistake(
                verdict,
                "x_or_y",
                f"x and y are both {rel['x']!r}: the label used as its own score is an oracle, so the "
                f"difference would be 1 minus the baseline's {m.difference.one.removeprefix('one ')} and not a "
                f"comparison of two scores. "
                f"Declare the oracle as its own column and name it in `y`",
            )
        row["baseline"] = f"{bd}.{second}"
        row["baseline_unit"] = declared.get((bd, second), {}).get("unit")
    elif rel.get("baseline") is not None:
        return _mistake(
            verdict,
            "baseline",
            f"`baseline` applies to the paired-difference methods "
            f"{', '.join(sorted(PAIRED_DIFFERENCE_METHODS))} only, or the paired "
            f"metric-difference methods {', '.join(sorted(PAIRED_METRIC_DIFFERENCE_METHODS))} "
            f"(this claim's method is {rel['method']!r}), and a key no method reads "
            f"must not look as though it had an effect",
        )

    # `p_null`: the share that the exact p value of a binomial_count is measured against.
    p_null_raw = rel.get("p_null")
    if p_null_raw is not None:
        ok_p = (
            isinstance(p_null_raw, (int, float))
            and not isinstance(p_null_raw, bool)
            and math.isfinite(p_null_raw)
            and 0.0 < float(p_null_raw) < 1.0
        )
        if rel["method"] != "binomial_count" or not ok_p:
            return _mistake(
                verdict,
                "p_null",
                f"p_null = {p_null_raw!r} is not accepted: it must be a finite number strictly in (0, 1) and "
                f"applies to method 'binomial_count' only (this claim's method is {rel['method']!r})",
            )

    return _pooled_keys(rel, row, verdict) if rel["method"] in POOLED_METHODS else None


def _new_row(rel: dict, root: Path, sets: dict, declared: dict, only: str | None) -> dict:
    """The row of a claim before it is judged: what the claim says, and the units of its columns."""
    # The two columns, and the column that says which rows belong to one independent unit.
    xd, x = _ref(rel["x"], only)
    yd, y = _ref(rel["y"], only)
    unit = declared_unit(rel, sets.get(xd, {}).get("spec", {}), sets.get(yd, {}).get("spec", {}))
    # The level says how real the test is, from a toy to a real campaign. Without one of its own, a claim gets the
    # level of its data, and of two datasets the lower one.
    level = canonical_level(rel.get("level"))
    if level is None:
        x_lvl = sets.get(xd, {}).get("level")
        y_lvl = sets.get(yd, {}).get("level")
        if x_lvl and y_lvl:
            level = (
                x_lvl if x_lvl == y_lvl else (x_lvl if LEVEL_RANK.get(x_lvl, 0) <= LEVEL_RANK.get(y_lvl, 0) else y_lvl)
            )
        else:
            level = x_lvl or y_lvl

    return {
        # Needed when the same two columns are claimed twice, for example per row and per unit, to tell the two apart.
        "id": str(rel.get("id", "") or ""),
        # A figure that the claim names itself, and whether it is there. The ones that claimcheck draws come after this
        # step, and `figures/claims/index.json` lists them.
        "figure": str(rel.get("figure", "") or ""),
        "declared_figure_exists": bool(rel.get("figure") and (root / str(rel["figure"])).is_file()),
        "x": f"{xd}.{x}",
        "y": f"{yd}.{y}",
        "x_dataset": xd,
        "y_dataset": yd,
        "cross_dataset": xd != yd,
        "kind": rel["kind"],
        "method": rel["method"],
        "claimed": rel.get("claimed"),
        "claimed_range": rel.get("claimed_range"),
        "evidence": rel.get("evidence", {}),
        "x_unit": declared.get((xd, x), {}).get("unit"),
        "y_unit": declared.get((yd, y), {}).get("unit"),
        "resampling_unit": unit,
        "level": level,
    }


def _column_refusal(
    rel: dict,
    row: dict,
    used: list[tuple[str, str]],
    cols: set[str],
    columns: dict,
    declared: dict,
    verdict: Callable[..., dict],
) -> dict | None:
    """The refusal of a claim with a column that is missing or whose unit does not fit, else None.

    `used` are the columns that the claim compares, as (dataset, column). `columns` has the column names of each
    dataset, and `cols` those of the rows that the claim uses, which after a join are the ones of both tables.
    """
    # Each column has to be in the table that the claim names for it. After a join, a column of the other table could
    # otherwise stand in for a missing one.
    absent = [f"{d}.{c}" if row["cross_dataset"] else c for d, c in used if c not in columns[d]]
    if absent:
        return _mistake(verdict, "x_or_y", f"the data has no column {', '.join(absent)}")
    # Each column needs a declared unit. Without it nobody can compare the result with one of their own.
    undeclared = [c for d, c in used if declared.get((d, c), {}).get("unit") is None]
    if undeclared:
        return verdict(UNVERIFIABLE, _no_unit(undeclared))
    # Dividing one variance by another, or subtracting one error from another, makes sense only within one unit.
    if rel["method"] == "var_share" and row["x_unit"] != row["y_unit"]:
        return verdict(
            UNVERIFIABLE,
            f"var_share divides the variance of y by that of x, so the two must share one declared unit "
            f"(got x {rel['x']!r}: {row['x_unit']!r}, y {rel['y']!r}: {row['y_unit']!r})",
        )
    difference = METHODS[rel["method"]].difference
    if difference and difference.same_unit:
        ux, uy, ub = row.get("x_unit"), row.get("y_unit"), row.get("baseline_unit")
        if len({ux, uy, ub}) != 1:
            return verdict(
                UNVERIFIABLE,
                f"{rel['method']} requires x, y and baseline to share the same declared unit "
                f"(got x {rel['x']!r}: {ux!r}, y {rel['y']!r}: {uy!r}, baseline {row['baseline']!r}: {ub!r})",
            )
    # Without the unit column the rows would count as independent, and the interval would come out too narrow.
    unit = row["resampling_unit"]
    if unit and unit not in cols:
        if rel["method"] in POOLED_METHODS:
            return _mistake(
                verdict,
                "group",
                f"group column {unit!r} is not a column of the data: {rel['method']} pools the replicates within each "
                f"{unit}, so without it there are no groups",
            )
        why = f"resampling unit {unit!r} is not a column of the data. Correct the name in context.toml"
        return _mistake(verdict, "resampling_unit", why)
    return None


def _adjudicate(rel: dict, root: Path, sets: dict, columns: dict, declared: dict, only: str | None) -> dict:
    """The row of one claim: what it says, what the data give, and the verdict.

    The checks go from the claim itself to its data. The first thing that is wrong ends them, and the row says what.
    """
    bad_req = next(
        (k for k in ("x", "y", "kind", "method") if not isinstance(rel.get(k), str) or not str(rel.get(k)).strip()),
        None,
    )
    if bad_req is not None:
        return _malformed(rel, bad_req, root, sets, declared, only)
    row = _new_row(rel, root, sets, declared, only)

    def verdict(v: str, why: str, **extra: Any) -> dict:
        """A copy of the row with its verdict. What a method puts on `row` after this call is lost."""
        return row | {"verdict": v, "why": why, "status": STATUS[v], **extra}

    def no_column(key: str, value: object) -> dict:
        """The refusal of a list or a table where the name of a column belongs."""
        return _mistake(verdict, key, f"{key} = {value!r} is not the name of a column")

    # This is the unit of the claim or of its dataset.
    if isinstance(row["resampling_unit"], (list, dict)):
        return no_column("resampling_unit", row["resampling_unit"])
    # The method that the claim names is the one that runs. An unknown one is an error and never replaced by a default.
    if rel["method"] not in METHODS:
        return _mistake(verdict, "method", f"unknown method {rel['method']!r}. Known: {', '.join(sorted(METHODS))}")
    m = METHODS[rel["method"]]
    if rel["kind"] != m.kind:
        why = f"{rel['method']!r} computes a {m.kind}, but this claim declares kind {rel['kind']!r}"
        return _mistake(verdict, "kind", why)
    # The keys that only some claims have, such as `tie_tol` or `baseline`, and then what is claimed. A mistake there
    # is found before anything is computed, so nobody has seen a result when they correct it.
    refused = _read_keys(rel, row, m, declared, only, verdict) or _claimed_refusal(rel, verdict)
    if refused:
        return refused
    # For a pooled method this is its `group`, which `_read_keys` has put here.
    unit = row["resampling_unit"]
    (xd, x), (yd, y) = _ref(rel["x"], only), _ref(rel["y"], only)
    second = _ref(rel["baseline"], only)[1] if m.difference else None

    # Both datasets have to be declared.
    unknown = [d for d in (xd, yd) if d not in sets]
    if unknown:
        why = f"no dataset with id {', '.join(repr(u) for u in unknown)}. Known: {', '.join(sorted(sets))}"
        return _mistake(verdict, "dataset", why)

    # This method takes x from one table and y from another and never joins them, so it goes its own way from here.
    if rel["method"] in STRATIFIED_METHODS:
        return _stratified(rel, row, sets, columns, declared, verdict)

    # The rows to compute on: one table, or two joined on the column `join`. The report of the join goes on the row.
    # When only 40% of the rows find a partner, the result is about those and not about either file as a whole.
    if xd == yd:
        rows, cols = sets[xd]["rows"], columns[xd]
    else:
        key = rel.get("join")
        if not key:
            return _mistake(
                verdict,
                "join",
                f"{xd} and {yd} are different datasets and no `join` key is "
                f"declared, so their rows cannot be lined up",
            )
        if isinstance(key, (list, dict)):
            return no_column("join", key)
        pairs_rows, jr = join(sets[xd], sets[yd], key)
        row["join"] = jr
        if jr["refused"]:
            if key not in columns[xd] & columns[yd]:
                return _mistake(verdict, "join", jr["refused"])
            return verdict(UNVERIFIABLE, jr["refused"])
        clash = join_collision(columns[xd] & columns[yd], key, y, second)
        if clash:
            return _mistake(verdict, clash[0], join_collision_message(clash[1], xd, yd))
        rows, cols = joined_rows(pairs_rows, unit), columns[xd] | columns[yd]

    # An empty table, or a join without a match, is a fact about the data and no `spec_error` of the claim.
    if not rows:
        return verdict(
            UNVERIFIABLE,
            f"the data has no rows after joining {xd} and {yd}" if xd != yd else f"the data has no rows in {xd}",
        )
    # The columns that are compared: x, y and, for a paired difference, the one that `baseline` names.
    used = [(xd, x), (yd, y)] + ([(yd, second)] if second is not None else [])
    refused = _column_refusal(rel, row, used, cols, columns, declared, verdict)
    if refused:
        return refused

    # Some methods do the rest on their own. All others take one pair of numbers from each row.
    if m.own:
        return m.own(rel, row, rows, x, y, unit, verdict)
    return _by_row(rel, row, rows, x, y, second, unit, verdict)


def _name_rows_left_out(out: list[dict]) -> None:
    """Say in each verdict how many rows were read and not used. It is done here, so that no method can forget it."""
    for r_ in out:
        example = r_.pop("_unusable", None)
        jr = r_.get("join") or {}
        notes = [
            f"{jr[f'n_{side}_unmatched']} of {jr[f'n_{side}']} rows of {jr[side]} have no partner in the join"
            for side in ("left", "right")
            if jr.get(f"n_{side}_unmatched")
        ]
        # An exact count says this in its own sentence.
        if r_.get("dropped") and "dropped as missing" not in r_["why"]:
            notes.append(
                f"{r_['dropped']} of {r_['n_rows'] + r_['dropped']} rows dropped: no usable value"
                + (f", for example {example}" if example else "")
            )
        if r_.get("n_ties_dropped"):
            notes.append(f"{r_['n_ties_dropped']} row(s) left out as ties: exactly 0")
        if r_.get("n_unit_ties_dropped"):
            notes.append(
                f"{r_['n_unit_ties_dropped']} {r_['resampling_unit'] or 'row'}(s) left out as ties: "
                f"as many rows for as against"
            )
        if r_.get("n_not_0_or_1"):
            notes.append(f"{r_['n_not_0_or_1']} value(s) are neither 0 nor 1, and 0.5 or more was read as true")
        if notes:
            r_["why"] = ". ".join([r_["why"].rstrip("."), *notes])


def _tally(rows: list[dict]) -> dict:
    """How many of these claims have each verdict."""
    count = Counter(r["verdict"] for r in rows)
    return {
        "total": len(rows),
        "agrees": count[AGREES],
        "refuted": count[REFUTED],
        "unverifiable": count[UNVERIFIABLE],
    }


def _link_pool_checks(out: list[dict]) -> None:
    """Show the verdict of a `pool_check` claim beside each pooled claim that names it: `pool_check = "<claim id>"`.

    It is shown and nothing more. The interval of the pooled claim alone decides about that claim.
    """
    by_id = {r_["id"]: r_ for r_ in out if r_.get("id")}
    for r_ in out:
        pid = r_.get("pool_check")
        if not pid:
            continue
        target = by_id.get(pid)
        if target is None or target.get("method") != "pool_check":
            r_["pool_check_verdict"] = None
            note = (
                f" Pooling check {pid!r}: no pool_check claim with that id in this context, so no check is shown."
                if target is None
                else f" Pooling check {pid!r}: that claim's method is {target.get('method')!r}, not pool_check, "
                f"so no check is shown."
            )
        else:
            # None for a check with a mistake in it, because it has read nothing.
            same = None if target.get("spec_error") else all(target.get(k) == r_.get(k) for k in ("x", "group"))
            r_["pool_check_verdict"] = target["verdict"]
            r_["pool_check_same_data"] = same
            note = (
                f" Pooling check {pid!r}: {target['verdict'].upper()} ({target['why']})"
                + (" [it reads a different column or group from this claim]" if same is False else "")
                + ". This is reported beside the estimate and does not change its verdict."
            )
        r_["why"] = r_["why"] + note


def check(root: Path | str) -> dict:
    """Recompute every claim of a project and say for each one whether it holds.

    This is the whole way from a claim to its verdict:

    1. Read `context.toml` and load every dataset.
    2. For each claim, look for whatever makes it impossible to test (`_adjudicate`, `_read_keys`). It is
       `unverifiable` then, and the row says why.
    3. Compute the statistic and an interval over the independent units (`_by_row` and `_judge`, `Method.own`, or
       `_stratified`).
    4. Compare what is claimed with the interval (`_value_verdict`, `_correlation_verdict`, `_range_verdict`). A number
       outside it is `refuted`. A number inside it `agrees`, or is `unverifiable` when the interval is too wide to rule
       much out. A claimed range has to hold the whole interval.
    5. Correct the p values of claims that belong to a family (`family_adjust`). This changes no verdict.

    Parameters
    ----------
    root
        The folder of the project, with its `context.toml`.

    Returns
    -------
    dict
        What `main` writes to `results/claims.json`, before it adds the warnings about claims that were changed and
        best-practice checks that failed.
        `relationships` has one row for each claim, in the order of `context.toml`.

    Raises
    ------
    ProjectError
        When `context.toml` or a dataset cannot be used, for example because the project has no name, or because a file
        is not the one whose sha256 is declared.
    """
    # Not at the top of the file, because scrutiny imports this module.
    from claimcheck.scrutiny import scrutinise

    root = Path(root)
    ctx = read_context(root)
    if "name" not in ctx.get("project", {}):
        raise ProjectError(f"{root / 'context.toml'} has no [project] table with a `name`")
    seen = set()
    for rel in ctx.get("relationships", []):
        if name := rel.get("id"):
            if not isinstance(name, str) or name in seen:
                raise ProjectError(f"{root / 'context.toml'}: the id {name!r} is not in quotes, or two claims have it")
            seen.add(name)
        if not isinstance(rel.get("evidence", {}), dict):
            raise ProjectError(
                f"{root / 'context.toml'}: the `evidence` of claim {rel.get('id')!r} is not a table. "
                f'Write evidence = {{ source = "..." }}'
            )

    # All datasets first. A file that was imported by hand and is not the one that was declared stops the run here,
    # before there is any verdict.
    sets = {d["id"]: load_dataset(root, d) for d in ctx.get("datasets", [])}
    columns = {d: columns_of(s["rows"]) for d, s in sets.items()}
    only = next(iter(sets)) if len(sets) == 1 else None
    # The declared variables, by dataset and name.
    declared = {}
    for v in ctx.get("variables", []):
        if "name" not in v:
            raise ProjectError(f"{root / 'context.toml'} has a [[variables]] block without the `name` of its column")
        if "dataset" not in v:
            raise DatasetError(
                f"variable {v.get('name', '?')!r} does not say which dataset it "
                f'belongs to. Add `dataset = "<id>"` to its block; with more '
                f"than one dataset the name alone is ambiguous."
            )
        if v["dataset"] not in sets:
            raise DatasetError(
                f"variable {v['name']!r} names dataset {v['dataset']!r}, which "
                f"is not declared. Known: {', '.join(sorted(sets))}"
            )
        # A blank unit is no unit.
        declared[(v["dataset"], v["name"])] = {
            **v,
            "unit": v.get("unit") if str(v.get("unit") or "").strip() else None,
        }

    # One row for each claim, with its verdict.
    out = [_adjudicate(rel, root, sets, columns, declared, only) for rel in ctx.get("relationships", [])]

    # What a reader should know beside the verdicts. From here on no verdict changes.
    _name_rows_left_out(out)
    _link_pool_checks(out)

    # Families need the p values of all their members, so they come after the claims. `_null` was for them alone.
    rels_all = ctx.get("relationships", [])
    assert len(rels_all) == len(out), "one row per declared relationship"
    families = family_adjust(out, rels_all)
    for r_ in out:
        r_.pop("_null", None)

    # How many claims of each level have each verdict.
    levels = {lvl: _tally(rows) for lvl in LEVELS if (rows := [r for r in out if r.get("level") == lvl])}
    if rows := [r for r in out if not r.get("level")]:
        levels["unspecified"] = _tally(rows)

    # A claim marked `spec_error`, for example because it names a column that is not there, was never tested. Its
    # `unverifiable` looks like that of an experiment that could not tell, so such claims are counted and listed on
    # their own, and the command ends with exit status 1. They get no fourth verdict, because everything that reads
    # verdicts knows three. `claimcheck.validate` finds such claims before this step, but not everybody runs it.
    n_spec = sum(1 for r in out if r.get("spec_error"))
    result = {
        "project": ctx["project"]["name"],
        "n_spec_errors": n_spec,
        "spec_errors": [
            {"id": _label(r), "key": r.get("spec_error_key"), "why": r.get("why")} for r in out if r.get("spec_error")
        ],
        # Which version of this file and which declaration gave these verdicts: the first 16 digits of their sha256.
        "relate_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "context_sha256": hashlib.sha256((root / "context.toml").read_bytes()).hexdigest()[:16],
        "datasets": {
            d: {"origin": s_["origin"], "level": s_.get("level"), "rows": len(s_["rows"]), "digests": s_["digests"]}
            for d, s_ in sets.items()
        },
        "joins": [r["join"] for r in out if "join" in r],
        "rows_read": sum(len(s_["rows"]) for s_ in sets.values()),
        # The claims that name no figure of their own, or one that is not there. That does not mean that they have
        # none, because the rule `check_claims` draws figures after this step.
        "claims_without_a_declared_figure": [_label(r) for r in out if not r.get("declared_figure_exists")],
        "relationships": out,
        "verdicts": dict(Counter(r["verdict"] for r in out)),
        "levels": levels,
        # What makes a claim or its verdict doubtful, for example that it could not have failed. These decide nothing.
        "warnings": scrutinise(out),
        "any_refuted": any(r["verdict"] == REFUTED for r in out),
        # `unverifiable` is no pass, so it is reported up here beside the refuted ones.
        "any_unverifiable": any(r["verdict"] == UNVERIFIABLE for r in out),
    }
    if families:
        result["families"] = families
    return result


def no_verdicts(root: Path) -> FileNotFoundError:
    """The error for a project without `results/claims.json`. It says how a person and how an AI assistant makes it."""
    return FileNotFoundError(
        f"no verdicts file at {root / 'results' / 'claims.json'}. If the data are there, run "
        f"`python -m claimcheck.relate {root}` (an AI assistant: the tool `claimcheck_run_snakemake`)"
    )


def read_verdicts(root: Path) -> dict:
    """Read what `python -m claimcheck.relate` last wrote for a project.

    Parameters
    ----------
    root
        The folder of the project.

    Returns
    -------
    dict
        The content of `results/claims.json`: what `check` returned, and the warnings that `main` added.

    Raises
    ------
    FileNotFoundError
        When the project has no verdicts yet.
    ProjectError
        When the file is damaged.
    """
    path = root / "results" / "claims.json"
    if not path.is_file():
        raise no_verdicts(root)
    return read_json(path)


def _label(row: dict) -> str:
    """What a claim is called in print: its id, or its two columns if it has none."""
    return row["id"] or f"{row['x']} ~ {row['y']}"


def _print_claims(rows: list[dict]) -> None:
    """Print each claim with its verdict, and then R squared and the p value of those that have them."""
    # The verdict with its reason and, if the claim says it, where the claimed number comes from and who read it there.
    mark = {AGREES: "HOLDS  ", REFUTED: "REFUTED", UNVERIFIABLE: "?      "}
    for r in rows:
        lvl_str = f" [{r['level']}]" if r.get("level") else ""
        print(
            f"  {mark[r['verdict']]}{lvl_str} {_label(r)}   claimed "
            f"{r['claimed'] if r.get('claimed_range') is None else r['claimed_range']}  ->  {r['why']}"
        )
        source, reader = r["evidence"].get("source"), r["evidence"].get("extracted_by")
        if source:
            print(f"          {' '.join(str(source).split())}" + (f" [{reader}]" if reader else ""))

    # R squared and the p value of the claims that have them. `p_method` starts with what was done, and the rest of it
    # explains the test. That part is in the file and not printed.
    for r in rows:
        bits = []
        if r.get("r_squared") is not None:
            bits.append(f"r2({r.get('r_squared_is_on', '?')}) = {r['r_squared']:.4f}")
        if r.get("p_value") is not None:
            bits.append(
                f"p = {r['p_value']:.4g}" + (" (the smallest these draws can give)" if r.get("p_at_floor") else "")
            )
        if bits:
            how = re.split(r"[:.] ", r.get("p_method", ""))[0]
            print(f"          {_label(r)}: " + ";  ".join(bits) + f"  [{how}]")


def _print_families(families: dict, rows: list[dict]) -> None:
    """Print each family of claims, and its members with their corrected p values."""
    for name, fam in families.items():
        print(
            f"  family {name!r}: {fam['family_size']} claim(s), {fam['n_tested']} with a p, "
            f"{fam['family_method']} decides"
            + (
                f", alpha {fam['claimed_family_alpha']}: {fam['n_null_rejected']} null(s) rejected"
                if fam["n_null_rejected"] is not None
                else ""
            )
        )
        for r in rows:
            if r.get("family") == name:
                print(
                    f"          {_label(r)}: p_holm = {r['p_holm']}, p_maxT = {r['p_maxT']}  "
                    f"-> family {r['family_verdict']}"
                )


@command
def main(argv: list[str] | None = None) -> int:
    """Check the claims of a project, write `results/claims.json` and print what came of it.

    Parameters
    ----------
    argv
        `[folder] [output file] [--require-figures]`, by default from the command line.

    Returns
    -------
    int
        1 when a row is marked `spec_error`, for example because the claim names a column that is not there, or with
        `--require-figures` when a claim has no figure of its own on disk. 0 otherwise. A refuted claim is a result
        and no error. When the project as a whole cannot be used, `command` prints why and the exit status is 2.
    """
    ap = argparse.ArgumentParser(
        prog="python -m claimcheck.relate",
        description="Recompute every claim of a project, and say which ones hold.",
    )
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="the folder of the project (default: here)")
    ap.add_argument(
        "out", type=Path, nargs="?", help="the file to write (default: results/claims.json in the project)"
    )
    ap.add_argument(
        "--require-figures", action="store_true", help="exit 1 if a claim has no figure of its own on disk"
    )
    # This one also takes an option between the folder and the file.
    a = ap.parse_intermixed_args(argv)
    root, out = a.root, a.out or a.root / "results/claims.json"
    d = check(root)

    # `verdicts.jsonl` keeps what each claim said and what came of it. A claim that was changed after its result was
    # seen gets a warning. A problem with that file must not cost the verdicts.
    from claimcheck import history

    try:
        d["warnings"] += history.changed(root)
        history.record(root, d["relationships"])
    except (OSError, ValueError, KeyError) as e:
        print(f"  WARNING: {history.FILE} cannot be used ({e}), so a change to a judged claim does not show")

    def save() -> None:
        # `default=str` is for a date, which TOML has and JSON has not.
        atomic_write_text(out, json.dumps(d, indent=2, default=str) + "\n")

    save()
    _print_claims(d["relationships"])
    _print_families(d.get("families", {}), d["relationships"])

    # The claims without a figure of their own. Most need none, because claimcheck draws one for every claim.
    missing = d["claims_without_a_declared_figure"] if a.require_figures else []
    if missing:
        print(
            f"  {len(missing)} of {len(d['relationships'])} claim(s) name no `figure` that exists: "
            + ", ".join(missing[:8])
            + ("..." if len(missing) > 8 else "")
        )

    # The checks from the best-practice papers read the files of a simulation, if there are any. A failed one is a
    # warning and changes no verdict. The verdicts are saved by now, so no trouble with these files can cost them, not
    # even a big one that takes all the memory there is.
    practice: list[dict[str, str]] = []
    try:
        from claimcheck.bestpractices.__main__ import failed_checks

        practice, all_asked = failed_checks(root)
        if not all_asked:
            print(
                "  WARNING: there was no time for every best-practice check. "
                f"`python -m claimcheck.bestpractices --root {root}` asks them all"
            )
    # `SystemExit` is for a script of the project that has the name of a module that is imported here. Python would run
    # it, and it can end the program.
    except (Exception, SystemExit) as e:
        print(f"  WARNING: the best-practice checks gave no answer ({type(e).__name__}: {e})")
    if practice:
        d["warnings"] += practice
        save()

    # Warnings come before the counts. Whoever has read the counts has already drawn a conclusion.
    for w in d["warnings"]:
        print(f"  WARNING {w['code']}: {w['claim']}")
        print(f"      {w['why']}")
    if len(d["warnings"]) > len(practice):
        print(
            f"  {len(d['warnings']) - len(practice)} warning(s) on the shape of these claims, none of which changes a "
            f"verdict. `python -m claimcheck.scrutiny {root}` also reads the prose beside them."
        )
    if practice:
        print(
            f"  {len(practice)} best-practice check(s) failed, none of which changes a verdict. "
            f"`python -m claimcheck.bestpractices --root {root}` shows them all."
        )

    # The counts, and which version of this file judged which declaration.
    print(f"  {d['verdicts'] or 'no claims'} over {d['rows_read']} row(s) -> {out}")
    print(f"  checker relate.py sha256 {d['relate_sha256']}, context.toml sha256 {d['context_sha256']}")
    if any(r.get("level") for r in d["relationships"]):
        print("  Verdicts by verification level:")
        for lvl, counts in d.get("levels", {}).items():
            print(
                f"    {lvl:12s}: {counts['agrees']} agrees, {counts['refuted']} refuted, "
                f"{counts['unverifiable']} unverifiable (total {counts['total']})"
            )

    # The claims marked `spec_error` come last, so that they are the last thing on the screen. The other verdicts are
    # right and stay in the file.
    if d.get("n_spec_errors"):
        print(
            f"  {d['n_spec_errors']} SPECIFICATION ERROR(S): a claim does not fit the data or has a mistake in "
            f"context.toml, so it was not evaluated, and its `unverifiable` is no answer of the data. To correct:"
        )
        for s in d.get("spec_errors", []):
            print(f"    {s['id']}  [{s['key']}] {s['why']}")
    return 1 if missing or d.get("n_spec_errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
