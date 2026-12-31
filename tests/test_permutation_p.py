"""The permutation p: how often do shuffled data look at least as strongly related as the real data?

Rows of one cluster are not independent, so `permutation_p` shuffles whole clusters. In the file the rows of
a cluster need not stand together. If the shuffled values were laid out in the wrong order, the clusters
would be broken up and every p would be too small. A strong signal does not show that mistake.
"""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import pytest

from claimcheck.relate import PERMUTATION_TIE_TOL, as_extreme, kendall, pearson, permutation_p, roc_auc, spearman


def _interleaved(n_clusters: int = 60, per: int = 4):
    """Rows in which the members of a cluster do not stand together."""
    pairs, clusters = [], []
    for i in range(per):
        for c in range(n_clusters):
            v = c + 0.1 * i
            pairs.append((v, v))
            clusters.append(f"c{c}")
    return pairs, clusters


def test_the_clusters_stay_whole_when_their_rows_do_not_stand_together():
    """In each shuffle all rows of a cluster get values of one other cluster. Here the value of a row begins with the
    number of its cluster, so 7.2 comes from cluster 7."""
    pairs, clusters = _interleaved()
    donors = []

    def recording(xs, ys):
        got: dict[str, set[int]] = {}
        for c, y in zip(clusters, ys, strict=True):
            got.setdefault(c, set()).add(int(y))
        donors.append(got)
        return spearman(xs, ys)

    permutation_p(pairs, clusters, estimate=recording, n_perm=20)
    assert len(donors) == 21  # the real data and 20 shuffles
    for got in donors:
        assert all(len(d) == 1 for d in got.values()), got
        assert len(set().union(*got.values())) == len(got)  # and no cluster gives its values twice


def test_a_real_signal_gives_a_small_p():
    rng = random.Random(0)
    clusters = [f"c{i // 5}" for i in range(400)]
    pairs = [(i, i + rng.gauss(0, 5)) for i in range(400)]
    p, floor = permutation_p(pairs, clusters, estimate=spearman)
    assert p <= 0.01
    assert floor > 0.0  # the real data count as one more shuffle, so no p is ever 0


def test_pure_noise_does_not():
    """Without this, a function that always returns a small p would pass."""
    rng = random.Random(1)
    clusters = [f"c{i // 5}" for i in range(400)]
    pairs = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(400)]
    p, _ = permutation_p(pairs, clusters, estimate=spearman)
    assert p > 0.10


def test_too_few_clusters_returns_none_rather_than_a_number():
    pairs = [(1.0, 2.0), (2.0, 1.0), (3.0, 3.0)]
    assert permutation_p(pairs, ["a", "a", "b"], estimate=spearman) is None


# ---------------------------------------------------------------------------
# A shuffle that is exactly as extreme as the real data has to count.
#
# The AUC is the chance that a random active scores higher than a random decoy, and 0.5 means no better
# than chance. AUCs of 8/9 and 1/9 are equally far from 0.5, but in floating point the distances are
# 0.38888888888888884 and 0.3888888888888889. If the first did not count, an AUC of 1/9 for 3 actives
# against 3 decoys would get a p of 3/20 instead of 4/20. The tests below go through every order of a
# small table and compare with exact fractions.
# ---------------------------------------------------------------------------


def _exact_distance_pearson(xs, ys):
    """|r| as an exact fraction, times a factor that is the same for every order of y."""
    fx, fy = [Fraction(v) for v in xs], [Fraction(v) for v in ys]
    return abs(len(fx) * sum(a * b for a, b in zip(fx, fy, strict=True)) - sum(fx) * sum(fy))


def _average_ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [Fraction(0)] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = Fraction(i + j, 2) + 1
        i = j + 1
    return out


def _exact_distance_spearman(xs, ys):
    return _exact_distance_pearson(_average_ranks(xs), _average_ranks(ys))


def _exact_distance_kendall(xs, ys):
    """|C - D|: the pairs in the same order minus those in the opposite one. Tau-b divides this by a number that
    is the same for every order of y."""
    s = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            a, b = xs[i] - xs[j], ys[i] - ys[j]
            s += (a > 0) * (b > 0) + (a < 0) * (b < 0) - (a > 0) * (b < 0) - (a < 0) * (b > 0)
    return abs(s)


def _exact_distance_auc(xs, ys):
    """The distance of the AUC from 0.5, times a constant: |2U - n_pos * n_neg|. U counts the pairs that the active
    wins, and a tie is half a pair."""
    pos = [y for x, y in zip(xs, ys, strict=True) if x >= 0.5]
    neg = [y for x, y in zip(xs, ys, strict=True) if x < 0.5]
    twice_u = sum(2 * (p > q) + (p == q) for p in pos for q in neg)
    return abs(twice_u - len(pos) * len(neg))


_EXACT_DESIGNS = [
    # Name, estimate, exact distance, centre, x, y. In the first one the mean of y is 36/7, which a float has to round.
    (
        "pearson",
        pearson,
        _exact_distance_pearson,
        0.0,
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [1.0, 2.0, 2.0, 5.0, 7.0, 7.0, 12.0],
    ),
    (
        "spearman, tied",
        spearman,
        _exact_distance_spearman,
        0.0,
        [1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0],
        [2.0, 5.0, 5.0, 6.0, 7.0, 9.0, 9.0],
    ),
    (
        "kendall, tied",
        kendall,
        _exact_distance_kendall,
        0.0,
        [1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0],
        [2.0, 5.0, 5.0, 6.0, 7.0, 9.0, 9.0],
    ),
    (
        "roc_auc",
        roc_auc,
        _exact_distance_auc,
        0.5,
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [7.0, 6.0, 4.0, 5.0, 3.0, 2.0, 1.0],
    ),
    (
        "roc_auc, tied",
        roc_auc,
        _exact_distance_auc,
        0.5,
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [4.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0],
    ),
]


def _classify_every_permutation(estimate, exact, centre, xs, ys):
    """Take each order of y as the real data in turn, and compare it with every other order.

    Returns the number of comparisons, how many of them `as_extreme` gets wrong, how many a plain comparison of
    floats gets wrong, and the number of different distances. The exact fractions say what is right.
    """
    values = {(estimate(xs, list(perm)), exact(xs, list(perm))) for perm in set(itertools.permutations(ys))}
    wrong = plain_wrong = 0
    for r, d_r in values:
        for obs, d_obs in values:
            truth = d_r >= d_obs
            wrong += as_extreme(r, obs, centre) != truth
            plain_wrong += (abs(r - centre) >= abs(obs - centre)) != truth
    return len(values) ** 2, wrong, plain_wrong, len({d for _, d in values})


@pytest.mark.parametrize("name,estimate,exact,centre,xs,ys", _EXACT_DESIGNS, ids=[d[0] for d in _EXACT_DESIGNS])
def test_every_permutation_is_classified_as_exact_arithmetic_classifies_it(name, estimate, exact, centre, xs, ys):
    """A tie counts as extreme, and the next value closer to the centre does not."""
    n, wrong, _, distinct = _classify_every_permutation(estimate, exact, centre, xs, ys)
    assert wrong == 0, f"{name}: {wrong} of {n} comparisons disagree with exact arithmetic"
    assert distinct >= 4  # there are different distances to tell apart


def test_the_plain_float_comparison_does_lose_ties_so_the_tolerance_is_doing_something():
    """Without the tolerance the same comparisons go wrong. Section 6 of `docs/screening_metrics_study.md` has
    the counts for each method."""
    plain = {d[0]: _classify_every_permutation(*d[1:])[2] for d in _EXACT_DESIGNS}
    assert plain["roc_auc"] > 0 and plain["roc_auc, tied"] > 0
    assert plain["pearson"] > 0  # with a centre of 0 too, where different sums give the same |r|
    print("comparisons the plain float test gets wrong, by design:", plain)


def test_as_extreme_counts_the_mirror_and_not_the_next_value_inward():
    assert abs(8 / 9 - 0.5) != abs(1 / 9 - 0.5)  # equal on paper, and not as floats
    assert as_extreme(8 / 9, 1 / 9, 0.5) and as_extreme(1 / 9, 8 / 9, 0.5)
    assert not as_extreme(7 / 9, 8 / 9, 0.5) and not as_extreme(2 / 9, 1 / 9, 0.5)
    # The smallest step in a screen with 7 actives among 357 compounds is half a pair, far above the tolerance.
    step = 0.5 / (7 * 350)
    assert step > 1e6 * PERMUTATION_TIE_TOL
    assert not as_extreme(0.8 - step, 0.8, 0.5) and as_extreme(0.2, 0.8, 0.5)
    assert as_extreme(-0.3, 0.3) and not as_extreme(0.3 - 1e-9, 0.3)


def test_three_actives_against_three_decoys_gives_the_same_p_from_auc_8_9_and_from_1_9():
    """There are 20 ways to choose the three actives. In four of them the number of pairs that the active wins is
    0, 1, 8 or 9 of 9, so the exact p of both AUCs is 4/20."""
    labels = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    high = [6.0, 5.0, 3.0, 4.0, 2.0, 1.0]
    low = [-s for s in high]
    assert roc_auc(labels, high) == pytest.approx(8 / 9) and roc_auc(labels, low) == pytest.approx(1 / 9)
    p_high, _ = permutation_p(list(zip(labels, high, strict=True)), None, estimate=roc_auc, n_perm=20000, centre=0.5)
    p_low, _ = permutation_p(list(zip(labels, low, strict=True)), None, estimate=roc_auc, n_perm=20000, centre=0.5)
    assert p_high == p_low  # the same shuffles, mirrored, so they are equal and not only close
    assert p_high == pytest.approx(0.2, abs=0.01)


def test_a_score_and_its_negation_get_the_same_p_at_7_actives_among_357():
    rng = random.Random(12)
    labels = [1.0] * 7 + [0.0] * 350
    for _ in range(10):
        s = [rng.gauss(0, 1) for _ in labels]
        a = permutation_p(list(zip(labels, s, strict=True)), None, estimate=roc_auc, n_perm=200, centre=0.5)
        b = permutation_p(
            list(zip(labels, [-v for v in s], strict=True)), None, estimate=roc_auc, n_perm=200, centre=0.5
        )
        assert a == b


def test_with_one_row_per_unit_the_null_is_an_exact_permutation_of_y():
    """The units are shuffled, and each row then draws one of the values of the unit it was given, with replacement.
    With one row per unit no value can come up twice. With four rows it can, and that hardly changes the p
    (section 7 of `docs/screening_metrics_study.md`)."""
    pairs = [(float(i % 2), float(i)) for i in range(40)]
    seen = {"n": 0, "not_a_permutation": 0}

    def recording(xs, ys):
        seen["n"] += 1
        seen["not_a_permutation"] += sorted(ys) != [float(i) for i in range(40)]
        return spearman(xs, ys)

    # 200 shuffles and the real data.
    permutation_p(pairs, None, estimate=recording, n_perm=200)
    assert seen["n"] == 201 and seen["not_a_permutation"] == 0
    seen.update(n=0, not_a_permutation=0)
    permutation_p(pairs, [f"u{i // 4}" for i in range(40)], estimate=recording, n_perm=200)
    assert seen["not_a_permutation"] > 150
