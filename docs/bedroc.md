# `bedroc`: does the score put the known binders at the very top

BEDROC asks the same as [`roc_auc`](roc_auc.md), but the top of the list counts most. It is 1 when every known binder
is at the top and 0 when every one is at the bottom. A random order does not give 0: read your BEDROC against
`random_expectation`, which comes with the result.

```toml
[[relationships]]
id = "S2_early_recognition"
x = "screen.is_hit"            # the LABEL, read as an indicator at >= 0.5
y = "screen.neg_score"         # the SCORE, HIGHER means more likely positive
kind = "correlation"
method = "bedroc"
alpha = 20                     # REQUIRED, no default
claimed_range = [0.3, 1.0]
resampling_unit = "compound"
```

## What it is

The method is from Truchon and Bayly, J. Chem. Inf. Model. 2007, 47, 488, doi 10.1021/ci600426e. Position 1 is the
highest score. A positive at position k of N gets the weight exp(-alpha * k / N), and S is the sum of these weights:

    BEDROC = (S - S_min) / (S_max - S_min)

S_max is the sum for the best order (every positive first) and S_min for the worst (every positive last). This is the
closed form of the paper in other words; `tests/test_bedroc.py` checks it against that and RDKit's `CalcBEDROC`.

## What a random order scores

| actives of compounds | alpha * active fraction | BEDROC of a random ranking (alpha = 20) |
|---|---|---|
| 10 of 1,000 | 0.20 | 0.0552 |
| 7 of 357 | 0.39 | 0.0604 |
| 36 of 357 | 2.02 | 0.1163 |
| 178 of 357 | 9.97 | 0.4986 |

So a score that gets 0.007 at 10 of 1,000 is worse than random, not slightly better than nothing. The share of actives
matters in a second way: the paper reads BEDROC as a probability, and that needs alpha times the active fraction to be
much less than 1. The result has the product, `alpha_times_active_fraction`.

The ends do not move: a perfect order gives exactly 1.0 and the worst exactly 0.0, with 7, 178 or 300 actives
among 357. It is RIE, the number that BEDROC is made from, whose highest value falls when many compounds are active:
16.5 at 7 of 357 and 2.0 at 178 of 357 (alpha = 20).

## `alpha` has no default

It decides what "early" means. The first fraction z of the list carries (1 - exp(-alpha * z)) / (1 - exp(-alpha)) of
the weight:

| alpha | weight in the first 8% of the list | fraction of the list holding 80% of the weight |
|---|---|---|
| 5 | 0.332 | 31.7% |
| 20 | 0.798 | 8.05% |
| 80 | 0.998 | 2.01% |

A claim without `alpha`, or with one that is not a positive finite number, is `unverifiable` and says so. Two claims
on one table at two alphas are two different claims.

## What `roc_auc` does not see

AUC counts every positive alike wherever it sits. These two scores look the same to it:

| 10 actives among 1,000 at positions | AUC | BEDROC (alpha = 20) | actives in the first 50 |
|---|---|---|---|
| 1 to 5 and 496 to 500 | 0.7525 | 0.5250 | 5 |
| 248 to 257 | 0.7505 | 0.0072 | 0 |

To compare two scores, do not compare their two intervals. Most of the width comes from which compounds are in the
table, and both share that part. Use [`bedroc_difference`](bedroc_difference.md).

## What it does not guess for you

- `x` is the label, `y` is the score, and a higher `y` means "more likely a binder", as for `roc_auc`. The script that
  writes the table turns the sign of a docking energy around, in a column whose name says so.
- Without any positive or any negative the answer is `unverifiable`, not a number. With fewer than 5 units in either
  class it is `unverifiable` too, [as for `roc_auc`](roc_auc.md), with everything below except the interval.
- Compounds with equal scores share the mean weight of the places they take up, which is what a random order of them
  gives on average. A bootstrap draw repeats rows, so ties are normal there.

## What you get

The entry of the claim in `results/claims.json` has `estimate`, the bootstrap interval over `resampling_unit`
(`ci_lo`, `ci_hi`, `ci_width`, `n_units`), `alpha`, `n_actives`, `active_fraction`, `alpha_times_active_fraction`,
`random_expectation`, `weight_share_top_8pct`, `n_rows`, `dropped` and a permutation p. `r_squared` stays empty,
because the square of a BEDROC is not a share of anything.

The p says how often shuffled scores end up at least as far from `random_expectation` as yours. With few actives it
sees only a score that is better than random. BEDROC cannot go below 0, and that is then close to the random value
(0.06 at 7 of 357), so even the worst order gets a large p: seven actives in the last seven places of 357 give BEDROC
0.0 and a p above 0.10, where `roc_auc` gives the smallest p it can. If the sign of a score may be wrong, ask
`roc_auc`. Twice the smaller tail would see both sides. It is not computed.

## What a small table can show

A point claim holds only when the interval is at most `max_ci_width` wide, 0.5 by default. A `claimed_range` has no
such limit, but the whole interval must lie inside it. In simulated screens with 7 actives among 357, the median
interval was 0.43 to 0.59 wide for a score that works (mean AUC 0.76 to 0.96), and 0.11 to 0.13 wide for one that
knows nothing ([the simulations](screening_metrics_study.md)). So with 7 actives a point claim, or a `claimed_range`
narrower than about 0.5, will often be `unverifiable` for a good score. The interval of BEDROC is wider than that of
AUC from a mean AUC of about 0.75 upward, and narrower near chance.

From screen to screen at 7 of 357, the standard deviation of BEDROC was at most 0.127 when the active positions
followed the exponential model of the paper. It was 0.189 for a score that puts each active at the very top or the
very bottom. The paper's planning value 1/sqrt(8n), for n actives, is a fit to that one model and not a limit. The
limit for a mean of n terms between 0 and 1 is 1/sqrt(4n).
