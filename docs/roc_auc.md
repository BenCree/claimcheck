# `roc_auc`: does the score put the known binders near the top

AUC is the chance that a positive (a known binder) picked at random scores higher than a negative (a decoy) picked at
random. A tie counts half. 0.5 is chance, 1.0 is a perfect ranking, and 0.0 is a perfect ranking upside down.

```toml
[[relationships]]
id = "S1_score_ranks_hits"
x = "screen.is_hit"            # the LABEL, read as an indicator at >= 0.5
y = "screen.neg_score"         # the SCORE, HIGHER means more likely positive
kind = "correlation"
method = "roc_auc"
claimed = 0.7
resampling_unit = "compound"
```

It is computed from average ranks (the Mann-Whitney U identity), so a tie counts exactly half and rounding noise does
not decide it. `kind` is `"correlation"` for every method that gets a permutation p, and this is one of them.

## Why it is not a correlation

Take 29 hits among 1,450 decoys. A Spearman correlation between "is a hit" and the score then mostly says how the
decoys are ordered among themselves, which nobody acts on. AUC compares only hits with decoys, and that is the
question behind a shortlist. It does not say how deep to cut the list. `f1` looks at one cut, and needs a column that
says which compounds are above it.

## What it does not guess for you

- `x` is the label and `y` is the score. The other way round is a different number.
- A higher `y` has to mean "more likely a binder". A docking energy is better when it is lower, so the script that
  writes the table has to turn its sign around, in a column whose name says so.
- Without any positive, or without any negative, the answer is `unverifiable` and not 0.5. So a join that lost every
  hit does not look like a chance result.
- With fewer than 5 units in either class (a unit is what `resampling_unit` names, here a compound) the answer is
  `unverifiable` too. You get the AUC and its p, but no interval: with one active, every resample that has an active
  has that same one, so the interval would describe the inactives only. The [reference](REFERENCE.md#relate) has the
  error rates. `n_units_group_1` and `n_units_group_0` count the units.

## What you get

The entry of the claim in `results/claims.json` has the AUC, its bootstrap interval over `resampling_unit`, `n_rows`,
`dropped` and a permutation p. For the p, the scores of whole units are dealt out to other units at random, 2,000
times, and p is the share of deals that end up at least as far from 0.5 as your AUC, on either side. So a score that
ranks upside down gets a small p too. It knows as much as a good one, and most likely its sign is wrong. "As far"
allows a difference of 1e-12 (`PERMUTATION_TIE_TOL`), because |8/9 - 0.5| and |1/9 - 0.5| are equal and a computer
gets them different in the last digit.

`r_squared` stays empty. AUC is the chance of a correct order and not a correlation, so its square is not a share of
anything. `r_squared_note` says the same.

## Reading it

An AUC is only as good as the decoys. If they differ from the hits in size or in other properties, the AUC measures
that difference and not the score. Match the decoys and show that they match, with a table of their properties and
with a classifier that tries to tell them apart from the hits by those properties and fails.

A point claim holds only when the interval is at most `max_ci_width` wide, 0.5 by default. On simulated screens (25 of
each size) a score that knows nothing had a median interval 0.50 wide with 7 actives and 40 inactives, 0.42 with 10
and 40, and 0.30 with 20 and 60.

An AUC or a BEDROC of exactly 1 has the interval [1, 1], on 5 actives as on 500, because every resample of a perfect
separation is perfect as well. Nothing warns you about it, so read the two unit counts.

## What it cannot see

AUC is the mean, over the positives, of the share of negatives that each one outranks. So every positive counts alike
wherever it sits. With 10 positives among 1,000 compounds, moving one from position 500 to 400 changes the AUC exactly
as much as moving another from 101 to 1 (100 / 9900 each, if they pass only negatives). 5 positives at the very top
and 5 in the middle give 0.7525, and all 10 a quarter of the way down give 0.7505.

If only the top of the list matters, use [`bedroc`](bedroc.md). To count the actives in a shortlist, use
[`topn_recovery`](topn_recovery.md).
