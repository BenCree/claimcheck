# `roc_auc_difference`: does this score separate the actives better than that one

The AUC of one score minus the AUC of another, on the same rows. It runs from -1 to 1. Above 0, the score `y`
separates the actives better than `baseline` does. A column against itself gives exactly 0.0.

This is about the whole list. If the result feeds a shortlist, the top of the list matters, and
[`bedroc_difference`](bedroc_difference.md) is the claim to make.

```toml
[[relationships]]
id = "S1_score_beats_size"
x = "screen.is_active"            # the LABEL, read as an indicator at >= 0.5
y = "screen.score"                # the SCORE, HIGHER means more likely positive
baseline = "screen.n_heavy"       # the column y is compared against, same orientation, SAME TABLE
kind = "correlation"
method = "roc_auc_difference"
claimed_range = [0.0, 1.0]        # the prediction: y beats the baseline
resampling_unit = "unit_id"
```

## Why two separate AUCs cannot answer it

The intervals of two AUCs can overlap, and that says nothing about the difference. Most of the width of each comes from
which compounds happen to be in the table. Both scores share that part, so it cancels when both AUCs are computed on
the same resamples.

This helps a lot. For two good scores that go closely together, the interval of the difference is more than ten times
narrower than that of either AUC. For two identical columns it is exactly [0, 0], where separate resamples would give
a wide one. Both are tests in `tests/test_roc_auc_difference.py`.

## What it does not guess for you

- `x` is the label, `y` is the score, and `baseline` is the column that `y` is compared with. The result is `y` minus
  `baseline`.
- In both scores a higher value has to mean "more likely a binder", as for [`roc_auc`](roc_auc.md). If only one of
  them has the wrong sign, the difference means nothing, and claimcheck cannot see that.
- `baseline` has to be in the same dataset as `y`. The script that computes the two scores writes them into one table,
  because `join` brings two datasets together, not three.
- A method that does not compare two columns refuses `baseline`, so that nobody thinks it had an effect.
- `x` and `y` cannot be the same column. A label used as its own score is an oracle, and the difference would be 1
  minus the AUC of the baseline. If you want the oracle, give it its own column.
- A row counts only when all three values can be read.
- Without any active or any inactive the answer is `unverifiable` and never 0.0, so a join that lost every active does
  not look like two equal scores. With fewer than 5 units in either class it is `unverifiable` too, and you get the p
  without an interval.

## The interval is a paired bootstrap, not DeLong

Each resample draws whole units, with both scores of every row, and computes both AUCs on them. There is a closed
formula for this (DeLong, DeLong and Clarke-Pearson 1988). claimcheck does not use it:

1. It takes the rows as independent, and in a screening table they often are not: compounds that resemble each other
   belong to one unit. Counting such rows as independent makes the interval too narrow.
2. All methods of `kind = "correlation"` get their interval from this bootstrap, so the intervals can be compared.
3. It would only save time, and 2,000 resamples of a table with 5,000 rows take about a minute.

The price is that this interval is too narrow with few units (Hesterberg 2015). In [our simulations](pooled_sd.md) of
a pooled sd over 8 groups it held the true value in 86% of the cases, where 95% is meant. With the thousands of units
of a screening library this does not matter. With 15 targets it does, and there a `sign_test` over the targets is the
better design.

## The p value

Each unit tosses a coin, and on heads its two scores change places. This is done 2,000 times, and p is the share of
times that the difference ends up at least as far from 0 as yours. Before that, both columns are turned into ranks
over the whole table, because a swap mixes them, and an affinity between 1 and 8 cannot be ranked together with a
number of heavy atoms between 10 and 60. The AUC does not change when a score is replaced by its ranks.

The permutation that `roc_auc` uses would answer another question. It breaks the link between the label and both
scores at once, so it shows how far apart two scores end up that know nothing. The question here is about two scores
that may both know a lot and be equally good.

The p is approximate. It is right when the two columns could change places without anybody noticing, and real scores
rarely have the same ties: the number of heavy atoms takes a few dozen values over thousands of compounds, a predicted
affinity almost never the same one twice. We do not know in which direction this moves the p. No verdict depends on
it.

## What you get

The entry of the claim in `results/claims.json` has the estimate, its interval, the counts and the p, as for every
correlation claim, and also:

- `auc_y` and `auc_baseline`, the two AUCs. A difference of -0.08 means one thing at 0.52 against 0.60 and another at
  0.90 against 0.98.
- `n_actives`, the number of positives.
- `baseline` and `baseline_unit`, the third column and its unit.
- `interval_source`, which says how the interval was made.
- `r_squared`, which is empty, because the square of a difference of two probabilities means nothing. `r_squared_note`
  says so.

## The figure

`claimcheck.figures` draws both ROC curves in one plot: the score solid, the baseline dashed and chance dotted. The
area between the two curves, with its sign, is the estimate. A block of equal scores is one step.
`<id>.commentary.md`, beside the figure, says what every line is.

## Reading it

- An interval with zero inside it leaves the question open. It does not say "no difference". With
  `claimed_range = [0.0, 1.0]` the verdict is then `unverifiable`: this table cannot show that the score beats the
  baseline.
- A difference is only as good as its two columns, and an AUC is only as good as its [decoys](roc_auc.md). What both
  scores share cancels, so the difference is silent about it.
- Claim the known answer beside it: `y` against a copy of itself has to give exactly 0.0 with an interval of zero
  width. There is no cheaper check that the pairs in the table are the right ones. Write it as `claimed = 0.0`. As one
  end of a `claimed_range` it gets the warning `cannot_fail` as soon as a row is dropped.
