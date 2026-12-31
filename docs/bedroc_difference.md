# `bedroc_difference`: does this score put the actives higher up the list than that one does

The [BEDROC](bedroc.md) of one score minus the BEDROC of another, on the same rows and at the same `alpha`. It runs
from -1 to 1. Above 0, the score `y` finds the actives earlier than `baseline` does. A column against itself gives
exactly 0.0.

[`roc_auc_difference`](roc_auc_difference.md) asks the same about the whole list and works the same way. That page
explains what the two have in common, this one what is different.

```toml
[[relationships]]
id = "S4_score_beats_size_at_the_top"
x = "screen.is_active"            # the LABEL, read as an indicator at >= 0.5
y = "screen.score"                # the SCORE, HIGHER means more likely positive
baseline = "screen.n_heavy"       # the column y is compared against, same orientation, SAME TABLE
kind = "correlation"
method = "bedroc_difference"
alpha = 20                        # REQUIRED, no default, applied to BOTH columns
claimed_range = [0.0, 1.0]        # the prediction: y gathers the actives earlier than the baseline does
resampling_unit = "unit_id"
```

## Why it exists beside `roc_auc_difference`

A screen is used from the top. When 2% of the compounds are active, the AUC mostly says how the inactives are ordered
among themselves, which nobody acts on. So the two can disagree. With 10 actives among 1,000:

| 10 actives at list positions | AUROC | BEDROC (alpha = 20) |
|---|---|---|
| 1 to 5 and 496 to 500 | 0.7525 | 0.5250 |
| 248 to 257 | 0.7505 | 0.0072 |

The difference of the AUCs is 0.002, far too small for any screen of this size to resolve. The difference of the
BEDROCs is 0.518.

## What is different from the AUC form

`alpha` is required, has no default, and is the same for both columns. It decides what "early" means: the first 8% of
the list carries 0.798 of the weight at alpha = 20, 0.332 at 5 and 0.998 at 80. Two alphas on one table are two
different claims. A claim without `alpha`, or with one that is not a positive finite number, is `unverifiable` and
says so.

Zero still means "no difference", although a random order does not score 0. A single BEDROC is read against
`random_expectation`, which is 0.0604 at 7 actives of 357 and 0.4986 at 178 of 357. This number comes from the rows
and from alpha, not from the score, so it is the same for both columns and cancels:

    (S_score - S_baseline) / (S_max - S_min)

You still need it for the two BEDROCs beside the difference. 0.10 where chance gives 0.06 is hardly better than
chance, and 0.10 where chance gives 0.01 is much better.

What claimcheck [does not guess for you](roc_auc_difference.md#what-it-does-not-guess-for-you) is the same as there:
which column is the label, that higher means "more likely a binder" in both scores, and that all three columns can be
read in a row that counts.

## The interval

It is the same paired bootstrap, for the same reasons and at the same price: with few units it is too narrow.

The width limit of a point claim is 1.0 here and 0.5 for a plain `bedroc` claim, which is half of what each can span.
Set `max_ci_width` if your question needs a tighter one.

How wide the interval gets depends on the scores. Unlike an AUC, a BEDROC scatters more the better the score is: at 7
actives of 357 its interval was 0.43 to 0.59 wide for a score that works and 0.11 to 0.13 wide for one that knows
nothing ([the simulations](screening_metrics_study.md)). To see what your table can resolve, also claim the difference
between two columns that know nothing. Between two good scores the interval is wider than that, so give the width
beside every result.

## The p value

It is the same coin toss: each unit's two scores change places or stay, and p is the share of 2,000 tosses that end up
at least as far from 0 as your difference. BEDROC reads only the order of the scores and their ties, so turning both
columns into ranks first does not change it.

The p is approximate for the same reason, and here that matters more. When one column has many ties and the other
none, a swap disturbs the places where the ties fall. For AUC that is spread over the whole list. For BEDROC at alpha
= 20 it hits the places with 0.798 of the weight. We have only loose bounds for the effect. Two columns that could
change places gave p <= 0.05 in less than 18% of 120 tables (80 rows in 40 units each), and a column with many ties
against one without gave it in less than 35% of 80 such tables. These are upper limits and not error rates: a p that
is always too large would pass them too. No verdict depends on the p.

## What you get

The entry of the claim has what every correlation claim has, and also:

- `bedroc_y` and `bedroc_baseline`, the two BEDROCs.
- `alpha`, and `weight_share_top_8pct`, the weight that the first 8% of the list carries at this alpha.
- `n_actives`, `active_fraction` and `alpha_times_active_fraction`. The last has to be well below 1 if you want to
  read a BEDROC [as a probability](bedroc.md#what-a-random-order-scores).
- `random_expectation`. It is for the two BEDROCs and not for the difference, which `random_expectation_note` says
  too.
- `baseline` and `baseline_unit`, the third column and its unit.
- `interval_source`, which says how the interval was made and at which alpha.
- `r_squared`, which is empty, because the square of this difference means nothing. `r_squared_note` says so.

## The figure

`claimcheck.figures` draws two curves in one plot: the score solid, the baseline dashed and a random order dotted.
Going down the list, each curve adds up the weights of the actives, on a scale that lets it end exactly at the BEDROC
of its column. So the gap between the two curves at the right edge is the estimate. A block of equal scores is one
step with the mean weight of its places.

These are not ROC curves, because two scores whose BEDROCs differ by 0.5 can have almost the same ROC curve, as in the
table above. The dotted line is not a diagonal either: it is a curve that ends at `random_expectation`.
`<id>.commentary.md`, beside the figure, says what every line is.

## Reading it

- An interval with zero inside it leaves the question open. It does not say "no difference". With
  `claimed_range = [0.0, 1.0]` the verdict is then `unverifiable`, which is never a pass.
- Give it beside the AUC difference on the same rows, and do not pool targets. One is about the whole list, the other
  about its top. Where they disagree, that is a result, and the depth of your shortlist says which one to act on.
- Claim the known answer beside it: `y` against a copy of itself has to give exactly 0.0 with an interval of zero
  width. Write it as `claimed = 0.0`, for the reason given for
  [`roc_auc_difference`](roc_auc_difference.md#reading-it). A perfect order against the same order upside down gives
  exactly +1.0, whatever the share of actives.
